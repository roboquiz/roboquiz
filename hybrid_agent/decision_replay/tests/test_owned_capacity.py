"""A stale or unavailable platform response cannot increase admitted capacity."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pyrualean_full.decision_replay import backend
from pyrualean_full.decision_replay.common import ReplayError, write


class OwnedCapacityTests(unittest.TestCase):
    def receipt(self, run, stage, job):
        write(run / stage / "submission.json", {"job_id": job, "gpus": 1})

    def test_available_capacity_uses_conservative_upper_bound_without_queries(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "run"
            self.receipt(run, "a", "job-a")
            self.receipt(run, "b", "job-b")
            with patch.object(backend, "platform_status") as query:
                self.assertEqual(set(backend.owned_open_jobs(run, 3)), {"job-a", "job-b"})
                query.assert_not_called()

    def test_terminal_cache_and_duplicate_receipts(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "run"
            self.receipt(run, "a", "job-a")
            self.receipt(run, "a_copy", "job-a")
            self.receipt(run, "b", "job-b")
            write(run / "platform_cache/job-b.json", {"status": "Succeeded"})
            with patch.object(backend, "platform_status") as query:
                self.assertEqual(backend.owned_open_jobs(run, 2), ["job-a"])
                query.assert_not_called()

    def test_full_capacity_only_verified_terminal_releases_slot(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "run"
            for job in ("job-a", "job-b", "job-c"):
                self.receipt(run, job, job)

            def status(job):
                if job == "job-a":
                    return "Succeeded", "terminal proof"
                if job == "job-b":
                    raise TimeoutError("query unavailable")
                return "Running", "running proof"

            with patch.object(backend, "platform_status", side_effect=status):
                self.assertEqual(set(backend.owned_open_jobs(run, 3)), {"job-b", "job-c"})
            self.assertTrue((run / "platform_cache/job-a.json").exists())
            self.assertFalse((run / "platform_cache/job-b.json").exists())

    def test_running_cache_cannot_release_slot(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "run"
            self.receipt(run, "a", "job-a")
            write(run / "platform_cache/job-a.json", {"status": "Running"})
            with patch.object(backend, "platform_status", side_effect=TimeoutError):
                self.assertEqual(backend.owned_open_jobs(run, 1), ["job-a"])

    def test_cannot_hide_new_submission_inside_pruned_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            for name in backend.ARTIFACT_DIRECTORIES:
                with self.assertRaises(ReplayError):
                    backend.validate_submission_stage(directory, Path(directory) / "run" / name / "job")
            backend.validate_submission_stage(directory, Path(directory) / "run/cases/a/blank/0001")
