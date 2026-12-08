"""Cold-start isolation is an admission requirement, unlike old source fidelity."""

import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pyrualean_full.decision_replay.campaign_cold import available_controls, panel_destination, start, submit_pending
from pyrualean_full.decision_replay.common import ReplayError, file_ref, write


class ColdDispatchTests(unittest.TestCase):
    def test_partial_panels_are_retained_and_retries_are_bounded(self):
        with tempfile.TemporaryDirectory() as directory:
            stage = Path(directory)
            old = stage / "panels/blank/0.png"
            old.parent.mkdir(parents=True)
            old.write_bytes(b"interrupted renderer evidence")
            original = file_ref(old)
            target = panel_destination(stage)
            self.assertEqual(target.name, "panels_recovery001")
            self.assertFalse(target.exists())
            self.assertEqual(file_ref(old), original)
            target.mkdir()
            self.assertEqual(panel_destination(stage).name, "panels_recovery002")
            (stage / "panels_recovery002").mkdir()
            with self.assertRaises(ValueError):
                panel_destination(stage)
            write(target / "panel_provenance.json", {"passed": True})
            self.assertEqual(panel_destination(stage), target)

    def test_independent_jobs_and_old_fidelity_diagnostic_do_not_block(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stage = root / "stage"
            stage.mkdir()
            write(stage / "source_case.json", {})
            write(root / "protocols/test_case/outcome.json", {"scope": "test_case", "GT_visible_steps": 38})
            case = {
                "source_integrity": {"source_integrity_passed": True},
                "qualification": {"frozen_cpu_trace_complete": True},
                "consumption": {"qualified": True},
                "source_call": {"plan_coverage": {"covered_controls": 38}},
                "historical_physical_diagnostic": {"historical_physics_qualified": False},
            }
            with (
                patch("pyrualean_full.decision_replay.pipeline.make_stage", return_value=(case, stage, {})),
                patch("pyrualean_full.decision_replay.campaign_cold.anchor_clock", return_value={}),
                patch(
                    "pyrualean_full.decision_replay.campaign_cold.backend.submit",
                    side_effect=[{"job_id": "one"}, {"job_id": "two"}],
                ) as submit,
            ):
                result = start(root / "release", "test_case", root)
            self.assertEqual(result["status"], "cold_qualification_submitted")
            self.assertEqual(submit.call_count, 2)
            calls = submit.call_args_list
            self.assertNotEqual(calls[0].args[1], calls[1].args[1])
            self.assertEqual([c.args[3] for c in calls], ["plan", "plan"])
            self.assertFalse((stage / "prepared.json").exists())

    def test_capacity_loss_between_two_jobs_resumes_only_missing_job(self):
        with tempfile.TemporaryDirectory() as directory:
            stage = Path(directory)
            write(stage / "source_case.json", {})
            write(stage / "outcome.json", {"GT_visible_steps": 47})
            write(
                stage / "cold_inputs.json",
                dict(
                    run=directory,
                    source_case=file_ref(stage / "source_case.json"),
                    outcome_protocol=file_ref(stage / "outcome.json"),
                ),
            )
            submitted = []

            def first_submit(run, child, *args, **kwargs):
                if submitted:
                    raise ReplayError("Owned GPU task limit reached")
                job = {"job_id": "one"}
                write(child / "submission.json", job)
                submitted.append(child.name)
                return job

            with patch("pyrualean_full.decision_replay.campaign_cold.backend.submit", side_effect=first_submit):
                with self.assertRaises(ReplayError):
                    submit_pending(stage)
            with patch(
                "pyrualean_full.decision_replay.campaign_cold.backend.submit", return_value={"job_id": "two"}
            ) as call:
                result = submit_pending(stage, max_new=1)
            self.assertEqual(call.call_count, 1)
            self.assertEqual(call.call_args.args[1].name, "A0_cold2")
            self.assertEqual([x["job_id"] for x in result["jobs"]], ["one", "two"])
            self.assertEqual(len(result["newly_submitted"]), 1)

    def test_ambiguous_submission_cannot_be_implicitly_retried(self):
        with tempfile.TemporaryDirectory() as directory:
            stage = Path(directory)
            write(stage / "source_case.json", {})
            write(stage / "outcome.json", {})
            write(
                stage / "cold_inputs.json",
                dict(
                    run=directory,
                    source_case=file_ref(stage / "source_case.json"),
                    outcome_protocol=file_ref(stage / "outcome.json"),
                ),
            )
            write(stage / "A0_cold1/submission_attempt.json", {"unknown_job_identity": True})
            with patch("pyrualean_full.decision_replay.campaign_cold.backend.submit") as call:
                with self.assertRaises(ReplayError):
                    submit_pending(stage)
            call.assert_not_called()


class EarlyTerminalTests(unittest.TestCase):
    def result(self, success=True, failure=None, end=True, n=40):
        return dict(
            actions_executed=n,
            status="completed",
            episode_end=end,
            native_after=dict(native_rule_report=dict(success=success, irreversible_failure=failure)),
        )

    def test_repeat_success_and_irreversible_failure_remain_eligible(self):
        for result, kind in ((self.result(), "success"), (self.result(False, "fallen"), "irreversible_failure")):
            self.assertEqual(available_controls([result, copy.deepcopy(result)], 49), (40, kind))

    def test_censored_nonterminal_or_mismatched_repeat_is_rejected(self):
        for results in (
            [self.result(False, None), self.result(False, None)],
            [self.result(end=False), self.result()],
            [self.result(), self.result(n=39)],
            [self.result(), self.result(False, "fallen")],
        ):
            with self.assertRaises(ReplayError):
                available_controls(results, 49)
