import errno
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pyrualean_full.decision_replay.common import read, write


class AtomicManifestTests(unittest.TestCase):
    def test_disk_quota_failure_cannot_publish_partial_json(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "submission.json"
            with patch("pyrualean_full.decision_replay.common.os.fsync", side_effect=OSError(errno.EDQUOT, "quota")):
                with self.assertRaises(OSError):
                    write(target, dict(job_id="job-actual"))
            self.assertFalse(target.exists())
            self.assertEqual(len(list(target.parent.glob(".submission.json.writing_*"))), 1)
            write(target, dict(job_id="job-actual"))
            self.assertEqual(read(target), dict(job_id="job-actual"))

    def test_publishing_cannot_overwrite_existing_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "result.json"
            write(target, dict(version=1))
            with self.assertRaises(FileExistsError):
                write(target, dict(version=2))
            self.assertEqual(read(target), dict(version=1))
            self.assertFalse(list(target.parent.glob(".result.json.writing_*")))
