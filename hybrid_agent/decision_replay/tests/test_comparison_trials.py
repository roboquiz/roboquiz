from pathlib import Path
import tempfile
import unittest

from pyrualean_full.decision_replay import comparison_trials as trials
from pyrualean_full.decision_replay.common import ReplayError, write


class TrialTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for repeat in (1, 2):
            stage = self.root / f"{repeat:04d}"
            write(stage / "context.json", dict(case_id="case", condition="ctrl_world", repeat=repeat))
            write(stage / "source_case.json", dict(case_id="case"))
        self.stage = self.root / "0002"
        self.result = dict(case_id="case", condition="ctrl_world", repeat=2)
        write(self.stage / "result.json", self.result)

    def test_unsent_engineering_failure_preserves_scientific_trial(self):
        original = (self.stage / "result.json").read_bytes()
        self.assertEqual(trials.resolve(self.stage, self.result), (2, None))
        trials.bind_unsent_recovery(self.stage, 1)
        self.assertEqual(trials.resolve(self.stage, self.result)[0], 1)
        self.assertEqual((self.stage / "result.json").read_bytes(), original)

    def test_any_prior_request_is_not_relabelled(self):
        (self.root / "0001/request").mkdir()
        with self.assertRaises(ReplayError):
            trials.bind_unsent_recovery(self.stage, 1)

    def test_new_evidence_invalidates_unsent_proof(self):
        trials.bind_unsent_recovery(self.stage, 1)
        write(self.root / "0001/extra.json", {})
        with self.assertRaises(ReplayError):
            trials.resolve(self.stage, self.result)

    def test_different_source_is_rejected(self):
        (self.root / "0001/source_case.json").write_text('{"case_id":"different"}')
        with self.assertRaises(ReplayError):
            trials.bind_unsent_recovery(self.stage, 1)
