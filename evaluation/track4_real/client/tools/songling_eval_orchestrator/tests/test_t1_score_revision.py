import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from tools.songling_eval_orchestrator.revise_t1_scores import EXCLUDED, REVISION, encode, revise_package, revised_score


class ScoreRevisionTest(unittest.TestCase):
    def score(self):
        return {"taskId": "T1", "sessionId": "s", "objective": {
            "taskSuccess": 0, "subgoals": [{"index": i + 1, "label": label, "completed": i < 2}
                for i, label in enumerate([EXCLUDED, "first", "second", "third", "fourth"])],
            "subgoalProgress": .4, "completedSubgoals": 2, "totalSubgoals": 5},
            "humanEvaluation": {"overallAverage": 1.5}, "automaticMetrics": {"path_length": 3.4}}

    def test_removes_only_requested_score_and_preserves_original(self):
        original = self.score()
        result = revised_score(original)
        self.assertEqual(result["objective"]["subgoalProgress"], .25)
        self.assertEqual(result["objective"]["completedSubgoals"], 1)
        self.assertEqual(result["objective"]["totalSubgoals"], 4)
        self.assertEqual(result["humanEvaluation"], original["humanEvaluation"])
        self.assertEqual(original["objective"]["totalSubgoals"], 5)
        self.assertIsNone(revised_score(result))

    def test_archive_backups_and_checksums_are_consistent(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            original = self.score()
            manifest = {"sessionId": "s", "status": "finalized", "task": {"id": "T1", "subgoals": [EXCLUDED]},
                        "score": {"subgoalProgress": .4, "humanAverage": 1.5, "taskSuccess": 0},
                        "packageIndex": {"fileCount": 3, "complete": True}}
            (p / "score.json").write_bytes(encode(original))
            (p / "manifest.json").write_bytes(encode(manifest))
            (p / "raw.mcap").write_bytes(b"unchanged measured data")
            files = [{"path": f.name, "sizeBytes": f.stat().st_size, "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
                     for f in p.iterdir()]
            (p / "package_index.json").write_bytes(encode({"sessionId": "s", "complete": True, "files": files}))
            snapshot = {f.name: f.read_bytes() for f in p.iterdir()}
            self.assertFalse(revise_package(p)["applied"])
            self.assertEqual({f.name: f.read_bytes() for f in p.iterdir()}, snapshot)
            self.assertTrue(revise_package(p, True)["applied"])
            for name, data in snapshot.items():
                if name != "raw.mcap":
                    self.assertEqual((p / "scoring_revisions" / REVISION / (name + ".before")).read_bytes(), data)
            self.assertEqual((p / "raw.mcap").read_bytes(), snapshot["raw.mcap"])
            for row in json.loads((p / "package_index.json").read_text())["files"]:
                self.assertEqual(hashlib.sha256((p / row["path"]).read_bytes()).hexdigest(), row["sha256"])
            self.assertIsNone(revise_package(p, True))

    def test_other_tasks_are_untouched(self):
        score = self.score()
        score["taskId"] = "T2"
        self.assertIsNone(revised_score(score))


if __name__ == "__main__":
    unittest.main()
