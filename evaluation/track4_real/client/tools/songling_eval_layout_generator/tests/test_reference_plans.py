import json
from pathlib import Path
import tempfile
import unittest

from tools.songling_eval_layout_generator.build_reference_plans import (
    enrich_existing_plans, flattened_rollouts,
)
from tools.songling_eval_orchestrator.core import TaskCatalog


class TableHeightConditionsTest(unittest.TestCase):
    def test_towel_ood_changes_physical_height_and_preserves_model_task(self):
        catalog = TaskCatalog()
        task = catalog.task("T2")
        for number, offset, direction in ((8, -5, "下降 5 cm"), (9, 5, "上升 5 cm")):
            item = catalog.rollout("T2", number)
            self.assertEqual(item["prompt"], task["baseInstruction"])
            self.assertEqual(item["physicalCondition"]["tableHeightOffsetCm"], offset)
            self.assertEqual(item["physicalCondition"]["cameraPose"], "baseline")
            self.assertEqual(item["physicalCondition"]["baseLayout"], "L2")
            self.assertIn(direction, item["setting"])
            self.assertNotIn("pitch", item["setting"])
        self.assertTrue(any("其余恢复基准" in item for item in task["taskResetChecklist"]))
        for task_id in ("T1", "T3"):
            for number, offset in ((8, -5), (9, 5)):
                item = catalog.rollout(task_id, number)
                self.assertEqual(item["physicalCondition"]["tableHeightOffsetCm"], offset)
                self.assertNotIn("pitch", item["setting"])
            self.assertIn("亮度 5 档", catalog.rollout(task_id, 6)["setting"])
            self.assertIn("亮度 1 档", catalog.rollout(task_id, 7)["setting"])
        self.assertIn("亮度 5 档", catalog.rollout("T2", 6)["setting"])
        self.assertIn("亮度 1 档", catalog.rollout("T2", 7)["setting"])

    def test_regenerating_plan_metadata_does_not_restore_old_camera_setting(self):
        catalog = TaskCatalog().data
        task = next(item for item in catalog["tasks"] if item["id"] == "T2")
        definitions = flattened_rollouts(catalog, task)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "T2_eval_23" / "layout_plan.json"
            path.parent.mkdir()
            plan = {"taskId": "T2", "layouts": {"L2": {"image": "unchanged.jpg"}},
                    "rollouts": [{"rollout": number, "baseLayout": "L2", "code": item["code"],
                                  "setting": "head pitch +10", "prompt": item["prompt"]}
                                 for number, item in enumerate(definitions, 1)]}
            path.write_text(json.dumps(plan))
            enrich_existing_plans(root, catalog)
            after = json.loads(path.read_text())
            self.assertEqual(after["layouts"], plan["layouts"])
            self.assertEqual(len(after["rollouts"]), 23)
            for number, offset in ((8, -5), (9, 5)):
                item = after["rollouts"][number - 1]
                self.assertEqual(item["physicalCondition"]["tableHeightOffsetCm"], offset)
                self.assertEqual(item["setting"], definitions[number - 1]["setting"])
                self.assertEqual(item["baseLayout"], "L2")
            self.assertEqual(after["resetChecklist"], task["taskResetChecklist"])


if __name__ == "__main__":
    unittest.main()
