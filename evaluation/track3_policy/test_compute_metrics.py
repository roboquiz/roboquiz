import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    from . import compute_metrics as mc
except ImportError:  # Direct execution from the Metrics directory.
    import compute_metrics as mc


class MetricComputeTests(unittest.TestCase):
    def test_selection_stability_transport_and_kinematics(self):
        meta = {"kind": "metadata", "task": "stack_bowls", "seed": 111,
                "observation_hz": 25,
                "goal_sets": {"schema": "task_goal_sets.v1", "feasible_target_objects": ["bowl0"],
                              "initial_target_objects": ["bowl0"]},
                "candidates": {"bowl_1": {"object_id": "bowl_1", "layout_label": "bowl0"}}}
        actions = [meta,
                   {"kind": "action", "arm": "right_arm", "action": "grasp", "event": "occurred",
                    "object": "bowl_1", "operation_id": 1, "confirmed_time_s": 0.08},
                   {"kind": "action", "arm": "right_arm", "action": "release", "event": "occurred",
                    "object": "bowl_1", "operation_id": 1, "confirmed_time_s": 0.48}]
        states = [meta]
        for i in range(15):
            t = i * 0.04
            x = 0.01 * i
            states.append({"sim_time_s": t,
                           "arms": {"right_arm": {"ee_pose": [x, 0, 0, 1, 0, 0, 0]}},
                           "objects": {"bowl_1": {"pose": [x, 0, 0, 1, 0, 0, 0]}}})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for path, rows in ((root / "env0_seed111.states.jsonl", states),
                               (root / "env0_seed111.actions.jsonl", actions)):
                path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            target = root / "targets.json"
            target.write_text(json.dumps({"stack_bowls": {"objects": ["bowl0"]}}), encoding="utf-8")
            result = root / "_result.json"
            result.write_text(json.dumps({"success_rate": 1.0, "score": 100.0}), encoding="utf-8")
            try:
                output, timing, document, _ = mc.compute(root, result_path=result, targets_path=target)
                agg = document["aggregate"]
                self.assertEqual(agg["first_selection_accuracy"], 1.0)
                self.assertEqual(agg["all_selection_accuracy"], 1.0)
                self.assertEqual(agg["grasp_stability"], 1.0)
                self.assertEqual(agg["transport_stability"], 1.0)
                self.assertAlmostEqual(agg["path_length_sum_m"], 0.14)
                self.assertAlmostEqual(agg["linear_speed_peak_m_s"], 0.25)
                self.assertEqual(agg["task_success_rate"], 1.0)
                self.assertEqual(agg["task_score"], 100.0)
                self.assertTrue(output.exists())
                self.assertTrue(timing.exists())
            finally:
                result.unlink(missing_ok=True)

    def test_old_candidate_schema_and_censored_denominators(self):
        meta = {"task": "stack_bowls", "candidates": {
            "bowl_sim": {"inst_name": "bowl_sim", "label": "bowl2"}}}
        actions = [{"kind": "action", "arm": "left_arm", "action": "grasp", "event": "occurred",
                    "object": "bowl_sim", "operation_id": 1, "confirmed_time_s": 1.0},
                   {"kind": "action", "arm": "right_arm", "action": "grasp_invalid",
                    "event": "occurred", "confirmed_time_s": 2.0}]
        selection = mc.selection_metrics(actions, meta, {"stack_bowls": {"objects": ["bowl2"]}})
        stability = mc.grasp_stability_metrics(actions)
        self.assertIsNone(selection["first_selection_correct"])
        self.assertEqual(stability["stability"], 0.5)
        self.assertNotIn("post_grasp_outcome_stability", stability)
        self.assertIsNone(mc.transport_metrics(actions)["stability"])
        self.assertEqual(stability["censored_hold_count"], 1)

    def test_sparc_and_jerk_are_finite(self):
        samples = []
        for i in range(100):
            t = i / 25
            samples.append((t, [0.1 * np.sin(t), 0, 0, 1, 0, 0, 0]))
        result = mc.arm_kinematics(samples)
        self.assertTrue(np.isfinite(result["sparc"]))
        self.assertTrue(np.isfinite(result["jerk_rms_m_s3"]))




    def test_official_episode_success_uses_details(self):
        result = {"available": True, "success_rate": 0.5,
                  "details": {"0": {"layout_id": 123, "success": True},
                              "1": {"layout_id": 456, "success": False}}}
        self.assertIs(mc.official_episode_success(result, "env0_seed123", 123, 2), True)
        self.assertIs(mc.official_episode_success(result, "env1_seed456", 456, 2), False)


if __name__ == "__main__":
    unittest.main()
