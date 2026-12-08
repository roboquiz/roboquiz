import json
from pathlib import Path
import unittest

from Metrics.engine import ArmTracker, contact_evidence


CONFIG = json.loads(Path(__file__).with_name("actions.json").read_text())


def garment(distance, vectors=None):
    return {
        "status": "available_geometric",
        "evidence_type": "garment_surface_distance",
        "finger_surface_distances_m": [distance, distance],
        "finger_to_surface_vectors_m": vectors or [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]],
    }


class AdapterEvidenceTests(unittest.TestCase):
    def test_garment_evidence_has_contact_hysteresis(self):
        self.assertTrue(contact_evidence(garment(0.005), CONFIG)["grasp"])
        # Nearest-vertex directions are undefined once cloth overlaps a finger
        # bound, so they must not be treated like opposing rigid contact forces.
        same_direction = [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
        self.assertTrue(contact_evidence(garment(0.005, same_direction), CONFIG)["grasp"])
        self.assertFalse(contact_evidence(garment(0.005), CONFIG)["lost"])
        self.assertTrue(contact_evidence(garment(0.030), CONFIG)["lost"])

    def test_garment_grasp_and_release(self):
        events = []
        tracker = ArmTracker(CONFIG, "left_arm", events.append)
        for t in (0.00, 0.04, 0.08):
            tracker.sample(t, 0.5, {"cloth": garment(0.005)}, {})
        self.assertEqual([e.get("action") for e in events], ["grasp"])
        self.assertEqual(events[0]["evidence_type"], "garment_surface_geometry")
        tracker.sample(0.12, 0.6, {"cloth": garment(0.030)}, {})
        tracker.sample(0.20, 0.6, {"cloth": garment(0.030)}, {})
        self.assertEqual([e.get("action") for e in events], ["grasp", "release"])

    def test_clear_garment_closure_is_invalid_not_undetermined(self):
        events = []
        tracker = ArmTracker(CONFIG, "left_arm", events.append)
        for t, opening in ((0.00, 1.0), (0.04, 0.5), (0.08, 0.5), (0.16, 0.5), (0.20, 0.7)):
            tracker.sample(t, opening, {"cloth": garment(0.030)}, {})
        self.assertEqual([e.get("action") for e in events], ["grasp_invalid"])

    def test_push_requires_sustained_force_and_movement(self):
        events = []
        tracker = ArmTracker(CONFIG, "left_arm", events.append)
        pair = {"status": "available", "finger_force_norms_n": [0.2, 0.0]}
        for index in range(10):
            t = 0.04 * index
            pose = [0.001 * index, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
            tracker.sample(t, 1.0, {"block": pair}, {"block": {"pose": pose}})
        pushes = [event for event in events if event.get("action") == "push"]
        self.assertEqual(len(pushes), 1)
        self.assertAlmostEqual(pushes[0]["onset_time_s"], 0.0)
        self.assertGreaterEqual(pushes[0]["contact_duration_s"], 0.3)
        self.assertEqual(pushes[0]["object"], "block")

    def test_push_does_not_count_brief_or_missing_force_or_hold(self):
        events = []
        tracker = ArmTracker(CONFIG, "left_arm", events.append)
        force = {"status": "available", "finger_force_norms_n": [0.2, 0.0]}
        absent = {"status": "available", "finger_force_norms_n": [0.0, 0.0]}
        for index in range(10):
            pair = absent if index == 5 else force
            tracker.sample(index * 0.04, 1.0, {"block": pair},
                           {"block": {"pose": [index * 0.001, 0, 0, 1, 0, 0, 0]}})
        self.assertFalse(any(event.get("action") == "push" for event in events))
        tracker.hold = {"object": "block"}
        for index in range(10, 20):
            tracker.detect_push(index * 0.04, {"block": force},
                                {"block": {"pose": [index * 0.001, 0, 0, 1, 0, 0, 0]}})
        self.assertFalse(any(event.get("action") == "push" for event in events))

    def test_unavailable_garment_remains_undetermined(self):
        events = []
        tracker = ArmTracker(CONFIG, "left_arm", events.append)
        unavailable = {"status": "unavailable", "reason": "mesh read failed"}
        for t, opening in ((0.00, 1.0), (0.04, 0.5), (0.08, 0.5), (0.16, 0.5), (0.20, 0.7)):
            tracker.sample(t, opening, {"cloth": unavailable}, {})
        self.assertEqual([e.get("reason") for e in events], ["grasp_undetermined"])


if __name__ == "__main__":
    unittest.main()
