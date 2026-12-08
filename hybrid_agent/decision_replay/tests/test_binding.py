"""Regression tests for equal-image aliasing, shared descriptions and fail-closed positions."""

import copy
from pathlib import Path
import tempfile
import unittest

from pyrualean_full.decision_replay.binding import positions, replace_panels, wire
from pyrualean_full.decision_replay.common import ReplayError, file_ref, read, write


class BindingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        (root / "same.png").write_bytes(b"same image bytes")
        (root / "new.png").write_bytes(b"replacement bytes")
        self.original = {"type": "image_ref", **file_ref(root / "same.png")}
        self.replacement = file_ref(root / "new.png")
        self.call = {
            "forecast_id": "f002",
            "policy_cell": {"call_id": "call_1"},
            "panel_sha256": [self.original["sha256"]],
        }
        self.body = {
            "model": "frozen-model",
            "messages": [
                {"role": "user", "content": [copy.deepcopy(self.original)]},
                {"role": "tool", "tool_call_id": "call_1", "content": "two forecasts"},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "Images returned by tool call call_1 (cam_head_SYNTHETIC_f001.png, "
                                "cam_head_SYNTHETIC_f002.png); they are not part of the text result."
                            ),
                        },
                        copy.deepcopy(self.original),
                        copy.deepcopy(self.original),
                    ],
                },
            ],
        }
        write(root / "request.json", {"request": self.body, "request_sha256": "source-wire-sha"})
        self.case = {
            "case_id": "episode__f002",
            "forecast_id": "f002",
            "decision_group_id": "episode__request_1",
            "source_call": self.call,
            "consumption": {
                "qualified": True,
                "positions": positions(self.body, self.call),
                "consumer": {"request": file_ref(root / "request.json")},
            },
        }

    def test_equal_bytes_do_not_identify_an_occurrence(self):
        body, proof = replace_panels(self.case, [self.replacement], "blank")
        self.assertEqual(body["messages"][0], self.body["messages"][0])
        self.assertEqual(body["messages"][2]["content"][1], self.original)
        self.assertEqual(body["messages"][2]["content"][2]["sha256"], self.replacement["sha256"])
        self.assertIn("For forecast f002 only", body["messages"][2]["content"][0]["text"])
        self.assertEqual(len(proof["other_images"]), 2)
        self.assertEqual(read(self.case["consumption"]["consumer"]["request"]["path"])["request"], self.body)

    def test_wrong_tool_call_cannot_fall_back_to_sha(self):
        self.call["policy_cell"]["call_id"] = "different_call"
        with self.assertRaises(ReplayError):
            positions(self.body, self.call)

    def test_historical_occurrence_is_not_initial_consumption(self):
        self.body["messages"].append({"role": "assistant", "content": "already consumed"})
        with self.assertRaises(ReplayError):
            positions(self.body, self.call)

    def test_manifest_position_tampering_is_rejected(self):
        self.case["consumption"]["positions"][0]["part_index"] = 1
        with self.assertRaises(ReplayError):
            replace_panels(self.case, [self.replacement], "gt")

    def test_replacement_sha_is_rechecked(self):
        Path(self.replacement["path"]).write_bytes(b"tampered")
        with self.assertRaises(ReplayError):
            replace_panels(self.case, [self.replacement], "gt")

    def test_head_only_controls_preserve_other_forecast_and_share_view_notice(self):
        notices = {}
        for condition in ("blank_head", "gt_head", "irasim_head"):
            body, proof = replace_panels(self.case, [self.replacement], condition)
            self.assertEqual(body["messages"][0], self.body["messages"][0])
            self.assertEqual(body["messages"][2]["content"][1], self.original)
            self.assertTrue(proof["unchanged_history_and_other_forecasts_exact"])
            notices[condition] = proof["target_description_additions"][0]["appended_text"]
            self.assertIn("For forecast f002 only", notices[condition])
            self.assertIn("wrist-camera future tiles are unavailable", notices[condition])
        self.assertEqual(notices["gt_head"], notices["irasim_head"])
        self.assertTrue(notices["blank_head"].startswith(notices["gt_head"]))

    def test_common_visibility_notice_only_modifies_target(self):
        notice = "Future tiles later than +1.60s are unavailable in every condition."
        suffixes = {}
        for condition in ("gt", "blank", "motus"):
            body, proof = replace_panels(self.case, [self.replacement], condition, visibility_notice=notice)
            self.assertTrue(proof["unchanged_history_and_other_forecasts_exact"])
            self.assertEqual(body["messages"][2]["content"][1], self.original)
            suffixes[condition] = proof["target_description_additions"][0]["appended_text"]
            self.assertIn("For forecast f002 only: " + notice, suffixes[condition])
        self.assertEqual(suffixes["gt"], suffixes["motus"])
        self.assertTrue(suffixes["blank"].startswith(suffixes["gt"]))

    def test_blob_relocation_preserves_wire_but_not_different_bytes(self):
        relocated = Path(self.temp.name) / "relocated.png"
        relocated.write_bytes(Path(self.original["path"]).read_bytes())
        other = {"type": "image_ref", **file_ref(relocated)}
        self.assertEqual(wire(other), wire(self.original))
        relocated.write_bytes(b"different bytes")
        with self.assertRaises(ReplayError):
            wire(other)


if __name__ == "__main__":
    unittest.main()
