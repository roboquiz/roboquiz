import argparse
import ast
import inspect
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.songling_eval_orchestrator import capture_piper_feedback as capture


class CapturePiperFeedbackTest(unittest.TestCase):
    def frame(self, identifier=0x2A8, value=-7200, dlc=8):
        payload = value.to_bytes(4, "big", signed=True) + bytes.fromhex("00014000")
        return capture.CAN_FRAME.pack(identifier, dlc, payload)

    def decode(self, raw):
        return capture.decode_can_frame(raw, "can_left", 1_000_000_000)

    def test_negative_gripper_keeps_original_bytes_and_exact_signed_value(self):
        raw = self.frame()
        record = self.decode(raw)
        self.assertEqual(record["gripper_raw"], -7200)
        self.assertEqual(record["gripper_metres"], -0.0072)
        self.assertTrue(record["flags"]["negative_gripper"])
        self.assertEqual(record["framehex"], raw.hex())
        self.assertEqual(record["rawhex"], raw[8:].hex())
        self.assertEqual(record["can_id"], "0x2A8")
        self.assertEqual(record["walltime"], "1970-01-01T00:00:01.000000+00:00")
        self.assertEqual(record["gripper_status_byte"], 0x40)

    def test_zero_and_positive_gripper_are_not_marked_negative(self):
        for value in (0, 7200, 80000):
            record = self.decode(self.frame(value=value))
            self.assertEqual(record["gripper_raw"], value)
            self.assertFalse(record["flags"]["negative_gripper"])

    def test_short_or_invalid_dlc_never_decodes_or_reuses_gripper(self):
        for dlc in (0, 4, 7, 9, 15):
            with self.subTest(dlc=dlc):
                record = self.decode(self.frame(dlc=dlc))
                self.assertTrue(record["flags"]["dlc_not_8"])
                self.assertEqual(record["flags"]["invalid_dlc"], dlc > 8)
                self.assertEqual(len(record["rawhex"]), min(dlc, 8) * 2)
                self.assertNotIn("gripper_raw", record)
                self.assertEqual(len(record["payload_storage_hex"]), 16)

    def test_flagged_frames_are_retained_but_not_interpreted_as_gripper(self):
        for mask, flag in ((capture.CAN_RTR_FLAG, "rtr"),
                           (capture.CAN_EFF_FLAG, "extended"),
                           (capture.CAN_ERR_FLAG, "error")):
            record = self.decode(self.frame(identifier=0x2A8 | mask))
            self.assertTrue(record["flags"][flag])
            self.assertTrue(capture.selected_frame(record))
            self.assertNotIn("gripper_raw", record)
        # Bus error classes are recorded even though they are not feedback IDs.
        self.assertTrue(capture.selected_frame(self.decode(self.frame(identifier=capture.CAN_ERR_FLAG | 0x40))))

    def test_nonclassic_lengths_are_preserved_without_payload_decoding(self):
        for raw in (b"", b"short", self.frame() + bytes(56)):
            record = self.decode(raw)
            self.assertTrue(record["flags"]["malformed_frame"])
            self.assertEqual(record["framehex"], raw.hex())
            self.assertNotIn("gripper_raw", record)

    def test_only_requested_feedback_ids_and_errors_are_selected(self):
        expected = {0x2A1, 0x2A5, 0x2A6, 0x2A7, 0x2A8, *range(0x261, 0x267)}
        self.assertEqual(capture.FEEDBACK_IDS, expected)
        filters = list(struct.iter_unpack("=II", capture.feedback_filters()))
        self.assertEqual({identifier for identifier, _mask in filters}, expected)
        self.assertTrue(all(mask == capture.CAN_EFF_MASK for _identifier, mask in filters))
        for identifier in (0x151, 0x152, 0x159, 0x2A2, 0x123):
            self.assertFalse(capture.selected_frame(self.decode(self.frame(identifier=identifier))))

    def test_statistics_count_each_interface_and_flag_without_coercing_values(self):
        stats = {"frames": 0, "interfaces": {}}
        for record in (self.decode(self.frame()), self.decode(self.frame(value=12000)),
                       capture.decode_can_frame(self.frame(dlc=4), "can_right", 1_000_000_000)):
            capture.add_to_stats(stats, record)
        self.assertEqual(stats["frames"], 3)
        left = stats["interfaces"]["can_left"]
        self.assertEqual(left["flags"]["negative_gripper"], 1)
        self.assertEqual(left["gripper_samples"], 2)
        self.assertEqual(left["gripper_raw_min"], -7200)
        self.assertEqual(left["gripper_raw_max"], 12000)
        self.assertEqual(stats["interfaces"]["can_right"]["gripper_samples"], 0)

    def test_invalid_duration_rejected(self):
        for value in ("0", "-1", "nan", "inf", "text"):
            with self.assertRaises(argparse.ArgumentTypeError):
                capture.positive_seconds(value)
        self.assertEqual(capture.positive_seconds("0.5"), 0.5)

    def test_existing_evidence_is_refused_before_any_socket_is_created(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "evidence.jsonl"
            output.write_text("original evidence\n")
            with patch.object(capture.socket, "socket") as create_socket:
                with self.assertRaises(FileExistsError):
                    capture.capture(["can_left"], 1.0, output)
                create_socket.assert_not_called()
            self.assertEqual(output.read_text(), "original evidence\n")

    def test_tool_has_no_transmit_sdk_ros_or_shell_calls(self):
        tree = ast.parse(inspect.getsource(capture))
        prohibited = {"send", "sendall", "sendto", "sendmsg", "connect", "connect_ex",
                      "ioctl", "system", "popen", "ConnectPort", "EnableArm", "DisableArm"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                self.assertNotIn(node.func.attr, prohibited)
            if isinstance(node, ast.Import):
                self.assertTrue(all(alias.name not in {"rospy", "piper_sdk", "subprocess"} for alias in node.names))
            if isinstance(node, ast.ImportFrom):
                self.assertNotIn(node.module, {"rospy", "piper_sdk", "subprocess"})


if __name__ == "__main__":
    unittest.main()
