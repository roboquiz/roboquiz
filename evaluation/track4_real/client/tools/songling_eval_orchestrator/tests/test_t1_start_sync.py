"""Offline T1 startup gates; no ROS, policy connection or real process is used."""
import json
import copy
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import EvalError, EvalOrchestrator, atomic_json


class FakeClient:
    running = True

    def status(self):
        return {"running": self.running}


class FakePlayer:
    def __init__(self, test):
        self.test = test
        self.running = False
        self.command = None
        self.after_start = test.complete

    def start(self, command, *_args, **_kwargs):
        self.test.assertTrue((self.test.sync_dir / "client_ready.json").exists())
        self.test.timeline.append("player_started")
        self.command = command
        self.running = True
        if self.after_start:
            self.after_start()
        return self.status()

    def status(self):
        return {"running": self.running, "returncode": None}


class FakeHeldArms:
    def __init__(self, test):
        self.test = test
        self.holding = True
        self.target = {"left": [.01] * 7, "right": [-.02] * 7}
        self.restored_targets = []

    def status(self):
        return {"holding": self.holding, "holdingTarget": copy.deepcopy(self.target)}

    def release_hold(self):
        self.test.timeline.append("hold_released")
        self.holding = False

    def hold(self, target=None):
        self.test.timeline.append("hold_restored")
        self.restored_targets.append(copy.deepcopy(target))
        self.holding = True
        return {"success": True, "stoppedConfirmed": True, "target": copy.deepcopy(target)}


class T1StartSyncTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.timeline = []
        self.session = {
            "id": "session-A", "taskId": "T1", "status": "running",
            "packagePath": str(self.root), "rollout": 1, "rolloutCode": "ID1", "modelId": "test",
            "manifest": {"layout": {"id": "layout-A"}, "rgbStimulus": {
                "enabled": True, "required": True, "status": "black_waiting",
                "durationSec": 2.0, "sequence": "RGBR", "script": "/fake/player.sh",
            }},
        }
        self.o = object.__new__(EvalOrchestrator)
        self.o.robot_code = "songling"
        self.o.current = self.session
        self.o.lock = threading.RLock()
        self.o.motion_cancel = threading.Event()
        self.o.client = FakeClient()
        self.o._motion_gate = self.check_motion
        self.o._event = lambda _p, name, _detail: self.timeline.append(name)
        self.o.policy_url = lambda: "ws://unused"
        self.arms = FakeHeldArms(self)
        self.o._arms = lambda: self.arms
        self.o.rgb_player = FakePlayer(self)
        self.sync = self.o._prepare_t1_start_sync(self.session)
        self.sync_dir = Path(self.sync["directory"])
        self.config = {"client": {"arguments": ["--execute-actions"]}}

    def check_motion(self):
        if self.o.motion_cancel.is_set():
            raise EvalError("cancelled", 409, "software_stop_latched")

    def identity(self):
        return self.o._t1_sync_identity(self.sync)

    def ready(self, **extra):
        self.timeline.append("client_ready")
        atomic_json(self.sync_dir / "client_ready.json", {
            **self.identity(), "temporalCapability": {"mode": "single_current_frame", "memory": False},
            **extra,
        })

    def complete(self, **extra):
        self.timeline.extend(["first_frame_captured", "all_color_inferences_completed", "final_black_submitted"])
        atomic_json(self.sync_dir / "first_frame_ready.json", {
            **self.identity(), "firstFrameSourceStamps": {"head": 1.0},
        })
        atomic_json(self.sync_dir / "observation_complete.json", {
            **self.identity(), "completedColorCount": 4, "observationOnlyChunks": 3,
            "finalBlackConfirmed": True, "lastChunkRetained": True, **extra,
        })

    def assert_no_permit_or_release(self):
        self.assertFalse((self.sync_dir / "execute.json").exists())
        self.assertNotIn("hold_released", self.timeline)

    def test_sequence_waits_for_real_client_ready_and_hold_waits_for_all_colors(self):
        outcome = []

        def run():
            try:
                self.o._synchronize_t1_start(self.session, self.config)
            except Exception as exc:
                outcome.append(exc)

        worker = threading.Thread(target=run)
        worker.start()
        time.sleep(.08)
        self.assertFalse(self.o.rgb_player.running)
        self.assert_no_permit_or_release()
        self.ready()
        worker.join(timeout=2)
        self.assertFalse(worker.is_alive())
        self.assertEqual(outcome, [])
        self.assertLess(self.timeline.index("client_ready"), self.timeline.index("player_started"))
        self.assertLess(self.timeline.index("final_black_submitted"), self.timeline.index("hold_released"))
        self.assertLess(self.timeline.index("hold_released"), self.timeline.index("t1_execute_permitted"))
        permit = json.loads((self.sync_dir / "execute.json").read_text())
        self.assertEqual(permit["nonce"], self.sync["nonce"])
        self.assertEqual(self.session["t1Phase"], "executing")
        self.assertFalse(self.sync["nativeTemporalCapability"]["memory"])
        command = self.o.rgb_player.command
        self.assertEqual(command[command.index("--advance-dir") + 1], str(self.sync_dir))
        self.assertEqual(command[command.index("--session-id") + 1], self.session["id"])

    def test_first_frame_alone_does_not_release_hold(self):
        self.ready()

        def first_frame_only():
            atomic_json(self.sync_dir / "first_frame_ready.json", self.identity())

        self.o.rgb_player.after_start = first_frame_only
        self.sync["observationTimeoutSec"] = .01
        with self.assertRaisesRegex(EvalError, "observation_complete.json"):
            self.o._synchronize_t1_start(self.session, self.config)
        self.assert_no_permit_or_release()
        self.assertTrue((self.sync_dir / "cancel.json").exists())

    def test_normal_stop_without_motion_cancel_prevents_color_start(self):
        self.ready()
        self.session["status"] = "stopping"
        self.assertFalse(self.o.motion_cancel.is_set())
        with self.assertRaises(EvalError):
            self.o._synchronize_t1_start(self.session, self.config)
        self.assertFalse(self.o.rgb_player.running)
        self.assert_no_permit_or_release()

    def test_stop_after_first_frame_prevents_execute_even_if_complete_file_exists(self):
        self.ready()

        def stopped_completion():
            self.complete()
            self.session["status"] = "stopping"

        self.o.rgb_player.after_start = stopped_completion
        with self.assertRaises(EvalError):
            self.o._synchronize_t1_start(self.session, self.config)
        self.assert_no_permit_or_release()

    def test_wrong_session_marker_is_rejected(self):
        self.ready(nonce="old-session-nonce")
        with self.assertRaisesRegex(EvalError, "会话身份"):
            self.o._synchronize_t1_start(self.session, self.config)
        self.assertFalse(self.o.rgb_player.running)
        self.assert_no_permit_or_release()

    def test_client_exit_is_detected_before_playing(self):
        self.ready()
        self.o.client.running = False
        with self.assertRaisesRegex(EvalError, "Client.*退出"):
            self.o._synchronize_t1_start(self.session, self.config)
        self.assertFalse(self.o.rgb_player.running)
        self.assert_no_permit_or_release()

    def test_missing_ready_times_out_without_playing(self):
        self.sync["timeoutSec"] = .01
        with self.assertRaisesRegex(EvalError, "client_ready.json.*超时"):
            self.o._synchronize_t1_start(self.session, self.config)
        self.assertFalse(self.o.rgb_player.running)
        self.assert_no_permit_or_release()

    def test_incomplete_colors_or_missing_black_cannot_execute(self):
        self.ready()
        self.o.rgb_player.after_start = lambda: self.complete(finalBlackConfirmed=False)
        with self.assertRaisesRegex(EvalError, "确认不完整"):
            self.o._synchronize_t1_start(self.session, self.config)
        self.assert_no_permit_or_release()

    def test_cancel_marker_disk_error_does_not_block_stop_cleanup(self):
        with patch("core.atomic_json", side_effect=OSError("disk full")):
            self.o._cancel_t1_start_sync(self.session, "stop")
        self.assertIn("disk full", self.session["manifest"]["warnings"][-1])

    def test_permit_staging_failure_keeps_existing_hold(self):
        self.ready()
        real_write = atomic_json

        def fail_staging(path, data):
            if Path(path).name == "execute.pending.json":
                raise OSError("cannot create permit")
            return real_write(path, data)

        with patch("core.atomic_json", side_effect=fail_staging), self.assertRaises(OSError):
            self.o._synchronize_t1_start(self.session, self.config)
        self.assert_no_permit_or_release()
        self.assertTrue(self.arms.holding)

    def test_permit_rename_failure_restores_exact_held_target(self):
        self.ready()
        target_before = copy.deepcopy(self.arms.target)
        real_replace = os.replace

        def fail_publish(source, destination):
            if Path(destination).name == "execute.json":
                raise OSError("permit rename failed")
            return real_replace(source, destination)

        with patch("core.os.replace", side_effect=fail_publish), self.assertRaises(OSError):
            self.o._synchronize_t1_start(self.session, self.config)
        self.assertFalse((self.sync_dir / "execute.json").exists())
        self.assertTrue((self.sync_dir / "cancel.json").exists())
        self.assertEqual(self.arms.restored_targets, [target_before])
        self.assertTrue(self.arms.holding)

    def test_stop_that_owns_cleanup_is_not_overridden_by_permit_rollback(self):
        self.ready()
        real_replace = os.replace

        def stopped_publish(source, destination):
            if Path(destination).name == "execute.json":
                self.session["status"] = "stopping"
                raise OSError("stop already owns hold")
            return real_replace(source, destination)

        with patch("core.os.replace", side_effect=stopped_publish), self.assertRaises(OSError):
            self.o._synchronize_t1_start(self.session, self.config)
        self.assertFalse((self.sync_dir / "execute.json").exists())
        self.assertEqual(self.arms.restored_targets, [])

    def test_event_write_failure_after_grant_never_restores_old_target(self):
        self.ready()
        event = self.o._event

        def fail_after_grant(path, kind, data):
            if kind == "t1_execute_permitted":
                raise OSError("event log disk full")
            return event(path, kind, data)

        self.o._event = fail_after_grant
        self.o._synchronize_t1_start(self.session, self.config)
        self.assertTrue((self.sync_dir / "execute.json").exists())
        self.assertFalse((self.sync_dir / "cancel.json").exists())
        self.assertEqual(self.arms.restored_targets, [])
        self.assertEqual(self.sync["phase"], "executing")
        self.assertIn("event log disk full", self.session["manifest"]["warnings"][-1])

    def test_manifest_write_failure_after_grant_never_cancels_successful_handoff(self):
        self.ready()
        real_write = atomic_json

        def fail_after_grant(path, data):
            if Path(path).name == "manifest.json" and self.sync["phase"] == "executing":
                raise OSError("manifest disk full")
            return real_write(path, data)

        with patch("core.atomic_json", side_effect=fail_after_grant):
            self.o._synchronize_t1_start(self.session, self.config)
        self.assertTrue((self.sync_dir / "execute.json").exists())
        self.assertFalse((self.sync_dir / "cancel.json").exists())
        self.assertEqual(self.arms.restored_targets, [])
        self.assertEqual(self.sync["phase"], "executing")

    def test_only_songling_t1_with_enabled_player_gets_a_gate(self):
        for task, robot, enabled in [("T2", "songling", True), ("T3", "songling", True),
                                     ("T1", "tianyi", True), ("T1", "songling", False)]:
            with self.subTest(task=task, robot=robot, enabled=enabled):
                self.o.robot_code = robot
                session = {"taskId": task, "manifest": {"rgbStimulus": {
                    "enabled": enabled, "status": "black_waiting"}}}
                self.assertIsNone(self.o._prepare_t1_start_sync(session))

    def test_descriptor_has_timing_but_no_color_answers(self):
        descriptor = json.loads((self.sync_dir / "session.json").read_text())
        self.assertEqual(descriptor["parentPid"], os.getpid())
        self.assertEqual(descriptor["colorCount"], 4)
        self.assertEqual(descriptor["colorDurationSec"], 2.0)
        self.assertEqual(descriptor["policyMode"], "per_color_inference_gated")
        self.assertNotIn("RGBR", json.dumps(descriptor))
        self.assertNotIn("instruction", descriptor)


if __name__ == "__main__":
    unittest.main()
