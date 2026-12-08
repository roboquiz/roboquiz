"""Offline display-submission checks; never connects to X11 or a screen."""
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from tools.color_player import app


class FakeTk:
    def __init__(self):
        self.background = None
        self.calls = []
        self.submissions = []
        self.jobs = {}
        self.destroyed = False
        self.quit_called = False

    def withdraw(self): pass
    def title(self, _title): pass
    def overrideredirect(self, _value): pass
    def geometry(self, _value): pass
    def bind(self, *_args): pass
    def deiconify(self): pass
    def lift(self): pass

    def configure(self, *, bg):
        self.background = bg
        self.calls.append(("configure", bg))

    def update_idletasks(self):
        self.submissions.append((self.background, time.time(), time.monotonic()))
        self.calls.append(("update", self.background))

    def after(self, delay, callback, *args):
        job = len(self.jobs) + 1
        self.jobs[job] = (delay, callback, args)
        return job

    def after_cancel(self, job):
        self.jobs.pop(job, None)

    def mainloop(self):
        self.calls.append(("mainloop", None))

    def quit(self): self.quit_called = True
    def destroy(self): self.destroyed = True


class DisplayEventTests(unittest.TestCase):
    monitor = {"width": 1920, "height": 1080, "x": 0, "y": 0}

    def player(self, events=None, advance=None):
        root = FakeTk()
        with patch.object(app.tk, "Tk", return_value=root), \
                patch.object(app, "GlobalKeys", side_effect=RuntimeError("no X11 in test")):
            player = app.ColorPlayer(["#ff0000", "#00ff00"], 2, 0, self.monitor, events, advance)
        return player, root

    def gated_player(self, directory):
        directory = Path(directory)
        identity = {"protocol": "t1_start_sync_v1", "sessionId": "session", "nonce": "nonce"}
        session = {**identity, "parentPid": os.getpid(), "timeoutSec": 120,
                   "colorCount": 2, "colorDurationSec": 2}
        (directory / "session.json").write_text(json.dumps(session))
        events = app.DisplayEvents(directory / "events.jsonl", "session", "nonce")
        gate = app.ColorAdvanceGate(directory, "session", "nonce", color_count=2, duration=2)
        player, root = self.player(events, gate)
        return player, root, identity

    def test_color_submissions_are_flushed_in_order_with_identity_and_true_clock_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "display.jsonl"
            player, root = self.player(app.DisplayEvents(path, "session-7", "nonce-9"))
            player.play()
            # Read while the player is still alive: events must already be flushed.
            first = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual([row["index"] for row in first], [-1, 0])
            self.assertEqual(root.jobs[player.job][0], 2000)
            player._show(1)
            player._show(2)
            player.close()
            player.close()  # No duplicate close acknowledgement.
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual([row["type"] for row in rows], ["display_submitted"] * 4 + ["player_closed"])
            self.assertEqual([(row["index"], row["phase"], row["color"]) for row in rows[:-1]], [
                (-1, "black", "#000000"), (0, "color", "#ff0000"),
                (1, "color", "#00ff00"), (2, "black", "#000000"),
            ])
            for row in rows:
                self.assertEqual(row["sessionId"], "session-7")
                self.assertEqual(row["nonce"], "nonce-9")
                self.assertIsInstance(row["wallTimeSec"], float)
                self.assertIsInstance(row["monotonicTimeSec"], float)
            for row, (_, wall, mono) in zip(rows[:-1], root.submissions):
                self.assertGreaterEqual(row["wallTimeSec"], wall)
                self.assertGreaterEqual(row["monotonicTimeSec"], mono)
                self.assertEqual(row["displayAcknowledgement"], "tk_update_idletasks_not_physical_flip")
            self.assertEqual([row["monotonicTimeSec"] for row in rows], sorted(row["monotonicTimeSec"] for row in rows))
            self.assertTrue(root.destroyed)

    def test_initial_log_failure_aborts_before_any_color_and_exits_unsuccessfully(self):
        with tempfile.TemporaryDirectory() as directory:
            # Opening a directory as the JSONL file must fail, not be ignored.
            player, root = self.player(app.DisplayEvents(directory, "session", "nonce"))
            self.assertIsNotNone(player.failure)
            self.assertEqual(root.background, "black")
            self.assertTrue(root.quit_called)
            self.assertFalse(root.jobs)
            with self.assertRaisesRegex(RuntimeError, "event processing failed"):
                player.run()
            self.assertTrue(root.destroyed)

    def test_log_failure_during_color_stops_timers_and_blackens_window(self):
        with tempfile.TemporaryDirectory() as directory:
            events = app.DisplayEvents(Path(directory) / "events.jsonl", "session", "nonce")
            player, root = self.player(events)
            with patch.object(events, "append", side_effect=OSError("disk full")):
                player.play()
                self.assertIsNone(player.job)
                self.assertEqual(root.background, "black")
                self.assertTrue(root.quit_called)
                self.assertIsNotNone(player.failure)
                with self.assertRaisesRegex(RuntimeError, "disk full"):
                    player.run()
            rows = [json.loads(line) for line in events.path.read_text().splitlines()]
            self.assertEqual([row["index"] for row in rows], [-1])

    def test_legacy_player_retains_timing_without_requiring_log(self):
        player, root = self.player()
        player.play()
        self.assertEqual(root.background, "#ff0000")
        self.assertEqual(root.jobs[player.job][0], 2000)
        self.assertEqual(root.submissions, [])
        player._show(2)
        self.assertEqual(root.background, "black")
        player.close()
        self.assertTrue(root.destroyed)

    def test_partial_or_blank_sync_arguments_are_rejected_before_monitor_access(self):
        for args in [
            ["--events-file", "events.jsonl"],
            ["--session-id", "session", "--sync-nonce", "nonce"],
            ["--events-file", "events.jsonl", "--session-id", " ", "--sync-nonce", "nonce"],
            ["--advance-dir", "/tmp/sync"],
        ]:
            with self.subTest(args=args), patch("sys.argv", ["color-player", "RGBR", *args]), \
                    patch.object(app, "get_monitors") as monitors, patch("sys.stderr"):
                with self.assertRaises(SystemExit) as result:
                    app.main()
                self.assertEqual(result.exception.code, 2)
                monitors.assert_not_called()

    def test_each_color_requires_its_ack_and_minimum_duration_before_final_black(self):
        with tempfile.TemporaryDirectory() as directory:
            player, root, identity = self.gated_player(directory)
            with patch.object(app.time, "monotonic", return_value=100):
                player.play()
            self.assertEqual(root.background, "#ff0000")
            with patch.object(app.time, "monotonic", return_value=103):
                player._wait_for_ack(0, 100)
            self.assertEqual(root.background, "#ff0000")  # Past 2s still waits for inference.
            (Path(directory) / "color_0000_ack.json").write_text(json.dumps({**identity, "index": 0, "status": "ok"}))
            with patch.object(app.time, "monotonic", return_value=101):
                player._wait_for_ack(0, 100)
            self.assertEqual(root.background, "#ff0000")  # An early ACK cannot shorten 2s.
            with patch.object(app.time, "monotonic", return_value=103):
                player._wait_for_ack(0, 100)
            self.assertEqual(root.background, "#00ff00")
            (Path(directory) / "color_0001_ack.json").write_text(json.dumps({**identity, "index": 1, "status": "ok"}))
            with patch.object(app.time, "monotonic", return_value=104):
                player._wait_for_ack(1, 103)
            self.assertEqual(root.background, "#00ff00")
            with patch.object(app.time, "monotonic", return_value=105.1):
                player._wait_for_ack(1, 103)
            self.assertEqual(root.background, "black")
            self.assertTrue(player._sequence_complete)
            self.assertIsNone(player.failure)
            player.close()
            rows = [json.loads(line) for line in player.events.path.read_text().splitlines()]
            self.assertEqual([row["index"] for row in rows if row["type"] == "display_submitted"], [-1, 0, 1, 2])

    def test_mismatched_or_failed_acks_abort_without_successful_terminal_event(self):
        for update in [{"sessionId": "other"}, {"nonce": "stale"}, {"protocol": "wrong"},
                       {"index": 1}, {"index": False}, {"status": "error", "error": "RPC failed"}]:
            with self.subTest(update=update), tempfile.TemporaryDirectory() as directory:
                player, root, identity = self.gated_player(directory)
                with patch.object(app.time, "monotonic", return_value=100): player.play()
                ack = {**identity, "index": 0, "status": "ok", **update}
                (Path(directory) / "color_0000_ack.json").write_text(json.dumps(ack))
                with patch.object(app.time, "monotonic", return_value=103): player._wait_for_ack(0, 100)
                self.assertEqual(root.background, "black")
                self.assertTrue(root.quit_called)
                self.assertIsNotNone(player.failure)
                rows = [json.loads(line) for line in player.events.path.read_text().splitlines()]
                self.assertIn("player_error", [row["type"] for row in rows])
                self.assertFalse(any(row.get("index") == 2 for row in rows))

    def test_timeout_cancellation_and_parent_exit_abort_to_black(self):
        for failure in ["timeout", "cancel", "parent_exit"]:
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as directory:
                player, root, identity = self.gated_player(directory)
                with patch.object(app.time, "monotonic", return_value=100): player.play()
                if failure == "cancel":
                    (Path(directory) / "cancel.json").write_text(json.dumps({**identity, "reason": "operator stop"}))
                with patch.object(app.time, "monotonic", return_value=220 if failure == "timeout" else 101), \
                        patch.object(app.os, "kill", side_effect=ProcessLookupError() if failure == "parent_exit" else None):
                    player._wait_for_ack(0, 100)
                self.assertEqual(root.background, "black")
                self.assertTrue(root.quit_called)
                self.assertIsNotNone(player.failure)
                with self.assertRaisesRegex(RuntimeError, "failed"):
                    player.run()

    def test_gated_manual_keys_cannot_start_or_replay_and_early_close_is_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            player, root, identity = self.gated_player(directory)
            player._manual_play()
            self.assertFalse(player._play_started)
            self.assertEqual(root.background, "black")
            with patch.object(app.time, "monotonic", return_value=100): player.play()
            player._manual_play()
            self.assertEqual(player.current_index, 0)
            player.close()
            self.assertTrue(root.destroyed)
            with self.assertRaisesRegex(RuntimeError, "closed before final black"):
                player.run()


if __name__ == "__main__":
    unittest.main()
