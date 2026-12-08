import copy
import hashlib
import json
import os
import shlex
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch
from pathlib import Path

import yaml


TOOL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOL_DIR))

from core import (  # noqa: E402
    ConfigStore,
    EvalError,
    EvalOrchestrator,
    LayoutCatalog,
    ManagedProcess,
    parse_t1_rgb_sequence,
    RosBridge,
    TaskCatalog,
)


class T1RgbSequenceTest(unittest.TestCase):
    def test_operator_sequence_accepts_arbitrary_length(self):
        self.assertEqual(parse_t1_rgb_sequence({
            "taskId": "T1", "setting": "标准现场 layout；灯光 sequence：R→G→B→R",
        }, "RBGR"), "RBGR")
        self.assertEqual(parse_t1_rgb_sequence({
            "taskId": "T1", "setting": "Behavior OOD sequence：R→B→R→G",
        }, "R G B Y R"), "RGBYR")
        self.assertIsNone(parse_t1_rgb_sequence({
            "taskId": "T2", "setting": "ID1 指令；灯光挡位 1",
        }, "RBGR"))

    def test_unknown_t1_setting_is_rejected(self):
        with self.assertRaises(EvalError):
            parse_t1_rgb_sequence({"taskId": "T1", "setting": "未定义 sequence"}, "")
        with self.assertRaises(EvalError):
            parse_t1_rgb_sequence({"taskId": "T1"}, "RANDOM")


class ConfigStoreHorizonTest(unittest.TestCase):
    def test_task_horizon_override_preserves_global_and_survives_partial_save_reload(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            store = ConfigStore(path)
            self.assertEqual(store.get()["client"].get("taskProfiles"), {})
            store.save({"client": {"profile": {"episodeHorizon": "1500", "maxEpisodeSteps": "1500"},
                                  "taskProfiles": {"T1": {"episodeHorizon": 1500, "maxEpisodeSteps": "1500"},
                                                    "T2": {"episodeHorizon": 1500, "maxEpisodeSteps": "1500"},
                                                    "T3": {"episodeHorizon": 1500, "maxEpisodeSteps": "1500"}}}})
            store.save({"client": {"profile": {"controlFrequencyHz": "10"}}})
            client = ConfigStore(path).get()["client"]
            self.assertEqual(client["profile"]["episodeHorizon"], "1500")
            self.assertEqual(client["profile"]["maxEpisodeSteps"], "1500")
            self.assertEqual(client["taskProfiles"], {
                "T1": {"episodeHorizon": "1500", "maxEpisodeSteps": "1500"},
                "T2": {"episodeHorizon": "1500", "maxEpisodeSteps": "1500"},
                "T3": {"episodeHorizon": "1500", "maxEpisodeSteps": "1500"},
            })

    def test_invalid_task_overrides_do_not_replace_valid_config(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            store = ConfigStore(path)
            store.save({"client": {"profile": {"episodeHorizon": "1500", "maxEpisodeSteps": "1500"}}})
            before = path.read_bytes()
            invalid = [None, [], {"bad/id": {}}, {"T2": []}, {"T2": {"actionInterface": "ee"}},
                       {"T2": {"maxEpisodeSteps": 1000}},
                       {"T2": {"episodeHorizon": 2000, "maxEpisodeSteps": 1500}}]
            invalid += [{"T2": {field: value}} for field in ("episodeHorizon", "maxEpisodeSteps")
                        for value in (0, -1, 1501, True, 1500.5, "", "bad", None)]
            for override in invalid:
                with self.subTest(override=override), self.assertRaises(EvalError):
                    store.save({"client": {"taskProfiles": override}})
                self.assertEqual(path.read_bytes(), before)
                self.assertEqual(store.get()["client"]["taskProfiles"], {})
            # A single-field override may inherit a sufficient global maximum.
            saved = store.save({"client": {"taskProfiles": {"T2": {"episodeHorizon": 1500}}}})
            self.assertEqual(saved["client"]["taskProfiles"]["T2"], {"episodeHorizon": "1500"})

    def test_1500_step_horizon_is_saved_and_reloaded(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            store = ConfigStore(path)
            self.assertEqual(store.get()["client"]["profile"]["episodeHorizon"], "1500")
            saved = store.save({"client": {"profile": {
                "episodeHorizon": "1500", "maxEpisodeSteps": "1500",
            }}})
            self.assertEqual(saved["client"]["profile"]["episodeHorizon"], "1500")
            reloaded = ConfigStore(path).get()["client"]["profile"]
            self.assertEqual(reloaded["episodeHorizon"], "1500")
            self.assertEqual(reloaded["maxEpisodeSteps"], "1500")

    def test_1501_step_horizon_is_rejected_without_changing_saved_config(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            store = ConfigStore(path)
            store.save({"client": {"profile": {
                "episodeHorizon": "1500", "maxEpisodeSteps": "1500",
            }}})
            before = path.read_bytes()
            for field in ("episodeHorizon", "maxEpisodeSteps"):
                with self.subTest(field=field):
                    with self.assertRaisesRegex(EvalError, field + ".*1500"):
                        store.save({"client": {"profile": {field: "1501"}}})
                    self.assertEqual(path.read_bytes(), before)
                    self.assertEqual(store.get()["client"]["profile"][field], "1500")


class A800TunnelRecoveryTest(unittest.TestCase):
    def test_reattach_match_requires_full_launch_identity(self):
        settings = {
            "modelId": "hyvla",
            "sshTarget": "root@10.40.0.235",
            "sshPort": 4070,
            "identityFile": "/home/agilex/id_rsa",
            "remoteRepo": "/mnt/world_foundational_model/weixiaobao_file/bmk/baseline_eval_runtime/hyvla",
            "checkpoint": "/mnt/gyc_ckp/benchmark2027/experiments/training/hyvla_songling3_20261113/checkpoints/best_007500/model",
            "localPort": 18853,
            "remotePort": 8853,
        }
        command = [
            "ssh", "-o", "BatchMode=yes", "-p", "4070", "-i", "/home/agilex/id_rsa",
            "-o", "ExitOnForwardFailure=yes", "-L", "18853:127.0.0.1:8853",
            "root@10.40.0.235",
            "cd /mnt/world_foundational_model/weixiaobao_file/bmk/baseline_eval_runtime/hyvla && "
            "exec bash scripts/deploy.sh --ckpt-dir "
            "/mnt/gyc_ckp/benchmark2027/experiments/training/hyvla_songling3_20261113/checkpoints/best_007500/model "
            "--device cuda:0 --port 8853",
        ]
        self.assertTrue(EvalOrchestrator._a800_tunnel_matches(command, settings))
        self.assertFalse(EvalOrchestrator._a800_tunnel_matches(
            command[:-1] + [command[-1].replace("best_007500", "latest_008000")], settings
        ))
        self.assertFalse(EvalOrchestrator._a800_tunnel_matches(
            ["ssh", "root@10.40.0.235", "-L", "18853:127.0.0.1:8853"], settings
        ))


class A800LogIsolationTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.cache_patch = patch('core.DEFAULT_CACHE_DIR', self.root)
        self.cache_patch.start()
        self.settings = {
            'modelId': 'pi05', 'sshTarget': 'root@server', 'sshPort': 4070,
            'remoteRepo': '/runtime/pi05', 'checkpoint': '/weights/pi05/2000',
            'localPort': 18849, 'remotePort': 8849,
        }
        self.command = ['ssh', '-L', '18849:127.0.0.1:8849', 'root@server',
                        'cd /runtime/pi05 && export SONGling_CHECKPOINT=/weights/pi05/2000 && exec sleep 2147483647']
        self.o = EvalOrchestrator.__new__(EvalOrchestrator)
        self.o.config_store = Mock()
        self.o.config_store.get.side_effect = lambda: {'a800': dict(self.settings)}
        self.o.a800 = ManagedProcess('test policy')
        self.o.a800.command = list(self.command)
        self.o._a800_log_view = None

    def tearDown(self):
        self.cache_patch.stop()
        self.temp.cleanup()

    def start_line(self, command=None):
        return '[2026-11-15T18:00:00+08:00] START ' + shlex.join(command or self.command) + '\n'

    def attach_log(self, contents, path=None):
        path = path or self.root / 'a800_server.log'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents)
        self.o.a800.log_path = path
        self.o._prepare_a800_log_view(self.settings, self.command, path)
        return path

    def test_paths_separate_model_checkpoint_and_every_attempt(self):
        first = self.o._new_a800_log_path(self.settings, 'tunnel')
        second = self.o._new_a800_log_path(self.settings, 'tunnel')
        other_checkpoint = self.o._new_a800_log_path({**self.settings, 'checkpoint': '/weights/pi05/3000'}, 'tunnel')
        other_model = self.o._new_a800_log_path({**self.settings, 'modelId': 'fastwam'}, 'deploy')
        self.assertNotEqual(first, second)
        self.assertEqual(first.parent, second.parent)
        self.assertNotEqual(first.parent, other_checkpoint.parent)
        self.assertNotEqual(first.parent, other_model.parent)
        self.assertIn('pi05-', first.parent.name)

    def test_process_log_reads_actual_stderr_and_falls_back_to_stdout(self):
        fd = self.root / 'proc' / '123' / 'fd'
        fd.mkdir(parents=True)
        actual = self.root / 'actual.log'
        actual.write_text('current stderr\n')
        (fd / '1').symlink_to('/dev/null')
        (fd / '2').symlink_to(actual)
        self.assertEqual(self.o._process_log_path(123, self.root / 'proc'), actual)
        (fd / '1').unlink()
        (fd / '2').unlink()
        (fd / '2').symlink_to('/dev/null')
        (fd / '1').symlink_to(actual)
        self.assertEqual(self.o._process_log_path(123, self.root / 'proc'), actual)
        actual.unlink()
        self.assertIsNone(self.o._process_log_path(123, self.root / 'proc'))

    def test_attach_without_log_does_not_keep_previous_models_log(self):
        self.o.a800.log_path = self.root / 'previous-model.log'
        with patch.object(self.o.a800, '_group_alive', return_value=True):
            self.assertTrue(self.o.a800.attach(123, 123, self.command))
        self.assertIsNone(self.o.a800.log_path)
        self.assertEqual(self.o.a800.tail(), '')

    def test_reattach_uses_real_process_log_instead_of_shared_filename(self):
        entry = self.root / '123'
        entry.mkdir()
        (entry / 'cmdline').write_bytes(b'\0'.join(s.encode() for s in self.command) + b'\0')
        actual = self.root / 'actual-ssh-stderr.log'
        actual.write_text('historical output without a START marker\n')
        with patch('core.Path.iterdir', return_value=[entry]), \
                patch('core.os.getpgid', return_value=123), \
                patch.object(self.o, '_process_log_path', return_value=actual) as lookup, \
                patch.object(self.o.a800, '_group_alive', return_value=True):
            self.assertTrue(self.o._reattach_a800_tunnel({'a800': self.settings}))
        lookup.assert_called_once_with(123)
        self.assertEqual(self.o.a800.log_path, actual)
        self.assertTrue(self.o._a800_tunnel_only)
        self.assertNotIn('historical output', self.o.a800_log())
        with actual.open('a') as handle:
            handle.write('new stderr error\n')
        self.assertIn('new stderr error', self.o.a800_log())

    def test_current_legacy_start_preserves_real_errors_and_excludes_old_models(self):
        old = ['ssh', 'old XVLA model']
        self.attach_log(self.start_line(old) + 'OLD XVLA ERROR\n' + self.start_line() + 'CURRENT ERROR: connection refused\n')
        text = self.o.a800_log()
        self.assertNotIn('OLD XVLA ERROR', text)
        self.assertIn('CURRENT ERROR: connection refused', text)
        self.assertIn('仅 SSH 隧道日志', text)
        self.assertIn('/weights/pi05/2000', text)

    def test_unmatched_legacy_history_starts_at_eof_and_retains_new_errors(self):
        path = self.attach_log(self.start_line(['ssh', 'XVLA']) + 'OLD BIND ERROR\n')
        first = self.o.a800_log()
        self.assertNotIn('OLD BIND ERROR', first)
        self.assertIn('仅显示本次重附着后新增输出', first)
        with path.open('a') as handle:
            handle.write('CURRENT SSH ERROR: lost connection\n')
        self.assertIn('CURRENT SSH ERROR: lost connection', self.o.a800_log())

    def test_same_checkpoint_different_launch_does_not_authorize_old_log(self):
        wrong = list(self.command)
        wrong[-1] += ' DIFFERENT_LAUNCH=1'
        self.attach_log(self.start_line(wrong) + 'WRONG ATTEMPT ERROR\n')
        self.assertNotIn('WRONG ATTEMPT ERROR', self.o.a800_log())

    def test_later_foreign_start_is_excluded_even_when_header_is_split(self):
        path = self.attach_log(self.start_line() + 'current message\n')
        other_header = self.start_line(['ssh', 'HyVLA']).encode()
        with path.open('ab') as handle:
            handle.write(other_header[:18])
        self.o.a800_log()
        with path.open('ab') as handle:
            handle.write(other_header[18:] + b'FOREIGN ERROR\n')
        self.assertNotIn('FOREIGN ERROR', self.o.a800_log())
        with path.open('a') as handle:
            handle.write(self.start_line() + 'new current attempt error\n')
        text = self.o.a800_log()
        self.assertIn('new current attempt error', text)
        self.assertNotIn('current message', text)

    def test_unique_current_log_is_tailed_without_filtering_real_tracebacks(self):
        path = self.o._new_a800_log_path(self.settings, 'deploy')
        self.attach_log('x' * 50000 + '\nTraceback: current HyVLA dependency error\n', path)
        text = self.o.a800_log()
        self.assertIn('Traceback: current HyVLA dependency error', text)
        self.assertLess(len(text), 25000)

    def test_shared_reads_are_bounded_but_can_continue_on_next_poll(self):
        path = self.attach_log('unrelated old log\n')
        with path.open('a') as handle:
            handle.write('a' * 200 + '\n')
            handle.write(('line\n' * 220000) + 'last current error\n')
        first = self.o.a800_log()
        self.assertLess(len(first), 25000)
        self.assertIn('后续刷新将继续读取', first)
        self.assertIn('last current error', self.o.a800_log())

    def test_changed_selection_never_shows_previous_model_log(self):
        self.attach_log(self.start_line() + 'previous model error\n')
        self.settings['checkpoint'] = '/weights/pi05/3000'
        text = self.o.a800_log()
        self.assertNotIn('previous model error', text)
        self.assertIn('当前连接无专属启动日志', text)


class FakeCollectionServer:
    def __init__(self):
        self.collecting = False
        self.current_path = None
        self.bag_path = None
        self.start_count = 0
        self.stop_count = 0

    def set_url(self, _url):
        pass

    def status(self):
        return {
            "is_collecting": self.collecting,
            "current_task": (
                {"full_path": str(self.current_path)}
                if self.current_path is not None
                else None
            ),
            "is_converting": False,
            "mcap_queue": {
                "queue_size": 0,
                "current_task": None,
                "completed_count": 1,
                "failed_count": 0,
            },
        }

    def start_recording(self, output_path, _config):
        if self.collecting:
            raise RuntimeError("already collecting")
        self.start_count += 1
        self.collecting = True
        episode = Path(output_path) / "raw" / "episode_000"
        episode.mkdir(parents=True)
        self.current_path = Path(output_path) / "raw"
        bag_path = episode / "episode.bag"
        self.bag_path = bag_path
        Path(str(bag_path) + ".active").write_bytes(b"recording")
        (episode / "episode.mcap").write_bytes(b"test-recording")
        return {"success": True, "bag_path": str(bag_path)}

    def stop_recording(self):
        if not self.collecting:
            raise RuntimeError("not collecting")
        self.stop_count += 1
        self.collecting = False
        self.current_path = None
        active = Path(str(self.bag_path) + ".active")
        if active.exists():
            active.replace(self.bag_path)
        return {
            "success": True,
            "validation_passed": True,
            "mcap_queued": False,
        }


class FakeArms:
    def __init__(self, recorder, timeline):
        self.recorder, self.timeline = recorder, timeline
        self.home_calls = 0
        self.home_settings = []
        self.block_home_call = None
        self.home_entered = threading.Event()
        self.home_failure = False
        self.home_last_command = {"left": [0.01] * 6 + [0.001], "right": [-0.01] * 6 + [0.002]}
        self.hold_targets = []

    def status(self):
        return {"available": True, "holding": False, "homing": False}

    def capture_home(self):
        return {"success": True, "homePose": {"left": [0.0] * 7, "right": [0.0] * 7}}

    def home(self, _settings, cancel):
        self.home_calls += 1
        self.home_settings.append(copy.deepcopy(_settings))
        self.timeline.append(("home", self.recorder.collecting))
        if self.home_calls == self.block_home_call:
            self.home_entered.set()
            if not cancel.wait(3):
                raise AssertionError("software stop did not cancel home")
            return {"success": False, "error": "cancelled"}
        return {"success": not self.home_failure, "arrived": not self.home_failure,
                "error": "timeout" if self.home_failure else None,
                "lastCommand": self.home_last_command}

    def hold(self, target=None):
        self.timeline.append(("hold", self.recorder.collecting))
        self.hold_targets.append(target)
        return {"success": True, "stoppedConfirmed": True}


class OrchestratorLifecycleTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.layout_root = self.root / "layouts"
        layout = self.layout_root / "layout_test"
        layout.mkdir(parents=True)
        for name in ("live.png", "reference.png", "overlay.png"):
            (layout / name).write_bytes(b"png")
        (layout / "layout.json").write_text(
            json.dumps(
                {
                    "id": "layout_test",
                    "evaluationSet": "eval_test",
                    "rollout": 1,
                    "taskId": "T1",
                    "robot": "songling",
                    "category": "evaluation_id",
                    "createdAt": "2026-10-14T00:00:00+08:00",
                    "revision": 1,
                }
            ),
            encoding="utf-8",
        )
        client_script = self.root / "fake_client.py"
        client_script.write_text(
            "import os\n"
            "import time\n"
            "from pathlib import Path\n"
            'package = Path(os.environ["ROBOT_EVAL_PACKAGE"])\n'
            'with (package / "client_invocations.txt").open("a") as handle:\n'
            '    handle.write("started\\n")\n'
            'print("fake client started", flush=True)\n'
            "time.sleep(0.1)\n",
            encoding="utf-8",
        )
        self.client_script = client_script
        self.store = ConfigStore(self.root / "config.json")
        config = self.store.save(
            {
                "paths": {
                    "recordings": str(self.root / "recordings"),
                    "layouts": str(self.layout_root),
                },
                "client": {
                    "python": sys.executable,
                    "script": str(client_script),
                    "workdir": str(self.root),
                    "arguments": [],
                    "profile": {
                        "observationModality": "3 RGB + proprioception",
                        "cameraHistory": "2 frames",
                        "controlFrequencyHz": "20",
                        "actionChunkRule": "execute 8 then replan",
                        "episodeHorizon": "1200",
                        "maxEpisodeSteps": "1200",
                        "safetyThreshold": "profile-v1",
                        "actionInterface": "14-D joint",
                    },
                },
                "a800": {"allowExternalServer": True, "checkpoint": "/checkpoints/openwam-towel/step30000"},
                "rgbController": {"enabled": False},
            }
        )
        ros = RosBridge(config)
        received = time.monotonic()
        for camera in ("front", "left", "right", "reset"):
            ros.frames[camera]["received"] = received
        ros.joints = {"left": received, "right": received}
        self.tasks = TaskCatalog()
        self.orchestrator = EvalOrchestrator(
            self.store,
            self.tasks,
            LayoutCatalog(self.layout_root),
            ros,
        )
        self.orchestrator.dcs = FakeCollectionServer()
        self.orchestrator.policy_health = lambda reset=False: {
            "active": True,
            "url": "ws://fake",
            "response": {"type": "reset_ack" if reset else "pong"},
        }

    def tearDown(self):
        self.temp.cleanup()

    def start_payload(self):
        common = {
            item["id"]: True for item in self.tasks.data["commonResetChecklist"]
        }
        task_checks = {
            f"task_{index + 1}": True
            for index, _ in enumerate(self.tasks.task("T1")["taskResetChecklist"])
        }
        return {
            "taskId": "T1",
            "rollout": 1,
            "layoutId": "layout_test",
            "evaluationSet": "eval_test",
            "modelId": "Model C",
            "operator": "tester",
            "attempt": 1,
            "settingNotes": "unit test",
            "rgbSequence": "RGBR",
            "legacyLayoutTaskConfirmed": False,
            "checklist": {"common": common, "task": task_checks},
        }

    def wait_for_stop(self):
        deadline = time.time() + 5
        while time.time() < deadline:
            status = self.orchestrator.current_status()["current"]["status"]
            if status not in {"running", "stopping"}:
                return status
            time.sleep(0.02)
        self.fail("fake client did not stop")

    def enable_arm_motion(self):
        self.timeline = []
        arms = FakeArms(self.orchestrator.dcs, self.timeline)
        self.orchestrator.arm_controller = arms
        self.store.save({"client": {"arguments": ["--execute-actions"]}, "armMotion": {
            "enabled": True, "homePose": {"left": [0.0] * 7, "right": [0.0] * 7},
        }})
        start_recording, stop_recording = self.orchestrator.dcs.start_recording, self.orchestrator.dcs.stop_recording
        def record_start(*args):
            self.timeline.append(("record_start", self.orchestrator.dcs.collecting))
            return start_recording(*args)
        def record_stop():
            self.timeline.append(("record_stop", self.orchestrator.dcs.collecting))
            return stop_recording()
        self.orchestrator.dcs.start_recording = record_start
        self.orchestrator.dcs.stop_recording = record_stop
        return arms

    def test_home_is_excluded_from_both_recording_boundaries(self):
        self.enable_arm_motion()
        self.orchestrator.start_rollout(self.start_payload())
        self.assertEqual(self.wait_for_stop(), "stopped")
        self.assertEqual(self.timeline[:2], [("home", False), ("record_start", False)])
        self.assertCountEqual([item[0] for item in self.timeline[2:-1]], ["hold", "record_stop"])
        self.assertEqual(self.timeline[-1], ("home", False))
        manifest = self.orchestrator.current["manifest"]
        self.assertLessEqual(manifest["armMotion"]["preHomeCompletedAt"], manifest["recording"]["startedAt"])
        self.assertLessEqual(manifest["recording"]["cutoffAt"], manifest["armMotion"]["postHomeStartedAt"])
        self.assertTrue(self.orchestrator.current_status()["current"]["recordingCutoffAt"])

    def task_home_poses(self):
        return {task: {"left": [index * .01] * 6 + [.001],
                       "right": [-index * .01] * 6 + [.002],
                       "taskId": task, "source": "training_episode_initial_mean",
                       "episodeCount": 500}
                for index, task in enumerate(("T1", "T2", "T3"), 1)}

    def test_task_home_selected_before_start_and_frozen_for_natural_return(self):
        arms = self.enable_arm_motion()
        poses = self.task_home_poses()
        self.store.save({"armMotion": {"homePoseByTask": poses}})
        original_home = arms.home
        def home(settings, cancel):
            result = original_home(settings, cancel)
            if arms.home_calls == 1:
                self.store.save({"armMotion": {"homePoseByTask": {"T1": {
                    **poses["T1"], "left": [.25] * 6 + [.003]}}}})
            return result
        arms.home = home
        result = self.orchestrator.start_rollout(self.start_payload())
        self.assertEqual(self.wait_for_stop(), "stopped")
        self.assertEqual([x["homePose"] for x in arms.home_settings], [poses["T1"], poses["T1"]])
        self.assertNotIn("homePoseByTask", arms.home_settings[0])
        self.assertEqual(result["current"]["homePose"], poses["T1"])
        self.assertEqual(self.orchestrator.current["manifest"]["armMotion"]["settings"]["homeTaskId"], "T1")

    def test_task_home_missing_rejects_before_any_motion_or_recording(self):
        arms = self.enable_arm_motion()
        self.store.save({"armMotion": {"homePoseByTask": {"T2": self.task_home_poses()["T2"]}}})
        with self.assertRaises(EvalError) as caught:
            self.orchestrator.start_rollout(self.start_payload())
        self.assertEqual(caught.exception.code, "home_pose_required")
        self.assertEqual(arms.home_calls, 0)
        self.assertEqual(self.orchestrator.dcs.start_count, 0)

    def test_stopped_session_return_uses_frozen_pose_not_requested_task_or_new_config(self):
        arms = self.enable_arm_motion()
        poses = self.task_home_poses()
        self.store.save({"armMotion": {"homePoseByTask": poses}})
        self.client_script.write_text("import time\ntime.sleep(60)\n")
        self.orchestrator.start_rollout(self.start_payload())
        self.orchestrator.stop_rollout(mode="direct")
        self.store.save({"armMotion": {"homePoseByTask": {"T1": {
            **poses["T1"], "left": [.25] * 6 + [.003]}}}})
        self.orchestrator.stop_rollout(mode="return_home", task_id="T3")
        self.assertEqual([x["homePose"] for x in arms.home_settings], [poses["T1"], poses["T1"]])

    def test_idle_return_requires_task_with_map_then_selects_requested_home(self):
        arms = self.enable_arm_motion()
        poses = self.task_home_poses()
        self.store.save({"armMotion": {"homePoseByTask": poses}})
        with self.assertRaises(EvalError):
            self.orchestrator.stop_rollout(mode="return_home")
        self.assertEqual(arms.home_calls, 0)
        self.orchestrator.stop_rollout(mode="return_home", task_id="T3")
        self.assertEqual(arms.home_settings[0]["homePose"], poses["T3"])

    def test_incident_marker_blocks_every_motion_entry_without_clearing_latches(self):
        arms = self.enable_arm_motion()
        marker = self.orchestrator.motion_inhibit_path
        marker.write_text(json.dumps({"reason": "incident: preserve robot state", "inhibited": False}))
        marker_bytes = marker.read_bytes()
        self.orchestrator.motion["emergencyStopLatched"] = True
        self.orchestrator.motion_cancel.set()
        self.orchestrator._persist_motion_latch()
        latch_bytes = self.orchestrator.motion_latch_path.read_bytes()
        config_bytes = self.store.path.read_bytes()
        settings = self.store.get()["armMotion"]
        operations = [
            lambda: self.orchestrator.start_rollout(self.start_payload()),
            lambda: self.orchestrator.home_robot({"confirm": True, "resetEmergency": True}),
            lambda: self.orchestrator.capture_home({"confirm": True}),
            lambda: self.orchestrator._run_home(settings, "returning_home"),
            lambda: self.orchestrator.stop_rollout(mode="return_home"),
        ] + [lambda service=service: self.orchestrator.start_prerequisite(service)
             for service in (None, "all", "robot_arm", "odom")]
        with patch.object(arms, "home") as home, patch.object(arms, "hold") as hold, \
                patch.object(arms, "capture_home") as capture, \
                patch.object(self.orchestrator.dcs, "start_prerequisite", create=True) as prerequisite:
            for operation in operations:
                with self.assertRaises(EvalError) as caught:
                    operation()
                self.assertEqual(caught.exception.code, "motion_inhibited")
                self.assertIn("preserve robot state", str(caught.exception))
            home.assert_not_called()
            hold.assert_not_called()
            capture.assert_not_called()
            prerequisite.assert_not_called()
        self.assertEqual(marker.read_bytes(), marker_bytes)
        self.assertEqual(self.orchestrator.motion_latch_path.read_bytes(), latch_bytes)
        self.assertEqual(self.store.path.read_bytes(), config_bytes)
        self.assertTrue(self.orchestrator.motion["emergencyStopLatched"])
        self.assertTrue(self.orchestrator.motion_cancel.is_set())
        self.assertEqual(self.orchestrator.dcs.start_count, 0)
        motion = self.orchestrator.current_status()["motion"]
        self.assertTrue(motion["inhibited"])
        self.assertEqual(motion["inhibitReason"], "incident: preserve robot state")
        restored = EvalOrchestrator(self.store, self.tasks, self.orchestrator.layouts, self.orchestrator.ros, arm_controller=arms)
        with self.assertRaises(EvalError) as caught:
            restored.start_rollout(self.start_payload())
        self.assertEqual(caught.exception.code, "motion_inhibited")

    def test_incident_marker_fails_closed_for_invalid_json_and_dangling_symlink(self):
        self.enable_arm_motion()
        marker = self.orchestrator.motion_inhibit_path
        for contents in ("", "not json", "null", "[]", '{"inhibited":false}'):
            marker.write_text(contents)
            self.assertTrue(self.orchestrator.current_status()["motion"]["inhibited"])
            with self.assertRaises(EvalError) as caught:
                self.orchestrator.home_robot({"confirm": True, "resetEmergency": True})
            self.assertEqual(caught.exception.code, "motion_inhibited")
        marker.unlink()
        marker.symlink_to(self.root / "missing-incident.json")
        self.assertTrue(self.orchestrator.current_status()["motion"]["inhibited"])
        with self.assertRaises(EvalError) as caught:
            self.orchestrator.start_rollout(self.start_payload())
        self.assertEqual(caught.exception.code, "motion_inhibited")

    def test_incident_emergency_stops_client_and_recorder_without_any_arm_publication(self):
        arms = self.enable_arm_motion()
        self.client_script.write_text("import time\ntime.sleep(60)\n")
        self.orchestrator.start_rollout(self.start_payload())
        self.orchestrator.motion_inhibit_path.write_text('{"reason":"incident"}')
        with patch.object(arms, "hold") as hold, patch.object(arms, "home") as home:
            result = self.orchestrator.emergency_stop({})
            self.assertFalse(self.orchestrator.client.status()["running"])
            self.assertEqual(self.wait_for_stop(), "stopped")
            hold.assert_not_called()
            home.assert_not_called()
        self.assertEqual(self.orchestrator.dcs.stop_count, 1)
        self.assertTrue(result["hold"]["skipped"])
        self.assertFalse(result["hold"]["success"])
        self.assertFalse(result["hold"]["stoppedConfirmed"])
        self.assertTrue(result["motion"]["inhibited"])
        self.assertTrue(self.orchestrator.motion_inhibit_path.exists())

    def test_incident_direct_stop_closes_recording_without_hold_or_home(self):
        arms = self.enable_arm_motion()
        self.client_script.write_text("import time\ntime.sleep(60)\n")
        self.orchestrator.start_rollout(self.start_payload())
        self.orchestrator.motion_inhibit_path.write_text('{"reason":"incident"}')
        with patch.object(arms, "hold") as hold, patch.object(arms, "home") as home:
            result = self.orchestrator.stop_rollout(mode="direct")
            hold.assert_not_called()
            home.assert_not_called()
        self.assertFalse(self.orchestrator.client.status()["running"])
        self.assertEqual(result["current"]["status"], "stopped")
        self.assertEqual(self.orchestrator.dcs.stop_count, 1)
        self.assertTrue(result["motion"]["inhibited"])

    def test_incident_during_failed_home_suppresses_fallback_hold(self):
        arms = self.enable_arm_motion()
        def incident_home(_settings, _cancel):
            self.orchestrator.motion_inhibit_path.write_text('{"reason":"incident during home"}')
            return {"success": False, "error": "home interrupted"}
        with patch.object(arms, "home", side_effect=incident_home), patch.object(arms, "hold") as hold:
            with self.assertRaises(EvalError):
                self.orchestrator.home_robot({"confirm": True, "resetEmergency": True})
            hold.assert_not_called()
        self.assertTrue(self.orchestrator.motion["emergencyStopLatched"])
        self.assertTrue(self.orchestrator.motion_inhibit_path.exists())

    def test_normal_stop_kills_client_promptly_then_stops_recording_before_home(self):
        arms = self.enable_arm_motion()
        self.client_script.write_text("import time\ntime.sleep(60)\n")
        self.orchestrator.start_rollout(self.start_payload())
        before = time.monotonic()
        self.orchestrator.stop_rollout(session_id=self.orchestrator.current["id"], mode="return_home")
        self.assertLess(time.monotonic() - before, 1.0)
        self.assertEqual(arms.home_calls, 2)
        self.assertFalse(self.orchestrator.client.status()["running"])
        self.assertCountEqual([item[0] for item in self.timeline[-3:-1]], ["hold", "record_stop"])
        self.assertEqual(self.timeline[-1], ("home", False))

    def test_direct_stop_is_global_without_latch_or_automatic_home_and_idle_return_keeps_recording(self):
        arms = self.enable_arm_motion()
        self.client_script.write_text("import time\ntime.sleep(60)\n")
        self.orchestrator.start_rollout(self.start_payload())
        result = self.orchestrator.stop_rollout(session_id="stale-browser-tab", mode="direct")
        self.assertEqual(result["current"]["status"], "stopped")
        self.assertEqual(result["current"]["stopMode"], "direct")
        self.assertFalse(result["motion"]["emergencyStopLatched"])
        self.assertEqual(arms.home_calls, 1)
        self.assertFalse(self.orchestrator.client.status()["running"])
        recording = dict(self.orchestrator.current["manifest"]["recording"])
        requested = self.orchestrator.current["manifest"]["stopRequest"]["requestedAt"]
        self.assertEqual(recording["stopRequestedAt"], requested)
        self.assertEqual(recording["evaluationEndAt"], requested)
        self.assertLessEqual(requested, recording["closedConfirmedAt"])
        self.assertTrue(recording["rawTailMayExtendPastRequestedStop"])
        self.orchestrator.stop_rollout(mode="return_home")
        self.assertEqual(arms.home_calls, 2)
        self.assertEqual(self.orchestrator.dcs.start_count, 1)
        self.assertEqual(self.orchestrator.dcs.stop_count, 1)
        self.assertEqual(self.orchestrator.current["manifest"]["recording"], recording)
        self.assertEqual(self.timeline[-1], ("home", False))
        # Normal stop needs no emergency reset; the next evaluated episode
        # still performs its pre-home after the existing score/archive workflow.
        self.orchestrator.save_score(self.score_payload())
        self.orchestrator.finalize()
        self.orchestrator.start_rollout(self.start_payload())
        self.assertEqual(arms.home_calls, 3)
        self.orchestrator.stop_rollout(mode="direct")

    def test_background_stop_returns_before_recorder_closes_and_metrics_follow_home(self):
        arms = self.enable_arm_motion()
        self.client_script.write_text("import time\ntime.sleep(60)\n")
        self.orchestrator.start_rollout(self.start_payload())
        entered, release, metrics_entered, metrics_release = (threading.Event() for _ in range(4))
        real_stop = self.orchestrator.dcs.stop_recording
        real_metrics = self.orchestrator._write_real_metrics
        def blocked_stop():
            entered.set()
            release.wait(3)
            return real_stop()
        def blocked_metrics(package_dir, manifest):
            metrics_entered.set()
            metrics_release.wait(3)
            return real_metrics(package_dir, manifest)
        self.orchestrator.dcs.stop_recording = blocked_stop
        with patch.object(self.orchestrator, "_write_real_metrics", side_effect=blocked_metrics):
            try:
                before = time.monotonic()
                result = self.orchestrator.stop_rollout(mode="return_home", background=True)
                self.assertLess(time.monotonic() - before, 1)
                self.assertTrue(entered.wait(1))
                self.assertTrue(result["accepted"])
                self.assertEqual(result["current"]["status"], "stopping")
                self.assertEqual(result["current"]["stopPhase"], "closing_recording")
                self.assertTrue(result["motion"]["stopInProgress"])
                self.assertFalse(self.orchestrator.client.status()["running"])
                self.assertEqual(arms.home_calls, 1)
                repeated = self.orchestrator.stop_rollout(mode="return_home", background=True)
                self.assertTrue(repeated["alreadyStopping"])
                self.assertEqual(arms.home_calls, 1)
                with self.assertRaises(EvalError):
                    self.orchestrator.start_rollout(self.start_payload())
                release.set()
                self.assertTrue(metrics_entered.wait(2))
                self.assertEqual(arms.home_calls, 2)
                self.assertEqual(self.timeline[-1], ("home", False))
                pending = self.orchestrator.current_status()
                self.assertEqual(pending["current"]["stopPhase"], "computing_metrics")
                self.assertTrue(pending["current"]["recordingClosedConfirmedAt"])
                self.assertTrue(pending["motion"]["stopInProgress"])
            finally:
                release.set()
                metrics_release.set()
                self.assertEqual(self.wait_for_stop(), "stopped")
        self.assertFalse(self.orchestrator.current_status()["motion"]["stopInProgress"])
        self.assertEqual(self.orchestrator.dcs.stop_count, 1)

    def test_direct_stop_cancels_background_return_while_recorder_is_closing(self):
        arms = self.enable_arm_motion()
        self.client_script.write_text("import time\ntime.sleep(60)\n")
        self.orchestrator.start_rollout(self.start_payload())
        entered, release = threading.Event(), threading.Event()
        real_stop = self.orchestrator.dcs.stop_recording
        def blocked_stop():
            entered.set()
            release.wait(3)
            return real_stop()
        self.orchestrator.dcs.stop_recording = blocked_stop
        try:
            self.orchestrator.stop_rollout(mode="return_home", background=True)
            self.assertTrue(entered.wait(1))
            result = self.orchestrator.stop_rollout(mode="direct", background=True)
            self.assertTrue(result["motion"]["emergencyStopLatched"])
        finally:
            release.set()
            self.assertEqual(self.wait_for_stop(), "stopped")
        self.assertEqual(arms.home_calls, 1)
        self.assertEqual(self.orchestrator.dcs.stop_count, 1)

    def test_background_recording_failure_blocks_home_and_can_retry(self):
        arms = self.enable_arm_motion()
        self.client_script.write_text("import time\ntime.sleep(60)\n")
        self.orchestrator.start_rollout(self.start_payload())
        real_stop = self.orchestrator.dcs.stop_recording
        with patch.object(self.orchestrator.dcs, "stop_recording", return_value={
            "success": False, "owned": True, "error": "recorder busy",
        }):
            self.orchestrator.stop_rollout(mode="return_home", background=True)
            self.assertEqual(self.wait_for_stop(), "stop_failed")
        self.assertEqual(arms.home_calls, 1)
        self.orchestrator.dcs.stop_recording = real_stop
        self.orchestrator.stop_rollout(mode="return_home", background=True)
        self.assertEqual(self.wait_for_stop(), "stopped")
        self.assertEqual(arms.home_calls, 2)

    def test_explicit_return_overrides_after_rollout_setting(self):
        arms = self.enable_arm_motion()
        self.store.save({"armMotion": {"afterRollout": False}})
        self.client_script.write_text("import time\ntime.sleep(60)\n")
        self.orchestrator.start_rollout(self.start_payload())
        self.orchestrator.stop_rollout(mode="return_home")
        self.assertEqual(arms.home_calls, 2)
        self.assertEqual(self.timeline[-1], ("home", False))

    def test_recording_stop_is_requested_while_hold_is_still_waiting(self):
        arms = self.enable_arm_motion()
        self.client_script.write_text("import time\ntime.sleep(60)\n")
        self.orchestrator.start_rollout(self.start_payload())
        entered, release, recorder_entered = threading.Event(), threading.Event(), threading.Event()
        real_hold, real_stop = arms.hold, self.orchestrator.dcs.stop_recording
        def blocking_hold():
            entered.set()
            release.wait(3)
            return real_hold()
        def stop_recording():
            recorder_entered.set()
            return real_stop()
        arms.hold = blocking_hold
        self.orchestrator.dcs.stop_recording = stop_recording
        worker = threading.Thread(target=lambda: self.orchestrator.stop_rollout(mode="return_home"))
        worker.start()
        try:
            self.assertTrue(entered.wait(1))
            self.assertTrue(recorder_entered.wait(1))
            self.assertFalse(self.orchestrator.client.status()["running"])
            self.assertEqual(arms.home_calls, 1)
            self.assertTrue(worker.is_alive())
        finally:
            release.set()
            worker.join(3)
        self.assertFalse(worker.is_alive())
        self.assertEqual(arms.home_calls, 2)
        self.assertEqual(self.timeline[-1], ("home", False))

    def test_invalid_stop_mode_and_stale_return_do_not_interrupt_client(self):
        self.enable_arm_motion()
        self.client_script.write_text("import time\ntime.sleep(60)\n")
        self.orchestrator.start_rollout(self.start_payload())
        for mode, session_id, code in (("typo", None, "stop_mode_invalid"),
                                       ("return_home", "stale", "session_changed")):
            with self.assertRaises(EvalError) as caught:
                self.orchestrator.stop_rollout(mode=mode, session_id=session_id)
            self.assertEqual(caught.exception.code, code)
            self.assertTrue(self.orchestrator.client.status()["running"])
        self.orchestrator.stop_rollout(mode="direct")

    def test_stop_retry_preserves_original_boundary_and_calls_recorder_again(self):
        arms = self.enable_arm_motion()
        self.client_script.write_text("import time\ntime.sleep(60)\n")
        self.orchestrator.start_rollout(self.start_payload())
        calls, real_stop = [], self.orchestrator.dcs.stop_recording
        def fail_once():
            calls.append("stop")
            return {"success": False, "owned": True, "error": "timeout"} if len(calls) == 1 else real_stop()
        self.orchestrator.dcs.stop_recording = fail_once
        self.assertEqual(self.orchestrator.stop_rollout(mode="direct")["current"]["status"], "stop_failed")
        boundary = self.orchestrator.current["manifest"]["recording"]["evaluationEndAt"]
        result = self.orchestrator.stop_rollout(mode="return_home")
        self.assertEqual(result["current"]["status"], "stopped")
        self.assertEqual(calls, ["stop", "stop"])
        self.assertEqual(self.orchestrator.current["manifest"]["recording"]["evaluationEndAt"], boundary)
        self.assertEqual(self.orchestrator.current["manifest"]["recording"]["stopRequestedAt"], boundary)
        self.assertEqual(arms.home_calls, 2)
        self.assertEqual(self.orchestrator._recording_stop_jobs, {})

    def test_idle_return_refuses_unclosed_recording_files(self):
        arms = self.enable_arm_motion()
        self.orchestrator.start_rollout(self.start_payload())
        self.assertEqual(self.wait_for_stop(), "stopped")
        active = Path(self.orchestrator.current["packagePath"]) / "raw" / "still-closing.bag.active"
        active.write_bytes(b"recording")
        with self.assertRaises(EvalError) as caught:
            self.orchestrator.stop_rollout(mode="return_home")
        self.assertEqual(caught.exception.code, "recording_not_closed")
        self.assertEqual(arms.home_calls, 2)

    def test_recorder_success_without_closed_files_blocks_return_and_can_retry(self):
        arms = self.enable_arm_motion()
        self.client_script.write_text("import time\ntime.sleep(60)\n")
        self.orchestrator.start_rollout(self.start_payload())
        def not_closed_yet():
            self.orchestrator.dcs.collecting = False
            return {"success": True, "validation_passed": True}
        self.orchestrator.dcs.stop_recording = not_closed_yet
        result = self.orchestrator.stop_rollout(mode="return_home")
        self.assertEqual(result["current"]["status"], "stop_failed")
        self.assertIsNone(result["current"]["recordingClosedConfirmedAt"])
        self.assertEqual(arms.home_calls, 1)
        Path(str(self.orchestrator.dcs.bag_path) + ".active").replace(self.orchestrator.dcs.bag_path)
        result = self.orchestrator.stop_rollout(mode="return_home")
        self.assertEqual(result["current"]["status"], "stopped")
        self.assertTrue(result["current"]["recordingClosedConfirmedAt"])
        self.assertTrue(result["current"]["recordingSaved"])
        self.assertEqual(arms.home_calls, 2)

    def test_emergency_during_pre_home_cancels_without_starting_recording(self):
        arms = self.enable_arm_motion()
        arms.block_home_call = 1
        errors = []
        def start():
            try:
                self.orchestrator.start_rollout(self.start_payload())
            except EvalError as exc:
                errors.append(exc)
        worker = threading.Thread(target=start)
        worker.start()
        self.assertTrue(arms.home_entered.wait(2))
        result = self.orchestrator.stop_rollout(session_id="stale-browser-tab", mode="direct")
        worker.join(2)
        self.assertFalse(worker.is_alive())
        self.assertTrue(errors)
        self.assertTrue(result["motion"]["emergencyStopLatched"])
        self.assertEqual(self.orchestrator.dcs.start_count, 0)
        self.assertEqual(arms.home_calls, 1)
        self.assertFalse(self.orchestrator.client.status()["owned"])
        self.wait_for_stop()

    def test_emergency_does_not_wait_for_recorder_and_latch_survives_restart(self):
        arms = self.enable_arm_motion()
        self.client_script.write_text("import time\ntime.sleep(60)\n")
        self.orchestrator.start_rollout(self.start_payload())
        release, entered = threading.Event(), threading.Event()
        real_stop = self.orchestrator.dcs.stop_recording
        def slow_stop():
            entered.set()
            release.wait(3)
            return real_stop()
        self.orchestrator.dcs.stop_recording = slow_stop
        before = time.monotonic()
        result = self.orchestrator.emergency_stop({})
        self.assertLess(time.monotonic() - before, 1.0)
        self.assertTrue(entered.wait(1))
        self.assertTrue(result["motion"]["emergencyStopLatched"])
        self.assertFalse(self.orchestrator.client.status()["running"])
        restored = EvalOrchestrator(self.store, self.tasks, self.orchestrator.layouts, self.orchestrator.ros, arm_controller=arms)
        self.assertTrue(restored.current_status()["motion"]["emergencyStopLatched"])
        with self.assertRaises(EvalError) as caught:
            self.orchestrator.start_rollout(self.start_payload())
        self.assertEqual(caught.exception.code, "software_stop_latched")
        release.set()
        self.assertEqual(self.wait_for_stop(), "stopped")
        self.assertEqual(arms.home_calls, 1)
        self.orchestrator.stop_rollout(mode="return_home")
        self.assertFalse(self.orchestrator.current_status()["motion"]["emergencyStopLatched"])

    def test_emergency_cancels_post_home_and_failed_client_never_auto_homes(self):
        arms = self.enable_arm_motion()
        arms.block_home_call = 2
        self.orchestrator.start_rollout(self.start_payload())
        self.assertTrue(arms.home_entered.wait(2))
        self.orchestrator.emergency_stop({})
        self.assertEqual(self.wait_for_stop(), "stopped")
        self.assertEqual(arms.home_calls, 2)
        self.assertEqual(self.orchestrator.current["manifest"]["stop"]["reason"], "software_stop")
        self.assertTrue(self.orchestrator.current_status()["motion"]["emergencyStopLatched"])

    def test_home_failure_holds_and_latches_without_recording(self):
        arms = self.enable_arm_motion()
        arms.home_failure = True
        with self.assertRaises(EvalError):
            self.orchestrator.start_rollout(self.start_payload())
        self.assertEqual(self.timeline, [("home", False), ("hold", False)])
        self.assertEqual(arms.hold_targets, [arms.home_last_command])
        self.assertFalse(self.orchestrator.motion["lastHomeResult"]["success"])
        self.assertEqual(self.orchestrator.motion["lastHomeResult"]["lastCommand"], arms.home_last_command)
        latch = json.loads(self.orchestrator.motion_latch_path.read_text())
        self.assertEqual(latch['lastHomeResult']['lastCommand'], arms.home_last_command)
        restored = EvalOrchestrator(self.store, self.orchestrator.tasks,
                                    self.orchestrator.layouts, self.orchestrator.ros)
        self.assertEqual(restored.motion['lastHomeResult'], self.orchestrator.motion['lastHomeResult'])
        self.assertEqual(self.orchestrator.dcs.start_count, 0)
        self.assertTrue(self.orchestrator.current_status()["motion"]["emergencyStopLatched"])

    def test_home_failure_before_any_command_never_constructs_hold_from_feedback(self):
        arms = self.enable_arm_motion()
        arms.home_failure = True
        arms.home_last_command = None
        with self.assertRaises(EvalError):
            self.orchestrator.start_rollout(self.start_payload())
        self.assertEqual(self.timeline, [("home", False)])
        self.assertEqual(arms.hold_targets, [])
        self.assertFalse(self.orchestrator.motion["lastHomeResult"]["success"])
        self.assertTrue(self.orchestrator.motion["lastHoldResult"]["skipped"])
        self.assertFalse(self.orchestrator.motion["lastHoldResult"]["stoppedConfirmed"])
        self.assertEqual(self.orchestrator.dcs.start_count, 0)
        self.assertTrue(self.orchestrator.motion["emergencyStopLatched"])

    def test_home_exception_without_command_result_does_not_guess_hold_target(self):
        arms = self.enable_arm_motion()
        with patch.object(arms, "home", side_effect=RuntimeError("invalid initial feedback")):
            with self.assertRaises(RuntimeError):
                self.orchestrator.home_robot({"confirm": True})
        self.assertEqual(arms.hold_targets, [])
        self.assertEqual(self.orchestrator.motion["lastHomeResult"],
                         {"success": False, "error": "invalid initial feedback"})
        self.assertTrue(self.orchestrator.motion["emergencyStopLatched"])

    def test_home_fallback_never_supersedes_a_newer_user_stop(self):
        arms = self.enable_arm_motion()
        def stopped_home(_settings, _cancel):
            self.orchestrator.emergency_stop({})
            return {"success": False, "error": "feedback changed", "lastCommand": arms.home_last_command}
        with patch.object(arms, "home", side_effect=stopped_home):
            with self.assertRaises(EvalError):
                self.orchestrator.home_robot({"confirm": True})
        # The user's ordinary stop is the sole hold. The older home cannot
        # replace it with its earlier command after unwinding.
        self.assertEqual(arms.hold_targets, [None])
        self.assertTrue(self.orchestrator.motion["emergencyStopLatched"])

    def test_user_stop_coalesces_with_already_running_fixed_target_home_fallback(self):
        arms = self.enable_arm_motion()
        arms.home_failure = True
        entered, release = threading.Event(), threading.Event()
        real_hold = arms.hold
        errors = []
        def hold(target=None):
            entered.set()
            if not release.wait(2):
                raise AssertionError("fallback test timed out")
            return real_hold(target=target)
        def run_home():
            try:
                self.orchestrator.home_robot({"confirm": True})
            except EvalError as exc:
                errors.append(exc)
        with patch.object(arms, "hold", side_effect=hold):
            worker = threading.Thread(target=run_home)
            worker.start()
            try:
                self.assertTrue(entered.wait(1))
                stopped = self.orchestrator.emergency_stop({})
                self.assertTrue(stopped["alreadyStopping"])
                self.assertTrue(self.orchestrator.motion_cancel.is_set())
            finally:
                release.set()
                worker.join(2)
        self.assertFalse(worker.is_alive())
        self.assertTrue(errors)
        self.assertEqual(arms.hold_targets, [arms.home_last_command])
        self.assertFalse(self.orchestrator.software_stop_lock.locked())

    def test_background_hold_is_released_immediately_before_executing_client_starts(self):
        arms = self.enable_arm_motion()
        handoff = []
        arms.release_hold = lambda: handoff.append("release_hold")
        real_start = self.orchestrator.client.start
        def start(*args, **kwargs):
            handoff.append("client_start")
            return real_start(*args, **kwargs)
        with patch.object(self.orchestrator.client, "start", side_effect=start):
            self.orchestrator.start_rollout(self.start_payload())
        self.assertEqual(handoff, ["release_hold", "client_start"])
        self.assertEqual(self.wait_for_stop(), "stopped")

    def test_failed_client_start_does_not_restart_hold_or_send_another_target(self):
        arms = self.enable_arm_motion()
        handoff = []
        arms.release_hold = lambda: handoff.append("release_hold")
        with patch.object(self.orchestrator.client, "start", side_effect=RuntimeError("spawn failed")):
            with self.assertRaises(EvalError):
                self.orchestrator.start_rollout(self.start_payload())
        self.assertEqual(handoff, ["release_hold"])
        self.assertEqual(arms.hold_targets, [])
        self.assertEqual(self.orchestrator.dcs.stop_count, 1)

    def test_stop_during_hold_release_prevents_client_spawn(self):
        arms = self.enable_arm_motion()
        arms.release_hold = self.orchestrator.motion_cancel.set
        with patch.object(self.orchestrator.client, "start") as start:
            with self.assertRaises(EvalError) as caught:
                self.orchestrator.start_rollout(self.start_payload())
        self.assertEqual(caught.exception.code, "software_stop_latched")
        start.assert_not_called()
        self.assertEqual(arms.hold_targets, [])
        self.assertEqual(self.orchestrator.dcs.stop_count, 1)

    def test_failed_home_persists_original_reason_across_restart_without_unlocking(self):
        arms = self.enable_arm_motion()
        arms.home_failure = True
        with self.assertRaises(EvalError):
            self.orchestrator.start_rollout(self.start_payload())
        latch = json.loads(self.orchestrator.motion_latch_path.read_text())
        self.assertTrue(latch["latched"])
        self.assertEqual(latch["reason"], "timeout")
        self.assertEqual(latch["error"], "timeout")
        restored = EvalOrchestrator(self.store, self.tasks, self.orchestrator.layouts,
                                    self.orchestrator.ros, arm_controller=arms)
        self.assertEqual(restored.motion["error"], "timeout")
        self.assertTrue(restored.motion["emergencyStopLatched"])
        self.assertTrue(restored.motion_cancel.is_set())
        with self.assertRaises(EvalError) as caught:
            restored._motion_gate()
        self.assertEqual(caught.exception.code, "software_stop_latched")

    def test_latched_reason_or_legacy_error_is_restored_only_when_latched(self):
        for field in ("reason", "error"):
            for latched in (False, True):
                with self.subTest(field=field, latched=latched):
                    self.orchestrator.motion_latch_path.write_text(json.dumps({
                        "latched": latched, field: "left gripper actual=-0.0001 metres",
                    }))
                    restored = EvalOrchestrator(self.store, self.tasks, self.orchestrator.layouts, self.orchestrator.ros)
                    self.assertEqual(restored.motion["emergencyStopLatched"], latched)
                    self.assertEqual(restored.motion["error"], "left gripper actual=-0.0001 metres" if latched else None)

    def test_manual_home_cannot_clear_latch_during_hold_and_duplicate_stop_coalesces(self):
        arms = self.enable_arm_motion()
        entered, release = threading.Event(), threading.Event()
        calls = []
        def blocking_hold():
            calls.append("hold")
            entered.set()
            release.wait(3)
            return {"success": True}
        arms.hold = blocking_hold
        self.orchestrator.motion_lock.acquire()
        worker = threading.Thread(target=lambda: self.orchestrator.emergency_stop({}))
        worker.start()
        self.assertTrue(entered.wait(1))
        # A cancelled homing loop can release its lock before stop feedback is
        # confirmed. The independent stop guard must still prevent resumption.
        self.orchestrator.motion_lock.release()
        try:
            for operation in (lambda: self.orchestrator.home_robot({"confirm": True, "resetEmergency": True}),
                              lambda: self.orchestrator.capture_home({"confirm": True})):
                with self.assertRaises(EvalError) as caught:
                    operation()
                self.assertEqual(caught.exception.code, "software_stop_in_progress")
            result = self.orchestrator.emergency_stop({})
            self.assertTrue(result["alreadyStopping"])
            self.assertEqual(calls, ["hold"])
            self.assertTrue(result["motion"]["emergencyStopLatched"])
        finally:
            release.set()
            worker.join(2)
        self.assertFalse(worker.is_alive())

    def test_client_failure_holds_without_automatic_home(self):
        arms = self.enable_arm_motion()
        self.client_script.write_text("raise SystemExit(3)\n")
        self.orchestrator.start_rollout(self.start_payload())
        self.assertEqual(self.wait_for_stop(), "client_failed")
        self.assertEqual(arms.home_calls, 1)
        self.assertCountEqual([item[0] for item in self.timeline[-2:]], ["hold", "record_stop"])

    def test_failed_recording_stop_prevents_post_home(self):
        arms = self.enable_arm_motion()
        self.orchestrator.dcs.stop_recording = lambda: {"success": False, "error": "stop timeout"}
        self.orchestrator.start_rollout(self.start_payload())
        self.assertEqual(self.wait_for_stop(), "stop_failed")
        self.assertEqual(arms.home_calls, 1)
        self.assertTrue(self.orchestrator.dcs.collecting)

    def test_global_software_stop_retries_failed_hold_without_active_session(self):
        arms = self.enable_arm_motion()
        calls = []
        def hold():
            calls.append("hold")
            return {"success": len(calls) > 1, "error": "feedback stale" if len(calls) == 1 else None}
        arms.hold = hold
        first = self.orchestrator.emergency_stop({})
        self.assertFalse(first["hold"]["success"])
        second = self.orchestrator.emergency_stop({})
        self.assertTrue(second["hold"]["success"])
        self.assertEqual(calls, ["hold", "hold"])
        self.assertTrue(second["motion"]["emergencyStopLatched"])
        self.store.save({"client": {"arguments": ["--dry-run"]}})
        self.orchestrator.emergency_stop({})
        self.assertEqual(calls, ["hold", "hold"])

    def test_real_run_requires_home_when_enabled_but_dryrun_never_moves(self):
        arms = self.enable_arm_motion()
        self.store.save({"armMotion": {"homePose": None}})
        with self.assertRaises(EvalError) as caught:
            self.orchestrator.start_rollout(self.start_payload())
        self.assertEqual(caught.exception.code, "home_pose_required")
        self.store.save({"client": {"arguments": ["--dry-run"]}})
        self.orchestrator.start_rollout(self.start_payload())
        self.assertEqual(self.wait_for_stop(), "stopped")
        self.assertEqual(arms.home_calls, 0)
        self.assertFalse(any(item[0] == "hold" for item in self.timeline))

    def score_payload(self):
        subgoals = self.tasks.task("T1")["subgoals"]
        return {
            "sessionId": self.orchestrator.current["id"],
            "taskId": "T1",
            "rollout": 1,
            "objective": {
                "taskSuccess": 1,
                "subgoals": [True] * len(subgoals),
                "recoverySuccess": None,
                "collisionEvent": False,
                "safetyEvent": False,
                "interventionCount": 0,
                "retryCount": 0,
                "notes": "ok",
            },
            "evaluators": [
                {
                    "name": f"evaluator-{index}",
                    "scores": {
                        "executionQuality": 3,
                        "efficiency": 3,
                        "safety": 3,
                        "recoveryRobustness": 3,
                    },
                    "notes": "",
                }
                for index in range(1, 2)
            ],
        }

    def test_task_catalog_has_three_times_23_rollouts(self):
        public = self.tasks.public()
        self.assertEqual(len(public["tasks"]), 3)
        self.assertTrue(all(len(task["rollouts"]) == 23 for task in public["tasks"]))
        self.assertTrue(all(task["requiredMaterials"] for task in public["tasks"]))
        self.assertNotIn("modelOrderProtocol", public)
        self.assertTrue(all("modelOrder" not in rollout for task in public["tasks"] for rollout in task["rollouts"]))

    def test_unconfigured_client_fails_with_robot_specific_error(self):
        config = self.store.get()
        config["client"]["script"] = ""
        with self.assertRaises(EvalError) as context:
            self.orchestrator._validate_client_config(config)
        self.assertEqual(context.exception.code, "client_not_configured")
        self.assertIn("Songling", str(context.exception))

    def test_button_scoring_revision_excludes_observation_from_old_snapshot(self):
        self.orchestrator.start_rollout(self.start_payload())
        self.assertEqual(self.wait_for_stop(), "stopped")
        session = self.orchestrator.current
        labels = self.tasks.task("T1")["subgoals"]
        self.assertEqual(len(labels), 4)
        old_labels = ["完成观察阶段且未提前按键"] + labels
        session["manifest"]["task"]["subgoals"] = old_labels
        payload = self.score_payload()
        payload["objective"]["subgoals"] = [True, True, False, False, False]
        with self.assertRaises(EvalError):
            self.orchestrator.save_score(payload)
        payload["objective"]["subgoals"] = [True, False, False, False]
        score = self.orchestrator.save_score(payload)
        self.assertEqual(score["objective"]["totalSubgoals"], 4)
        self.assertEqual(score["objective"]["completedSubgoals"], 1)
        self.assertEqual(score["objective"]["subgoalProgress"], 0.25)
        self.assertEqual(session["manifest"]["task"]["subgoals"], old_labels)
        self.assertEqual(score["objective"]["subgoalRuleRevision"], "t1_button_subgoals_20261116")

    def test_towel_scoring_revision_accepts_three_goals_from_old_snapshot(self):
        self.orchestrator.start_rollout(self.start_payload())
        self.assertEqual(self.wait_for_stop(), "stopped")
        session = self.orchestrator.current
        task = self.tasks.task("T2")
        current_labels = list(task["subgoals"])
        self.assertEqual(len(current_labels), 3)
        old_labels = current_labels[:2] + ["重新观察并调整柔性状态"] + current_labels[2:]
        task["subgoals"] = old_labels
        session["taskId"] = "T2"
        session["manifest"]["task"] = task
        payload = self.score_payload()
        payload["taskId"] = "T2"
        payload["objective"]["subgoals"] = [True, False, True, True]
        with self.assertRaises(EvalError):
            self.orchestrator.save_score(payload)
        payload["objective"]["subgoals"] = [True, False, True]
        score = self.orchestrator.save_score(payload)
        self.assertEqual(score["objective"]["totalSubgoals"], 3)
        self.assertEqual(score["objective"]["completedSubgoals"], 2)
        self.assertEqual(score["objective"]["subgoalProgress"], 0.666667)
        self.assertEqual([item["label"] for item in score["objective"]["subgoals"]], current_labels)
        self.assertEqual(session["manifest"]["task"]["subgoals"], old_labels)
        self.assertEqual(score["objective"]["subgoalRuleRevision"], "t2_three_subgoals_20261115")

    def test_full_lifecycle_and_stable_integrity_hashes(self):
        started = self.orchestrator.start_rollout(self.start_payload())
        self.assertEqual(started["current"]["status"], "running")
        self.assertEqual(self.wait_for_stop(), "stopped")
        stopped = self.orchestrator.current_status()["current"]
        self.assertFalse(stopped["recordingStarted"])
        self.assertTrue(stopped["recordingCaptured"])
        self.assertTrue(stopped["recordingSaved"])
        self.assertEqual(stopped["layoutId"], "layout_test")
        self.assertEqual(stopped["evaluationSet"], "eval_test")
        self.assertEqual(
            self.orchestrator.current["manifest"]["client"]["invocationCount"], 1
        )
        self.assertEqual(
            self.orchestrator.current["manifest"]["client"]["launchAttemptCount"], 1
        )
        self.assertEqual(
            self.orchestrator.current["manifest"]["client"]["startedCount"], 1
        )
        self.assertEqual(self.orchestrator.dcs.start_count, 1)
        self.assertEqual(self.orchestrator.dcs.stop_count, 1)
        score = self.orchestrator.save_score(self.score_payload())
        self.assertEqual(score["objective"]["subgoalProgress"], 1)

        with self.assertRaises(EvalError) as context:
            self.orchestrator.start_rollout(self.start_payload())
        self.assertEqual(context.exception.code, "previous_rollout_not_finalized")

        index = self.orchestrator.finalize()
        self.assertTrue(index["complete"])
        second_index = self.orchestrator.finalize()
        self.assertEqual(second_index["generatedAt"], index["generatedAt"])
        with self.assertRaises(EvalError):
            self.orchestrator.save_score(self.score_payload())
        package = Path(self.orchestrator.current["packagePath"])
        self.assertEqual(
            (package / "client_invocations.txt").read_text(encoding="utf-8"),
            "started\n",
        )
        for required in (
            "manifest.json",
            "reset.json",
            "events.jsonl",
            "score.json",
            "server_config.json",
            "recording_config.yaml",
            "client.log",
            "package_index.json",
            "layout/layout.json",
            "raw/episode_000/episode.mcap",
        ):
            self.assertTrue((package / required).is_file(), required)

        for item in index["files"]:
            if item["sha256"]:
                actual = hashlib.sha256((package / item["path"]).read_bytes()).hexdigest()
                self.assertEqual(item["sha256"], actual, item["path"])

    def test_operator_instruction_override_reaches_client_and_manifest(self):
        self.store.save({"client": {
            "arguments": ["--instruction", "{instruction}"],
        }})
        payload = self.start_payload()
        payload["instruction"] = "Press the buttons only after the final light."
        started = self.orchestrator.start_rollout(payload)
        self.assertEqual(started["current"]["instruction"], payload["instruction"])
        self.assertEqual(self.wait_for_stop(), "stopped")
        manifest = self.orchestrator.current["manifest"]
        self.assertEqual(manifest["task"]["instruction"], payload["instruction"])
        self.assertEqual(
            manifest["task"]["instructionPreset"],
            self.tasks.rollout("T1", 1)["prompt"],
        )
        self.assertEqual(manifest["task"]["instructionSource"], "operator_override")
        command = manifest["client"]["command"]
        self.assertEqual(command[command.index("--instruction") + 1], payload["instruction"])
        expected_hash = hashlib.sha256(payload["instruction"].encode("utf-8")).hexdigest()
        self.assertEqual(manifest["client"]["instructionSha256"], expected_hash)

    def test_blank_operator_instruction_is_rejected(self):
        payload = self.start_payload()
        payload["instruction"] = "   "
        with self.assertRaises(EvalError) as context:
            self.orchestrator.start_rollout(payload)
        self.assertEqual(context.exception.code, "instruction_invalid")

    def test_towel_override_controls_command_and_snapshots_without_changing_other_tasks(self):
        self.store.save({"client": {
            "arguments": ["--execution-horizon", "{episode_horizon}"],
            "profile": {"episodeHorizon": "1500", "maxEpisodeSteps": "1500"},
            "taskProfiles": {task: {"episodeHorizon": "1500", "maxEpisodeSteps": "1500"}
                             for task in ("T1", "T2", "T3")},
        }})
        config_before = self.store.path.read_bytes()
        layout_path = self.layout_root / "layout_test" / "layout.json"
        for task_id, expected in (("T2", "1500"), ("T1", "1500"), ("T3", "1500")):
            with self.subTest(task=task_id):
                layout = json.loads(layout_path.read_text())
                layout["taskId"] = task_id
                layout_path.write_text(json.dumps(layout))
                payload = self.start_payload()
                payload["taskId"] = task_id
                payload["checklist"]["task"] = {
                    f"task_{index + 1}": True
                    for index, _ in enumerate(self.tasks.task(task_id)["taskResetChecklist"])
                }
                fresh = time.monotonic()
                for frame in self.orchestrator.ros.frames.values():
                    frame["received"] = fresh
                self.orchestrator.ros.joints = {"left": fresh, "right": fresh}
                started = self.orchestrator.start_rollout(payload)
                self.assertEqual(self.wait_for_stop(), "stopped")
                package = Path(started["current"]["packagePath"])
                manifest = json.loads((package / "manifest.json").read_text())
                snapshot = json.loads((package / "server_config.json").read_text())
                effective = manifest["protocolSnapshot"]["clientProfile"]
                self.assertEqual(effective["episodeHorizon"], expected)
                self.assertEqual(effective["maxEpisodeSteps"], expected)
                self.assertEqual(snapshot["clientProfile"], effective)
                self.assertEqual(manifest["client"]["command"][-2:], ["--execution-horizon", expected])
                override = {"episodeHorizon": "1500", "maxEpisodeSteps": "1500"}
                self.assertEqual(manifest["protocolSnapshot"]["taskProfileOverride"], override)
                self.assertEqual(snapshot["taskProfileOverride"], override)
                self.assertEqual(self.store.path.read_bytes(), config_before)
                self.orchestrator.defer_review({"sessionId": started["current"]["id"],
                                                "confirm": True, "reason": "offline task override test"})

    def test_incomplete_package_automatically_uses_next_attempt(self):
        self.orchestrator.start_rollout(self.start_payload())
        self.assertEqual(self.wait_for_stop(), "stopped")
        self.orchestrator.save_score(self.score_payload())
        self.orchestrator.finalize()

        package = Path(self.orchestrator.current["packagePath"])
        manifest_path = package / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["packageIndex"]["complete"] = False
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        # An old page still submitting attempt 1 cannot overwrite evidence.
        started = self.orchestrator.start_rollout(self.start_payload())
        self.assertEqual(started["current"]["status"], "running")
        self.assertEqual(started["current"]["attempt"], 2)
        self.assertNotEqual(started["current"]["packagePath"], str(package))
        self.assertEqual(self.wait_for_stop(), "stopped")
        self.assertFalse(json.loads(manifest_path.read_text())["packageIndex"]["complete"])

    def test_recording_profile_contains_configured_topics(self):
        package = self.root / "profile-test"
        package.mkdir()
        config = self.store.get()
        config["cameras"].update(
            {
                "front": "/custom/front/compressed",
                "left": "/custom/left/compressed",
                "right": "/custom/right/compressed",
                "reset": "/custom/reset/compressed",
                "resetCameraIndependent": True,
            }
        )
        config["robotTopics"].update(
            {
                "leftJoint": "/custom/joint_left",
                "rightJoint": "/custom/joint_right",
            }
        )
        output = self.orchestrator._write_recording_config(package, config)
        profile = yaml.safe_load(output.read_text(encoding="utf-8"))
        for topic in (
            "/custom/front/compressed",
            "/custom/left/compressed",
            "/custom/right/compressed",
            "/custom/reset/compressed",
        ):
            self.assertIn(topic, profile["topics"]["image"])
        for topic in ("/custom/joint_left", "/custom/joint_right"):
            self.assertIn(topic, profile["topics"]["joint"])

    def test_loaded_checkpoint_overrides_stale_labels_and_allows_success_repeats(self):
        checkpoint = self.store.get()["a800"]["checkpoint"]
        payload = self.start_payload()
        payload["modelId"] = "Model C"
        started = self.orchestrator.start_rollout(payload)
        self.assertEqual(started["current"]["modelId"], checkpoint)
        self.assertEqual(started["loadedModel"]["checkpoint"], checkpoint)
        self.assertFalse(started["loadedModel"]["checkpointIdentityVerified"])
        self.assertEqual(self.wait_for_stop(), "stopped")
        manifest = self.orchestrator.current["manifest"]
        self.assertEqual(manifest["model"]["checkpoint"], checkpoint)
        self.assertNotIn("plannedOrder", manifest["model"])
        self.orchestrator.save_score(self.score_payload())
        self.orchestrator.finalize()
        first_package = Path(self.orchestrator.current["packagePath"])
        first_manifest = (first_package / "manifest.json").read_bytes()

        # A successful attempt remains intact; another operator-started attempt
        # uses the same loaded model, regardless of a stale arbitrary label.
        payload["modelId"] = "arbitrary-browser-label"
        repeated = self.orchestrator.start_rollout(payload)
        self.assertEqual(repeated["current"]["attempt"], 2)
        self.assertEqual(repeated["current"]["modelId"], checkpoint)
        self.assertEqual(self.wait_for_stop(), "stopped")
        self.assertEqual((first_package / "manifest.json").read_bytes(), first_manifest)

    def test_checkpoint_change_starts_new_attempt_series_without_model_order(self):
        self.orchestrator.start_rollout(self.start_payload())
        self.assertEqual(self.wait_for_stop(), "stopped")
        self.orchestrator.save_score(self.score_payload())
        self.orchestrator.finalize()
        checkpoint = "/checkpoints/another-model/step50000"
        self.store.save({"a800": {"checkpoint": checkpoint}})
        payload = self.start_payload()
        payload.pop("modelId")
        payload.pop("attempt")
        started = self.orchestrator.start_rollout(payload)
        self.assertEqual(started["current"]["modelId"], checkpoint)
        self.assertEqual(started["current"]["attempt"], 1)
        self.assertEqual(self.wait_for_stop(), "stopped")

    def test_loaded_model_can_start_any_selected_rollout(self):
        layout_path = self.layout_root / "layout_test" / "layout.json"
        layout = json.loads(layout_path.read_text())
        layout["rollout"] = 3
        layout_path.write_text(json.dumps(layout))
        payload = self.start_payload()
        payload["rollout"] = 3
        payload.pop("modelId")
        started = self.orchestrator.start_rollout(payload)
        self.assertEqual(started["current"]["rollout"], 3)
        self.assertEqual(started["current"]["modelId"], self.store.get()["a800"]["checkpoint"])
        self.assertEqual(self.wait_for_stop(), "stopped")

    def test_owned_identity_uses_launch_snapshot_and_rejects_config_drift(self):
        config = self.store.get()
        self.orchestrator.a800_launch_settings = self.orchestrator._a800_identity(config["a800"])
        self.store.save({"a800": {"checkpoint": "/checkpoints/not-loaded"}})
        with patch.object(self.orchestrator.a800, "status", return_value={"running": True}):
            model = self.orchestrator.current_status()["loadedModel"]
            self.assertEqual(model["checkpoint"], config["a800"]["checkpoint"])
            self.assertTrue(model["checkpointIdentityVerified"])
            with self.assertRaises(EvalError) as caught:
                self.orchestrator.start_rollout(self.start_payload())
        self.assertEqual(caught.exception.code, "owned_policy_server_config_mismatch")
        self.assertEqual(self.orchestrator.dcs.start_count, 0)

    def test_legacy_stopped_model_c_recovers_and_scores_with_one_evaluator(self):
        self.store.save({"client": {"arguments": ["--dry-run"]}})
        self.orchestrator.start_rollout(self.start_payload())
        self.assertEqual(self.wait_for_stop(), "stopped")
        package = Path(self.orchestrator.current["packagePath"])
        manifest_path = package / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["model"] = {"id": "Model C", "attempt": 1, "plannedOrder": ["Model C", "Model A", "Model B"]}
        manifest["recording"]["stopResponse"]["validation_result"] = {"errors": ["missing action topic"]}
        manifest_path.write_text(json.dumps(manifest))
        old_bytes = manifest_path.read_bytes()

        recovered = EvalOrchestrator(self.store, self.tasks, self.orchestrator.layouts, self.orchestrator.ros)
        recovered.dcs = self.orchestrator.dcs
        recovered.policy_health = self.orchestrator.policy_health
        self.orchestrator = recovered
        current = recovered.current_status()["current"]
        self.assertEqual(current["status"], "stopped")
        self.assertEqual(current["modelId"], "Model C")
        self.assertTrue(current["clientDryRun"])
        self.assertEqual(current["stopReason"], "client_completed")
        self.assertEqual(current["clientReturncode"], 0)
        self.assertEqual(current["recordingValidationErrors"], ["missing action topic"])
        self.assertEqual(manifest_path.read_bytes(), old_bytes)
        payload = self.score_payload()
        payload["evaluators"][0]["scores"].update({"executionQuality": 1, "efficiency": 2})
        score = recovered.save_score(payload)
        self.assertEqual(len(score["humanEvaluation"]["evaluators"]), 1)
        self.assertEqual(score["humanEvaluation"]["dimensionAverages"]["executionQuality"], 1)
        self.assertEqual(score["humanEvaluation"]["overallAverage"], 2.25)
        recovered.finalize()
        self.assertEqual(json.loads(manifest_path.read_text())["model"]["id"], "Model C")

        # The legacy checkpoint comes from server_config.json, not its Model C label.
        started = recovered.start_rollout(self.start_payload())
        self.assertEqual(started["current"]["attempt"], 2)
        self.assertEqual(self.wait_for_stop(), "stopped")

    def test_score_requires_exactly_one_valid_evaluator(self):
        self.orchestrator.start_rollout(self.start_payload())
        self.assertEqual(self.wait_for_stop(), "stopped")
        for count in (0, 2, 3):
            payload = self.score_payload()
            payload["evaluators"] = payload["evaluators"] * count
            with self.assertRaises(EvalError):
                self.orchestrator.save_score(payload)
        payload = self.score_payload()
        payload["evaluators"][0]["scores"]["safety"] = True
        with self.assertRaises(EvalError):
            self.orchestrator.save_score(payload)
        self.assertFalse((Path(self.orchestrator.current["packagePath"]) / "score.json").exists())

    def test_close_dry_run_preserves_evidence_without_fabricating_scores(self):
        self.store.save({"client": {"arguments": ["--dry-run"]}})
        self.orchestrator.start_rollout(self.start_payload())
        self.assertEqual(self.wait_for_stop(), "stopped")
        package = Path(self.orchestrator.current["packagePath"])
        original = (package / "manifest.json").read_bytes()
        original_bag = (package / "raw/episode_000/episode.bag").read_bytes()
        payload = {
            "sessionId": self.orchestrator.current["id"],
            "reason": "switch_to_real_execution",
        }

        # Exercise the actual authenticated route and subsequent config unlock.
        from app import create_app
        with patch("app.EvalOrchestrator", return_value=self.orchestrator):
            app = create_app(self.store.path)
        web = app.test_client()
        self.assertEqual(web.post("/api/rollouts/close-dry-run", json=payload).status_code, 403)
        headers = {"X-Eval-Token": app.extensions["eval_action_token"]}
        response = web.post("/api/rollouts/close-dry-run", json=payload, headers=headers)
        self.assertEqual(response.status_code, 200, response.get_json())
        index = response.get_json()["packageIndex"]
        self.assertFalse(index["complete"])
        self.assertFalse(index["checks"]["scorePresent"])
        self.assertFalse((package / "score.json").exists())
        self.assertEqual((package / "manifest.before_dry_run_close.json").read_bytes(), original)
        self.assertEqual((package / "raw/episode_000/episode.bag").read_bytes(), original_bag)
        manifest = json.loads((package / "manifest.json").read_text())
        self.assertEqual(manifest["status"], "finalized")
        self.assertEqual(manifest["scoreStatus"], "not_applicable")
        self.assertTrue(manifest["disposition"]["excludedFromEvaluation"])
        self.assertEqual(manifest["disposition"]["kind"], "dry_run")
        for item in index["files"]:
            self.assertEqual(item["sha256"], hashlib.sha256((package / item["path"]).read_bytes()).hexdigest())
        response = web.put("/api/config", json={"client": {"arguments": ["--execute-actions"]}}, headers=headers)
        self.assertEqual(response.status_code, 200, response.get_json())
        recovered = EvalOrchestrator(self.store, self.tasks, self.orchestrator.layouts, self.orchestrator.ros)
        self.assertIsNone(recovered.current)

    def stopped_review_payload(self):
        self.orchestrator.start_rollout(self.start_payload())
        self.assertEqual(self.wait_for_stop(), "stopped")
        return {"sessionId": self.orchestrator.current["id"], "confirm": True,
                "reason": "Stopped after hardware target-limit fault; retain for human review"}

    def test_defer_review_api_preserves_failed_attempt_and_resume_uses_original_model(self):
        payload = self.stopped_review_payload()
        package = Path(self.orchestrator.current["packagePath"])
        names = ("manifest.json", "events.jsonl", "server_config.json", "client.log", "raw/episode_000/episode.bag")
        originals = {name: (package / name).read_bytes() for name in names}
        original_model = self.orchestrator.current["manifest"]["model"].copy()
        from app import create_app
        with patch("app.EvalOrchestrator", return_value=self.orchestrator), patch("app.ConfigStore", return_value=self.store):
            app = create_app(self.store.path)
        web = app.test_client()
        headers = {"X-Eval-Token": app.extensions["eval_action_token"]}
        self.assertEqual(web.post("/api/rollouts/defer-review", json=payload).status_code, 403)
        self.assertEqual(web.post("/api/rollouts/defer-review", json={**payload, "confirm": False}, headers=headers).status_code, 409)
        self.assertEqual(web.put("/api/config", json={"a800": {"checkpoint": "/checkpoints/pi05"}}, headers=headers).status_code, 409)
        response = web.post("/api/rollouts/defer-review", json=payload, headers=headers)
        self.assertEqual(response.status_code, 200, response.get_json())
        self.assertIsNone(response.get_json()["current"])
        self.assertTrue(response.get_json()["reviewDeferralSupported"])
        manifest = json.loads((package / "manifest.json").read_text())
        self.assertEqual(manifest["status"], "awaiting_review")
        self.assertEqual(manifest["scoreStatus"], "unscored")
        self.assertEqual(manifest["model"], original_model)
        self.assertFalse(manifest.get("disposition", {}).get("excludedFromEvaluation", False))
        self.assertFalse((package / "score.json").exists())
        self.assertFalse((package / "package_index.json").exists())
        self.assertEqual((package / "manifest.before_review_deferral.json").read_bytes(), originals["manifest.json"])
        self.assertEqual((package / "events.before_review_deferral.jsonl").read_bytes(), originals["events.jsonl"])
        self.assertTrue((package / "events.jsonl").read_bytes().startswith(originals["events.jsonl"]))
        for name in names[2:]:
            self.assertEqual((package / name).read_bytes(), originals[name])
        record = next(r for r in self.orchestrator.recordings() if r["package"] == package.name)
        self.assertEqual(record["sessionId"], payload["sessionId"])
        self.assertEqual(record["scoreStatus"], "unscored")
        recovered = EvalOrchestrator(self.store, self.tasks, self.orchestrator.layouts, self.orchestrator.ros)
        self.assertIsNone(recovered.current, "restart must not reactivate intentionally deferred review")
        response = web.put("/api/config", json={"a800": {"checkpoint": "/checkpoints/pi05", "localPort": 18849, "remotePort": 8849}}, headers=headers)
        self.assertEqual(response.status_code, 200, response.get_json())
        self.orchestrator.start_rollout(self.start_payload())
        self.assertEqual(self.wait_for_stop(), "stopped")
        self.assertEqual(self.orchestrator.current["manifest"]["model"]["checkpoint"], "/checkpoints/pi05")
        resume_path = f"/api/recordings/{package.name}/resume-review"
        self.assertEqual(web.post(resume_path, json=payload, headers=headers).status_code, 409)
        second_payload = {"sessionId": self.orchestrator.current["id"], "confirm": True, "reason": "Second pending human review"}
        self.orchestrator.defer_review(second_payload)
        self.assertEqual(web.post(resume_path, json=payload).status_code, 403)
        self.assertEqual(web.post(resume_path, json={**payload, "confirm": False}, headers=headers).status_code, 409)
        response = web.post(resume_path, json=payload, headers=headers)
        self.assertEqual(response.status_code, 200, response.get_json())
        self.assertEqual(response.get_json()["current"]["modelId"], original_model["id"])
        self.assertEqual(response.get_json()["loadedModel"]["checkpoint"], "/checkpoints/pi05")
        self.assertEqual(web.put("/api/config", json={}, headers=headers).status_code, 409)
        score_payload = self.score_payload()
        with patch.object(self.tasks, "task", side_effect=AssertionError("use original task snapshot")), \
                patch.object(self.tasks, "rollout", side_effect=AssertionError("use original rollout snapshot")):
            self.orchestrator.save_score(score_payload)
        index = self.orchestrator.finalize()
        self.assertTrue(index["complete"])
        final_manifest = json.loads((package / "manifest.json").read_text())
        self.assertEqual(final_manifest["model"], original_model)
        self.assertEqual(final_manifest["scoreStatus"], "scored")
        self.assertEqual((package / "server_config.json").read_bytes(), originals["server_config.json"])

    def test_defer_review_rejects_wrong_state_identity_reason_or_existing_score_without_writes(self):
        payload = self.stopped_review_payload()
        session = self.orchestrator.current
        package = Path(session["packagePath"])
        originals = {name: (package / name).read_bytes() for name in ("manifest.json", "events.jsonl")}
        for update, code in (({"sessionId": "old"}, "session_changed"), ({"confirm": False}, "confirmation_required"),
                             ({"reason": "  "}, "review_reason_required"), ({"reason": None}, "review_reason_required")):
            with self.subTest(update=update), self.assertRaises(EvalError) as caught:
                self.orchestrator.defer_review({**payload, **update})
            self.assertEqual(caught.exception.code, code)
        for status in ("running", "stopping", "setup_failed", "scored", "finalized", "recovery_required"):
            with self.subTest(status=status), patch.dict(session, {"status": status}), self.assertRaises(EvalError) as caught:
                self.orchestrator.defer_review(payload)
            self.assertEqual(caught.exception.code, "review_requires_stopped")
        with patch.dict(session["manifest"], {"score": {"path": "score.json"}}), self.assertRaises(EvalError) as caught:
            self.orchestrator.defer_review(payload)
        self.assertEqual(caught.exception.code, "review_not_unscored")
        for name, data in originals.items():
            self.assertEqual((package / name).read_bytes(), data)
        self.assertFalse((package / "manifest.before_review_deferral.json").exists())

    def test_defer_failed_client_retains_evidence_and_restores_failure_for_review(self):
        arms = self.enable_arm_motion()
        self.client_script.write_text(
            "import os\nfrom pathlib import Path\n"
            "p=Path(os.environ['ROBOT_EVAL_PACKAGE'])\n"
            "(p/'client_trace.jsonl').write_text('{\"reason\":\"driver_health_interlock\"}\\n')\n"
            "raise SystemExit(2)\n")
        self.orchestrator.start_rollout(self.start_payload())
        self.assertEqual(self.wait_for_stop(), "client_failed")
        session = self.orchestrator.current
        package = Path(session["packagePath"])
        payload = {"sessionId": session["id"], "confirm": True,
                   "reason": "Keep failed OpenWAM attempt for review while diagnosing controller"}
        names = ("manifest.json", "events.jsonl", "server_config.json", "client.log",
                 "client_trace.jsonl", "raw/episode_000/episode.bag")
        original = {name: (package / name).read_bytes() for name in names}
        recorder_counts = (self.orchestrator.dcs.start_count, self.orchestrator.dcs.stop_count)
        timeline = list(self.timeline)
        # A terminal label alone never permits leaving a still-running process.
        with patch.object(self.orchestrator.client, "status", return_value={"running": True}):
            with self.assertRaises(EvalError) as caught:
                self.orchestrator.defer_review(payload)
            self.assertEqual(caught.exception.code, "rollout_running")
        self.assertEqual((package / "manifest.json").read_bytes(), original["manifest.json"])
        with patch.object(arms, "home", side_effect=AssertionError("review must not home")), \
                patch.object(arms, "hold", side_effect=AssertionError("review must not command hold")), \
                patch.object(arms, "capture_home", side_effect=AssertionError("review must not capture")):
            result = self.orchestrator.defer_review(payload)
            self.assertIsNone(result["current"])
            self.assertIsNone(self.orchestrator.current)
            manifest = json.loads((package / "manifest.json").read_text())
            self.assertEqual(manifest["status"], "awaiting_review")
            self.assertEqual(manifest["review"]["originalTerminalStatus"], "client_failed")
            self.assertEqual((package / "manifest.before_review_deferral.json").read_bytes(), original["manifest.json"])
            self.assertEqual((package / "events.before_review_deferral.jsonl").read_bytes(), original["events.jsonl"])
            for name in names[2:]:
                self.assertEqual((package / name).read_bytes(), original[name])
            self.assertFalse((package / "score.json").exists())
            self.assertFalse((package / "package_index.json").exists())
            self.orchestrator.resume_review(package.name, payload)
            self.assertEqual(self.orchestrator.current["status"], "client_failed")
            self.assertEqual(self.orchestrator.current["manifest"]["client"], session["manifest"]["client"])
            self.assertEqual(self.orchestrator.current["manifest"]["stop"], session["manifest"]["stop"])
        self.assertEqual(self.timeline, timeline)
        self.assertEqual((self.orchestrator.dcs.start_count, self.orchestrator.dcs.stop_count), recorder_counts)
        self.assertFalse((package / "score.json").exists())

    def test_review_transitions_refuse_live_holds_unknown_recorder_and_operation_locks(self):
        payload = self.stopped_review_payload()
        package = Path(self.orchestrator.current["packagePath"])
        original_manifest = (package / "manifest.json").read_bytes()
        for lock, code in ((self.orchestrator.start_lock, "server_operation_in_progress"),
                           (self.orchestrator.session_operation_lock, "session_operation_in_progress"),
                           (self.orchestrator.motion_lock, "rollout_running"),
                           (self.orchestrator.software_stop_lock, "rollout_running"),
                           (self.orchestrator.recording_stop_lock, "rollout_running")):
            lock.acquire()
            try:
                with self.assertRaises(EvalError) as caught:
                    self.orchestrator.defer_review(payload)
                self.assertEqual(caught.exception.code, code)
            finally:
                lock.release()
        for status in ({"holding": True, "homing": False}, {"holding": False, "homing": True}, {}):
            with patch.object(self.orchestrator.arm_controller, "status", return_value=status), self.assertRaises(EvalError) as caught:
                self.orchestrator.defer_review(payload)
            self.assertEqual(caught.exception.code, "arm_motion_busy")
        for status, code in (({"is_collecting": True}, "collection_active"), ({}, "collection_state_unknown"),
                             ({"is_collecting": False}, "mcap_conversion_active"),
                             ({"is_collecting": False, "is_converting": True}, "mcap_conversion_active"),
                             ({"is_collecting": False, "is_converting": False, "mcap_queue": {"queue_size": 1}}, "mcap_conversion_active")):
            with patch.object(self.orchestrator.dcs, "status", return_value=status), self.assertRaises(EvalError) as caught:
                self.orchestrator.defer_review(payload)
            self.assertEqual(caught.exception.code, code)
        with patch.object(self.orchestrator.client, "status", return_value={"running": True}), self.assertRaises(EvalError):
            self.orchestrator.defer_review(payload)
        active = package / "recording.active"
        active.write_bytes(b"pending recorder close")
        with self.assertRaises(EvalError) as caught:
            self.orchestrator.defer_review(payload)
        self.assertEqual(caught.exception.code, "collection_active")
        active.unlink()
        self.assertEqual((package / "manifest.json").read_bytes(), original_manifest)
        self.assertFalse((package / "manifest.before_review_deferral.json").exists())

    def test_resume_review_rejects_snapshot_changes_and_keeps_unscored_package_unuploadable(self):
        payload = self.stopped_review_payload()
        package = Path(self.orchestrator.current["packagePath"])
        self.orchestrator.defer_review(payload)
        original = (package / "manifest.json").read_bytes()
        with self.assertRaises(EvalError) as caught:
            self.orchestrator.resume_review(package.name, {**payload, "sessionId": "stale"})
        self.assertEqual(caught.exception.code, "session_changed")
        self.store.save({"a800": {"sshTarget": "root@unit-test.invalid", "remoteRepo": "/test/repo"}})
        with patch("core.subprocess.run", side_effect=AssertionError("must not upload unscored data")), self.assertRaises(EvalError) as caught:
            self.orchestrator.upload_recordings([package.name], "/evaluation", confirm=True)
        self.assertEqual(caught.exception.code, "recording_not_finalized")
        manifest = json.loads(original)
        manifest["model"]["checkpoint"] = "/checkpoints/different"
        (package / "manifest.json").write_text(json.dumps(manifest))
        with self.assertRaises(EvalError) as caught:
            self.orchestrator.resume_review(package.name, payload)
        self.assertEqual(caught.exception.code, "review_snapshot_changed")
        self.assertIsNone(self.orchestrator.current)
        (package / "manifest.json").write_bytes(original)
        server_config = (package / "server_config.json").read_bytes()
        (package / "server_config.json").write_text('{}')
        with self.assertRaises(EvalError) as caught:
            self.orchestrator.resume_review(package.name, payload)
        self.assertEqual(caught.exception.code, "review_snapshot_changed")
        (package / "server_config.json").write_bytes(server_config)
        with patch.object(self.orchestrator.dcs, "status", return_value={"is_collecting": True}), self.assertRaises(EvalError):
            self.orchestrator.resume_review(package.name, payload)
        self.assertEqual((package / "manifest.json").read_bytes(), original)
        self.assertFalse((package / "score.json").exists())

    def test_repeated_defer_resume_keeps_first_backup_and_every_reason_event(self):
        payload = self.stopped_review_payload()
        package = Path(self.orchestrator.current["packagePath"])
        original_manifest = (package / "manifest.json").read_bytes()
        original_events = (package / "events.jsonl").read_bytes()
        model = self.orchestrator.current["manifest"]["model"].copy()
        for reason in ("Need review after target-limit fault", "Human review still pending"):
            self.orchestrator.defer_review({**payload, "reason": reason})
            self.assertEqual((package / "manifest.before_review_deferral.json").read_bytes(), original_manifest)
            self.assertEqual((package / "events.before_review_deferral.jsonl").read_bytes(), original_events)
            self.orchestrator.resume_review(package.name, payload)
            self.assertEqual(self.orchestrator.current["manifest"]["model"], model)
            self.assertEqual(self.orchestrator.current["manifest"]["scoreStatus"], "unscored")
        events = [json.loads(line) for line in (package / "events.jsonl").read_text().splitlines()]
        reasons = [event["details"]["reason"] for event in events if event["type"] == "review_deferred"]
        self.assertEqual(reasons, ["Need review after target-limit fault", "Human review still pending"])
        self.assertEqual(sum(event["type"] == "review_resumed" for event in events), 2)
        self.assertFalse((package / "score.json").exists())

    def test_review_transitions_preserve_healthy_at_target_hold_without_actuator_calls(self):
        payload = self.stopped_review_payload()
        package = Path(self.orchestrator.current["packagePath"])
        arms = self.orchestrator.arm_controller
        held = {"available": True, "homing": False, "holding": True,
                "holdingAtTarget": True, "holdingError": None,
                "holdingTarget": {"left": [.1] * 6 + [.001], "right": [.2] * 6 + [.002]}}
        motion_before = json.loads(json.dumps(self.orchestrator.motion))
        with patch.object(arms, "status", return_value=held), \
                patch.object(arms, "release_hold", side_effect=AssertionError("review must not release hold")) as release, \
                patch.object(arms, "home", side_effect=AssertionError("review must not home")) as home, \
                patch.object(arms, "hold", side_effect=AssertionError("review must not publish hold")) as hold, \
                patch.object(arms, "capture_home", side_effect=AssertionError("review must not capture targets")) as capture:
            deferred = self.orchestrator.defer_review(payload)
            self.assertIsNone(deferred["current"])
            self.assertTrue(deferred["motion"]["controller"]["holding"])
            resumed = self.orchestrator.resume_review(package.name, payload)
            self.assertEqual(resumed["current"]["status"], "stopped")
            self.assertTrue(resumed["motion"]["controller"]["holdingAtTarget"])
            self.assertEqual(resumed["motion"]["controller"]["holdingTarget"], held["holdingTarget"])
            for method in (release, home, hold, capture):
                method.assert_not_called()
        self.assertEqual(self.orchestrator.motion, motion_before)
        self.assertFalse((package / "score.json").exists())

    def test_review_transitions_reject_unhealthy_moving_or_unknown_hold(self):
        payload = self.stopped_review_payload()
        package = Path(self.orchestrator.current["packagePath"])
        healthy = {"available": True, "homing": False, "holding": True,
                   "holdingAtTarget": True, "holdingError": None}
        changes = [{"available": False}, {"available": None}, {"holdingAtTarget": False},
                   {"holdingAtTarget": None}, {"holdingError": "driver feedback fault"},
                   {"homing": True}, {"homing": None}, {"holding": None}]
        bad_statuses = [{**healthy, **change} for change in changes]
        bad_statuses.extend({key: value for key, value in healthy.items() if key != missing}
                            for missing in ("available", "homing", "holding", "holdingAtTarget", "holdingError"))
        for transition in ("defer", "resume"):
            originals = {name: (package / name).read_bytes() for name in ("manifest.json", "events.jsonl")}
            for state in bad_statuses:
                with self.subTest(transition=transition, state=state), \
                        patch.object(self.orchestrator.arm_controller, "status", return_value=state), \
                        self.assertRaises(EvalError) as caught:
                    if transition == "defer":
                        self.orchestrator.defer_review(payload)
                    else:
                        self.orchestrator.resume_review(package.name, payload)
                self.assertEqual(caught.exception.code, "arm_motion_busy")
            for name, content in originals.items():
                self.assertEqual((package / name).read_bytes(), content)
            if transition == "defer":
                with patch.object(self.orchestrator.arm_controller, "status", return_value=healthy):
                    self.orchestrator.defer_review(payload)

    def make_unstarted_setup_failure(self):
        arms = self.enable_arm_motion()
        arms.home_failure = True
        with self.assertRaises(EvalError):
            self.orchestrator.start_rollout(self.start_payload())
        self.assertEqual(self.orchestrator.current["status"], "setup_failed")
        self.assertEqual(self.orchestrator.dcs.start_count, 0)
        return {"sessionId": self.orchestrator.current["id"], "reason": "setup_failed_before_execution"}

    def test_close_unstarted_archives_exact_failure_evidence_without_scores(self):
        payload = self.make_unstarted_setup_failure()
        package = Path(self.orchestrator.current["packagePath"])
        original_manifest = (package / "manifest.json").read_bytes()
        original_events = (package / "events.jsonl").read_bytes()
        from app import create_app
        with patch("app.EvalOrchestrator", return_value=self.orchestrator):
            app = create_app(self.store.path)
        web = app.test_client()
        self.assertEqual(web.post("/api/rollouts/close-unstarted", json=payload).status_code, 403)
        response = web.post("/api/rollouts/close-unstarted", json=payload,
                            headers={"X-Eval-Token": app.extensions["eval_action_token"]})
        self.assertEqual(response.status_code, 200, response.get_json())
        index = response.get_json()["packageIndex"]
        manifest = json.loads((package / "manifest.json").read_text())
        self.assertFalse(index["complete"])
        self.assertFalse(index["checks"]["clientStarted"])
        self.assertFalse(index["checks"]["recordingPresent"])
        self.assertFalse(index["checks"]["scorePresent"])
        self.assertEqual(manifest["status"], "finalized")
        self.assertEqual(manifest["scoreStatus"], "not_applicable")
        self.assertEqual(manifest["disposition"]["kind"], "unstarted_setup_failure")
        self.assertTrue(manifest["disposition"]["excludedFromEvaluation"])
        self.assertTrue(manifest["setupError"])
        self.assertEqual((package / "manifest.before_unstarted_close.json").read_bytes(), original_manifest)
        self.assertEqual((package / "events.before_unstarted_close.jsonl").read_bytes(), original_events)
        self.assertTrue((package / "events.jsonl").read_bytes().startswith(original_events))
        self.assertFalse((package / "score.json").exists())
        for item in index["files"]:
            self.assertEqual(item["sha256"], hashlib.sha256((package / item["path"]).read_bytes()).hexdigest())
        self.assertEqual(self.orchestrator.dcs.start_count, 0)
        recovered = EvalOrchestrator(self.store, self.tasks, self.orchestrator.layouts, self.orchestrator.ros)
        self.assertIsNone(recovered.current)
        # Excluding a failed setup must not silently clear its motion latch.
        self.assertTrue(recovered.motion["emergencyStopLatched"])

    def test_close_unstarted_rejects_any_execution_record_or_non_setup_state(self):
        payload = self.make_unstarted_setup_failure()
        session = self.orchestrator.current
        manifest = session["manifest"]
        client, recording = manifest["client"], manifest["recording"]
        package = Path(session["packagePath"])
        before = {name: (package / name).read_bytes() for name in ("manifest.json", "events.jsonl")}
        for target, key, value in (
                (client, "started", True), (client, "started", None),
                (client, "launchAttemptCount", 1), (client, "startedCount", 1),
                (client, "invocationCount", 1), (client, "command", ["client"]),
                (client, "startedAt", "earlier"), (client, "process", {"pid": 123}),
                (recording, "started", True), (recording, "started", None),
                (recording, "startedAt", "earlier"), (recording, "response", {"success": True}),
                (session, "recordingStarted", True), (session, "recordingCaptured", True),
                (session, "recordingSaved", True), (manifest, "score", {"objective": {}})):
            with self.subTest(key=key, value=value), patch.dict(target, {key: value}):
                with self.assertRaises(EvalError) as caught:
                    self.orchestrator.close_unstarted(payload)
                self.assertEqual(caught.exception.code, "evaluation_already_started")
        for status in ("running", "stopping", "stopped", "client_failed", "scored", "stop_failed"):
            with self.subTest(status=status), patch.dict(session, {"status": status}):
                with self.assertRaises(EvalError) as caught:
                    self.orchestrator.close_unstarted(payload)
                self.assertEqual(caught.exception.code, "not_unstarted_setup_failure")
        for name in ("score.json", "client.log", "raw/empty.bag", "raw/leftover.mcap", "leftover.bag.active"):
            path = package / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"")
            try:
                with self.assertRaises(EvalError) as caught:
                    self.orchestrator.close_unstarted(payload)
                self.assertEqual(caught.exception.code, "collection_active" if name.endswith(".active") else "evaluation_already_started")
            finally:
                path.unlink()
        for name, content in before.items():
            self.assertEqual((package / name).read_bytes(), content)
        self.assertFalse((package / "manifest.before_unstarted_close.json").exists())

    def test_close_unstarted_rejects_busy_stale_and_active_recorder_without_writes(self):
        payload = self.make_unstarted_setup_failure()
        package = Path(self.orchestrator.current["packagePath"])
        original = (package / "manifest.json").read_bytes()
        for change, code in (({"sessionId": "stale"}, "session_changed"),
                             ({"reason": ""}, "unstarted_close_reason_required")):
            with self.assertRaises(EvalError) as caught:
                self.orchestrator.close_unstarted({**payload, **change})
            self.assertEqual(caught.exception.code, code)
        with patch.object(self.orchestrator.client, "status", return_value={"running": True}):
            with self.assertRaises(EvalError) as caught:
                self.orchestrator.close_unstarted(payload)
            self.assertEqual(caught.exception.code, "rollout_running")
        for lock, code in ((self.orchestrator.start_lock, "server_operation_in_progress"),
                           (self.orchestrator.session_operation_lock, "session_operation_in_progress"),
                           (self.orchestrator.motion_lock, "rollout_running"),
                           (self.orchestrator.software_stop_lock, "rollout_running")):
            lock.acquire()
            try:
                with self.assertRaises(EvalError) as caught:
                    self.orchestrator.close_unstarted(payload)
                self.assertEqual(caught.exception.code, code)
            finally:
                lock.release()
        for status, code in (({"is_collecting": True}, "collection_active"),
                             ({"is_collecting": False, "is_converting": True}, "mcap_conversion_active"),
                             ({"is_collecting": False, "mcap_queue": {"queue_size": 1}}, "mcap_conversion_active"),
                             ({}, "collection_state_unknown")):
            with patch.object(self.orchestrator.dcs, "status", return_value=status):
                with self.assertRaises(EvalError) as caught:
                    self.orchestrator.close_unstarted(payload)
                self.assertEqual(caught.exception.code, code)
        self.assertEqual((package / "manifest.json").read_bytes(), original)
        self.assertFalse((package / "manifest.before_unstarted_close.json").exists())

    def test_close_dry_run_rejects_real_running_or_busy_sessions_without_changes(self):
        self.store.save({"client": {"arguments": ["--dry-run"]}})
        self.orchestrator.start_rollout(self.start_payload())
        self.assertEqual(self.wait_for_stop(), "stopped")
        session = self.orchestrator.current
        package = Path(session["packagePath"])
        original = (package / "manifest.json").read_bytes()
        payload = {"sessionId": session["id"], "reason": "switch_to_real_execution"}
        for change, code in (({"sessionId": "stale"}, "session_changed"),
                             ({"reason": ""}, "dry_run_close_reason_required")):
            with self.assertRaises(EvalError) as caught:
                self.orchestrator.close_dry_run({**payload, **change})
            self.assertEqual(caught.exception.code, code)
        session["status"] = "running"
        with self.assertRaises(EvalError) as caught:
            self.orchestrator.close_dry_run(payload)
        self.assertEqual(caught.exception.code, "dry_run_not_stopped")
        session["status"] = "stopped"
        command = session["manifest"]["client"]["command"]
        session["manifest"]["client"]["command"] = ["custom-client", "--execute-actions"]
        with self.assertRaises(EvalError) as caught:
            self.orchestrator.close_dry_run(payload)
        self.assertEqual(caught.exception.code, "not_dry_run")
        session["manifest"]["client"]["command"] = command
        with patch.object(self.orchestrator.client, "status", return_value={"running": True}):
            with self.assertRaises(EvalError) as caught:
                self.orchestrator.close_dry_run(payload)
        self.assertEqual(caught.exception.code, "rollout_running")
        for busy, code in (({"is_collecting": True}, "collection_active"),
                           ({"is_converting": True}, "mcap_conversion_active"),
                           ({"mcap_queue": {"queue_size": 1}}, "mcap_conversion_active")):
            with patch.object(self.orchestrator.dcs, "status", return_value=busy):
                with self.assertRaises(EvalError) as caught:
                    self.orchestrator.close_dry_run(payload)
            self.assertEqual(caught.exception.code, code)
        self.assertEqual((package / "manifest.json").read_bytes(), original)
        self.assertFalse((package / "manifest.before_dry_run_close.json").exists())

        # A failed diagnostic process may also be closed, without hiding failure.
        session["status"] = "client_failed"
        session["manifest"]["status"] = "client_failed"
        self.orchestrator.close_dry_run(payload)
        self.assertEqual(session["status"], "finalized")
        self.assertFalse((package / "score.json").exists())

    def test_execution_mode_classifies_implicit_agilex_dry_run_and_unknown_custom(self):
        agilex = [sys.executable, str(TOOL_DIR.parent / "agilex_eval_client" / "run.py")]
        custom = [sys.executable, "/custom/client.py"]
        for command, expected in (
            (agilex, True),
            ([sys.executable, "tools/agilex_eval_client/run.py"], True),
            (agilex + ["--dry-run"], True),
            (agilex + ["--execute-actions"], False),
            (custom, None),
            (custom + ["--dry-run"], True),
            (custom + ["--execute-actions"], False),
            (None, None),
            ([], None),
        ):
            with self.subTest(command=command):
                self.orchestrator.current = {"manifest": {"client": {"command": command}}}
                self.assertIs(self.orchestrator.current_status()["current"]["clientDryRun"], expected)

    def test_nonzero_client_exit_still_stops_and_saves_recording(self):
        self.client_script.write_text(
            "import sys\nprint('failed client', flush=True)\nsys.exit(7)\n",
            encoding="utf-8",
        )
        self.orchestrator.start_rollout(self.start_payload())
        self.assertEqual(self.wait_for_stop(), "client_failed")
        status = self.orchestrator.current_status()["current"]
        self.assertTrue(status["recordingSaved"])
        self.assertEqual(self.orchestrator.dcs.stop_count, 1)
        self.assertEqual(
            self.orchestrator.current["manifest"]["client"]["returncode"], 7
        )

    def test_recording_owner_mismatch_is_not_reported_as_saved(self):
        package = self.root / "expected-package"
        package.mkdir()
        self.orchestrator.dcs.collecting = True
        self.orchestrator.dcs.current_path = self.root / "some-other-recording"
        result = self.orchestrator._stop_owned_recording(package)
        self.assertFalse(result["success"])
        self.assertTrue(result["ownerMismatch"])
        self.assertFalse(self.orchestrator._recording_stop_saved(result))

    def test_client_monitor_error_still_stops_owned_client_and_recording(self):
        def broken_wait():
            raise RuntimeError("simulated monitor failure")

        self.orchestrator.client.wait = broken_wait
        self.orchestrator.start_rollout(self.start_payload())
        self.assertEqual(self.wait_for_stop(), "client_failed")
        self.assertFalse(self.orchestrator.client.status()["running"])
        self.assertEqual(self.orchestrator.dcs.stop_count, 1)
        warnings = self.orchestrator.current["manifest"]["warnings"]
        self.assertTrue(
            any("simulated monitor failure" in warning for warning in warnings)
        )

    def test_wait_cleans_up_remaining_owned_child_process_group(self):
        script = self.root / "parent_with_child.py"
        script.write_text(
            "import subprocess\n"
            "subprocess.Popen(['/bin/sleep', '30'])\n"
            "print('parent exiting', flush=True)\n",
            encoding="utf-8",
        )
        managed = ManagedProcess("test client")
        managed.start(
            [sys.executable, str(script)],
            self.root / "managed.log",
            cwd=self.root,
            env=os.environ.copy(),
        )
        self.assertEqual(managed.wait(child_grace_sec=0.1), 0)
        self.assertFalse(managed.status()["running"])


if __name__ == "__main__":
    unittest.main()
