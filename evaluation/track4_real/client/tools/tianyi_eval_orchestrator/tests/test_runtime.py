import json
import tempfile
import unittest
from pathlib import Path

import yaml

from tools.songling_eval_orchestrator.core import EvalError
from tools.tianyi_eval_orchestrator.app import create_app, default_config
from tools.tianyi_eval_orchestrator.runtime import Ros2BagCollectionServer


class TianyiRuntimeTest(unittest.TestCase):
    def test_web_factory_uses_tianyi_identity_and_layout_port(self):
        with tempfile.TemporaryDirectory() as temp:
            app = create_app(Path(temp) / "config.json", start_ros=False)
            client = app.test_client()
            page = client.get("/")
            self.assertEqual(page.status_code, 200)
            html = page.get_data(as_text=True)
            self.assertIn("Tianyi 2.5 Evaluation Console", html)
            self.assertIn('data-layout-port="5053"', html)
            self.assertIn("ROS2 基础服务由机器人系统管理", html)
            self.assertIn("tianyiActionContractVerified", html)
            health = client.get("/health").get_json()
            self.assertEqual(health["tool"], "tianyi_eval_orchestrator")
            self.assertEqual(health["robot"], "tianyi")
            orchestrator = app.extensions["eval_orchestrator"]
            store = app.extensions["eval_config"]
            config = store.get()
            with self.assertRaises(EvalError) as context:
                orchestrator._validate_client_config(config)
            self.assertIn("Tianyi", str(context.exception))
            with self.assertRaises(EvalError):
                store.save(
                    {
                        "tianyiRecording": {
                            "actionContractVerified": True,
                            "actionTopics": [],
                        }
                    }
                )

    def test_default_profile_records_all_without_guessing_action_topics(self):
        config = default_config()
        profile = yaml.safe_load(
            Path(config["collectionServer"]["recordingConfig"]).read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(len(profile["topics"]["image"]), 3)
        self.assertTrue(profile["record_all_topics"])
        self.assertEqual(len(profile["required_topics"]), 6)
        topics = [
            topic
            for group in profile["topics"].values()
            for topic in group
        ]
        self.assertFalse(any(topic.startswith("/puppet/") for topic in topics))
        self.assertFalse(any(topic.startswith("/master/") for topic in topics))
        self.assertEqual(config["robotTopics"]["leftJoint"], "")
        self.assertEqual(config["robotTopics"]["rightJoint"], "")
        self.assertFalse(config["tianyiRecording"]["actionContractVerified"])
        self.assertEqual(config["tianyiRecording"]["actionTopics"], [])
        self.assertFalse(config["safety"]["requireJointTopics"])

    def test_runtime_profile_keeps_required_camera_topics_in_sync(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            app = create_app(root / "config.json", start_ros=False)
            orchestrator = app.extensions["eval_orchestrator"]
            config = app.extensions["eval_config"].get()
            original = config["cameras"]["front"]
            config["cameras"]["front"] = "/custom/head/compressed"
            package = root / "package"
            package.mkdir()
            output = orchestrator._write_recording_config(package, config)
            profile = yaml.safe_load(output.read_text(encoding="utf-8"))
            self.assertIn("/custom/head/compressed", profile["topics"]["image"])
            self.assertIn("/custom/head/compressed", profile["required_topics"])
            self.assertNotIn(original, profile["required_topics"])

    def test_owned_ros2_bag_starts_once_and_validates_on_stop(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fake_ros2 = root / "fake_ros2"
            fake_ros2.write_text(
                """#!/usr/bin/env python3
import json
import signal
import sys
import time
from pathlib import Path

args = sys.argv[1:]
output = Path(args[args.index("--output") + 1])
output.mkdir(parents=True)

def stop(_signum, _frame):
    (output / "episode_0.mcap").write_bytes(b"mcap-evidence")
    (output / "metadata.yaml").write_text('''rosbag2_bagfile_information:
  topics_with_message_count:
    - topic_metadata: {name: /camera/a}
    - topic_metadata: {name: /camera/b}
    - topic_metadata: {name: /camera/c}
    - topic_metadata: {name: /robot/action}
''')
    sys.exit(0)

signal.signal(signal.SIGINT, stop)
signal.signal(signal.SIGTERM, stop)
(output / "command.json").write_text(json.dumps(args))
while True:
    time.sleep(0.05)
""",
                encoding="utf-8",
            )
            fake_ros2.chmod(0o755)
            profile = root / "profile.yaml"
            profile.write_text(
                yaml.safe_dump(
                    {
                        "record_all_topics": True,
                        "required_topics": [
                            "/camera/a",
                            "/camera/b",
                            "/camera/c",
                        ],
                        "topics": {
                            "image": ["/camera/a", "/camera/b", "/camera/c"],
                            "joint": [],
                        }
                    }
                ),
                encoding="utf-8",
            )
            package = root / "package"
            package.mkdir()
            runtime_config = {
                "collectionServer": {"recordingConfig": str(profile)},
                "tianyiRecording": {
                    "recordAllTopics": True,
                    "actionContractVerified": True,
                    "actionTopics": ["/robot/action"],
                },
            }
            recorder = Ros2BagCollectionServer(
                runtime_config,
                ros2_executable=str(fake_ros2),
                stop_timeout_sec=5.0,
            )

            started = recorder.start_recording(package, runtime_config)
            self.assertTrue(started["success"])
            self.assertTrue(started["recordAllTopics"])
            self.assertEqual(len(started["configuredTopics"]), 3)
            self.assertIn("/robot/action", started["requiredTopics"])
            self.assertTrue(Path(started["bag_path"]).is_file())
            self.assertTrue(recorder.status()["is_collecting"])
            with self.assertRaises(RuntimeError):
                recorder.start_recording(package, runtime_config)

            stopped = recorder.stop_recording()
            self.assertTrue(stopped["success"])
            self.assertTrue(stopped["validation_passed"])
            self.assertTrue(stopped["camera_evidence_validated"])
            self.assertTrue(stopped["action_evidence_verified"])
            self.assertEqual(stopped["missing_required_topics"], [])
            self.assertEqual(len(stopped["mcap_files"]), 1)
            command = json.loads(
                (package / "raw" / "ros2_bag" / "command.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertIn("--all", command)
            self.assertNotIn("/camera/a", command)
            self.assertFalse(recorder.status()["is_collecting"])
            self.assertFalse(Path(started["bag_path"]).exists())

    def test_unverified_action_contract_cannot_produce_complete_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            metadata = root / "metadata.yaml"
            metadata.write_text(
                """rosbag2_bagfile_information:
  topics_with_message_count:
    - topic_metadata: {name: /camera/a}
""",
                encoding="utf-8",
            )
            self.assertEqual(
                Ros2BagCollectionServer._metadata_topics(metadata),
                ["/camera/a"],
            )
            config = default_config()
            evidence = Ros2BagCollectionServer._evidence_status(
                ["/camera/a"],
                ["/camera/a"],
                config["tianyiRecording"]["actionTopics"],
                config["tianyiRecording"]["actionContractVerified"],
            )
            self.assertTrue(evidence["camera_evidence_validated"])
            self.assertFalse(evidence["action_evidence_verified"])


if __name__ == "__main__":
    unittest.main()
