"""Scope and transcript regressions discovered by actual observation-only decisions."""

from pathlib import Path
import tempfile
import unittest

from pyrualean_full.decision_replay.binding import wire
from pyrualean_full.decision_replay.campaign_continuation import prepare_followup
from pyrualean_full.decision_replay.common import file_ref, read, write
from pyrualean_full.decision_replay.legacy.replay_continuation_v1 import unresolved_globals


class ContinuationTests(unittest.TestCase):
    def test_function_parameters_are_not_missing_source_bindings(self):
        code = "def crop_scale(img, s=3):\n    return np.array(img) * s\nz=crop_scale(a)"
        self.assertEqual(unresolved_globals(code, ["img", "s", "a"], ["a", "np"]), set())
        self.assertEqual(unresolved_globals("print(old_state)", ["old_state"], []), {"old_state"})
        self.assertEqual(unresolved_globals("o=robo.locate('x')\nprint(o)", ["o"], ["robo"]), set())

    def test_native_observation_appends_without_changing_frozen_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            execution = stage / "continuation_001/execution"
            execution.mkdir(parents=True)
            write(stage / "continuation_001/submission.json", {"job_id": "owned-recovery"})
            image = execution / "actual.png"
            image.write_bytes(b"actual native bytes")
            original = {
                "model": "deepseek-flash",
                "messages": [{"role": "user", "content": "frozen history"}],
                "temperature": 0,
            }
            write(stage / "request/prepared_request.json", original)
            mailbox = execution / "continuation/round_02"
            response = {
                "role": "assistant",
                "content": "",
                "tool_calls": [],
                "reasoning_content": "actual provider field",
            }
            write(stage / "response.json", {"status": 200, "response": {"choices": [{"message": response}]}})
            write(
                mailbox / "outbox.json",
                {
                    "next_round": 2,
                    "persistent_native_toolkit": True,
                    "actions_executed": 0,
                    "responses": [file_ref(stage / "response.json")],
                    "messages": [
                        {"role": "assistant", "content": ""},
                        {"role": "user", "content": [{"type": "image_ref", "image_ref": str(image)}]},
                    ],
                },
            )
            prepare_followup(stage, mailbox)
            body = read(mailbox / "request/prepared_request.json")
            self.assertEqual(body["messages"][:1], original["messages"])
            self.assertEqual(body["temperature"], 0)
            self.assertEqual(body["messages"][1]["reasoning_content"], "actual provider field")
            self.assertEqual(wire(body)["messages"][-1]["content"][0]["type"], "image_url")
            prepare_followup(stage, mailbox)  # Resuming preparation must be idempotent.


if __name__ == "__main__":
    unittest.main()
