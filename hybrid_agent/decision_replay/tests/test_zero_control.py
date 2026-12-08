"""Zero physical controls are measurable only after complete, bounded execution."""

import copy
from pathlib import Path
import tempfile
import unittest

from pyrualean_full.decision_replay.common import ReplayError, file_ref, write
from pyrualean_full.decision_replay.zero_control import validate


class ZeroControlTests(unittest.TestCase):
    def setup_branch(self, root, rounds=1, stop="no_tool_calls", finish="length"):
        refs, tools = [], []
        for i in range(rounds):
            calls = [] if stop == "no_tool_calls" else [{"id": str(i)}]
            path = root / f"response_{i}.json"
            write(
                path,
                dict(status=200, response=dict(choices=[dict(finish_reason=finish, message=dict(tool_calls=calls))])),
            )
            refs.append(file_ref(path))
            tools.extend(dict(call_id=x["id"], result={}) for x in calls)
        state = dict(
            actions_executed=0,
            native_before=dict(task_tick=12),
            native_now=dict(task_tick=12),
            clock=dict(native_client_actions=[3]),
        )
        result = dict(
            status="completed",
            mode="agent",
            decision=dict(simulator_state=state, tools=tools, stop_reason=stop, response_rounds=rounds),
        )
        write(root / "continuation_record.json", dict(enabled=True, rounds=rounds, responses=refs, stop_reason=stop))
        write(root / "scoring_observation_tail.json", [])
        write(root / "native_call_ledger.json", [])
        return result, dict(task_tick=12, native_client_actions=[3]), tools

    def test_token_truncation_and_observation_exhaustion_remain_distinct(self):
        for rounds, stop, finish, category in [
            (1, "no_tool_calls", "length", "output_token_budget_exhausted_without_control"),
            (4, "round_budget_exhausted", "tool_calls", "observation_round_budget_exhausted_without_control"),
            (1, "no_tool_calls", "stop", "model_stopped_without_control"),
        ]:
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                args = self.setup_branch(root, rounds, stop, finish)
                self.assertEqual(validate(root, *args)["category"], category)

    def test_state_or_clock_drift_is_not_a_noop(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result, anchor, tools = self.setup_branch(root)
            for field, value in [
                ("actions_executed", 1),
                ("native_now", dict(task_tick=13)),
                ("clock", dict(native_client_actions=[4])),
            ]:
                changed = copy.deepcopy(result)
                changed["decision"]["simulator_state"][field] = value
                with self.assertRaises(ReplayError):
                    validate(root, changed, anchor, tools)

    def test_missing_tool_execution_or_tool_error_cannot_be_scored(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result, anchor, tools = self.setup_branch(root, 4, "round_budget_exhausted", "tool_calls")
            with self.assertRaises(ReplayError):
                validate(root, result, anchor, tools[:-1])
            tools[0]["result"]["error"] = "invalid tool input"
            with self.assertRaises(ReplayError):
                validate(root, result, anchor, tools)

    def test_reviewed_exception_must_match_tool_identity_and_traceback(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result, anchor, tools = self.setup_branch(root, 4, "round_budget_exhausted", "tool_calls")
            tools[0]["result"]["exception"] = "IndexError: outside image"
            for reviewed in ({"1": "IndexError: outside image"}, {"0": "ValueError: unavailable"}):
                with self.assertRaises(ReplayError):
                    validate(root, result, anchor, tools, reviewed_policy_exceptions=reviewed)
            score = validate(root, result, anchor, tools,
                             reviewed_policy_exceptions={"0": "IndexError: outside image"})
            self.assertEqual(score["actual_controls"], 0)
            self.assertEqual(score["actual_tool_calls"], 4)

    def test_short_observation_budget_or_unverified_response_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = self.setup_branch(root, 2, "round_budget_exhausted", "tool_calls")
            with self.assertRaises(ReplayError):
                validate(root, *args)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = self.setup_branch(root)
            with (root / "response_0.json").open("a") as stream:
                stream.write(" ")
            with self.assertRaises(ReplayError):
                validate(root, *args)
