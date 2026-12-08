import copy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from pyrualean_full.decision_replay.campaign_cold import assess_A0
from pyrualean_full.decision_replay.legacy.replay_legacy_state_v1 import (
    FAMILY,
    initialize,
    local_success,
    read,
    reference,
    score_from_native_source,
    window_endpoint,
)


class NativeLegacyProgressTests(unittest.TestCase):
    def test_administrative_close_cannot_override_frozen_window(self):
        before = dict(success_flag=True, end_flag=False, native_rule_report=dict(success=False))
        after = dict(success_flag=False, end_flag=True, native_rule_report=dict(success=False, failure=True))
        clock = dict(native_client_actions=[28], raw_sim_tick=400)
        rows = [
            dict(event="after_native_end_check", state=before, clock=clock),
            dict(event="after_native_end_check", state=after, clock=clock),
        ]
        result = dict(mode="agent", decision=dict(simulator_state=dict(native_now=before, clock=clock)))
        events = [
            dict(
                kind="program_ended_conditions_unmet",
                unix=2,
                source="_judge_as_it_stands before its existing False assignment",
            )
        ]
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "runtime").mkdir()
            (root / "runtime/pilot_branch_v1.py").write_text(
                "decision['simulator_state']=json.loads((out/'agent_state.json').read_text())\n"
                "host.make_backend(toolkit).conclude()\n(out/'branch_result.json').write_text('record')\n"
            )
            observed, proof = window_endpoint(rows, result, events, root / "execution")
            self.assertEqual(observed, before)
            self.assertEqual(proof["controls_after_window"], 0)
            modified = copy.deepcopy(rows)
            modified[-1]["clock"] = dict(modified[-1]["clock"], raw_sim_tick=410)
            with self.assertRaisesRegex(AssertionError, "Physical work after window"):
                window_endpoint(modified, result, events, root / "execution")

    def test_wait_and_partial_no_progress_are_not_native_failure(self):
        protocol = dict(family=FAMILY, A0_outcome_if_no_progress="infeasible")
        score = dict(local_success=False, native_report=dict(irreversible_failure=None))
        self.assertEqual(assess_A0(protocol, score, dict(calls=[]))["label"], "undetermined")
        moving = dict(calls=[dict(method="move_to")])
        self.assertEqual(assess_A0(protocol, score, moving)["label"], "infeasible")
        protocol["A0_outcome_if_no_progress"] = "undetermined"
        self.assertEqual(assess_A0(protocol, score, moving)["label"], "undetermined")
        score["native_report"]["irreversible_failure"] = "native_success_flag_false"
        self.assertEqual(assess_A0(protocol, score, moving)["label"], "infeasible")

    def test_frozen_native_score_gate_and_failure_override(self):
        source = Path(__file__).resolve().parents[3] / "simulator/env/reward_manager/reward_manager.py"
        protocol = dict(
            native_modules={"env.reward_manager.reward_manager": reference(source)},
            score_meta=dict(mode="transition", gradient=[10, 30, 100]),
            final_score_meta=dict(mode=None, gradient=[]),
            anchor_progress=dict(completed_check_stages=0),
            anchor_native_score_value=10,
        )
        state = dict(
            score=dict(completed_count=3, achieved=[]),
            final_score=dict(completed_count=0, achieved=[]),
            derived_reward=0.0,
            completed_check_stages=0,
            success_flag=True,
        )
        self.assertEqual(score_from_native_source(state, protocol), 30)
        state["native_score_value"] = 30
        self.assertTrue(local_success(state, protocol))
        state["success_flag"] = False
        self.assertFalse(local_success(state, protocol))
        state.update(success_flag=True, derived_reward=1.0)
        self.assertEqual(score_from_native_source(state, protocol), 100)

    def test_missing_physics_cannot_be_reclassified_as_runtime_reference(self):
        robot = SimpleNamespace(robot_list=[object()])
        env = SimpleNamespace(
            task_name="build_tower",
            robot_manager=robot,
            reward_manager=SimpleNamespace(func_parser=SimpleNamespace(robot_manager=robot)),
        )
        missing = dict(part="object", name="cloth", error="missing particle positions")
        protocol = dict(family=FAMILY, task="build_tower", native_modules={})
        with TemporaryDirectory() as temp:
            with self.assertRaisesRegex(AssertionError, "Unresolved scientific snapshot state"):
                initialize(env, temp, dict(failures=[copy.deepcopy(missing)]), protocol)
            proof = read(Path(temp) / "legacy_reference_reconstruction.json")
            self.assertEqual(proof["unresolved_capture_failures"], [missing])
            self.assertEqual(proof["resolved_runtime_reference_failures"], [])


if __name__ == "__main__":
    unittest.main()
