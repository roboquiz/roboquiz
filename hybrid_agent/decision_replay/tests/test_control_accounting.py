"""Native terminal controls may be absent from the last cached client reply."""

import unittest

from pyrualean_full.decision_replay.common import ReplayError
from pyrualean_full.decision_replay.control_accounting import account_tail


class ControlAccountingTests(unittest.TestCase):
    def test_native_terminal_tail_preserves_actual_policy_count(self):
        tail = [dict(before=18 + i, after=19 + i) for i in range(12)] + [dict(before=30, after=30)]
        state = dict(
            actions_executed=31,
            clock=dict(native_client_actions=[31]),
            native_now=dict(native_rule_report=dict(success=True, irreversible_failure=None)),
        )
        result = account_tail(tail, state, 0, [dict(stateful=True, env_steps=18)])
        self.assertEqual((result["model_controls"], result["tail_controls"]), (18, 13))
        state["native_now"]["native_rule_report"]["success"] = False
        with self.assertRaises(ReplayError):
            account_tail(tail, state, 0, [dict(stateful=True, env_steps=18)])

    def test_nonzero_anchor_and_measured_boundary(self):
        state = dict(actions_executed=3, clock=dict(native_client_actions=[64]))
        tail = [dict(before=63, after=64, actual_before=2, actual_after=3)]
        result = account_tail(tail, state, 61, [])
        self.assertEqual((result["model_controls"], result["tail_controls"]), (2, 1))
