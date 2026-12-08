from types import SimpleNamespace
from copy import deepcopy

import pytest

from agentbench.id24.runtime import ID24RuntimeError
from agentbench.runtime.id24_new7_backend import New7EvaluationReadback, _native_end, BACKEND, validate_rule_capture
from agentbench.runtime.id24_new7 import native_failure_reason, read_new7_outcome
from agentbench.storage import write_new


def native(success=False, failure=None, count=3):
    report = dict(success=success, irreversible_failure=failure)
    return SimpleNamespace(_agentbench_id24_prepared=True, _trial_active=True,
        run_reward=lambda: report, get_score=lambda: [100. if report['success'] else 0.],
        end_flag=[False], success=[success], take_action_cnt=[count], step_lim=10,
        get_obs_batch=lambda **kw: None)


def test_new7_ongoing_false_is_not_a_native_failure():
    env = native()
    adapter = New7EvaluationReadback(env)
    assert adapter.step([0])["success"] is False
    assert _native_end(env) is False
    assert env.end_flag == [False]
    assert not hasattr(adapter, 'check_list') and not hasattr(adapter, 'func_parser')
    with pytest.raises(ID24RuntimeError, match='baseline'):
        adapter.init_state()


@pytest.mark.parametrize('success,failure,count,expected', [
    (True, None, 3, True), (False, "laptop_base_moved", 3, True), (False, None, 10, True),
    (False, None, 9, False),
])
def test_new7_terminal_uses_only_native_result_and_original_limit(success, failure, count, expected):
    env = native(success, failure, count)
    before = deepcopy(env.run_reward())
    assert _native_end(env) is expected
    assert env.success == [success]
    assert env.run_reward() == before


@pytest.mark.parametrize('reason', [None, 'laptop_base_moved'])
def test_native_null_or_reason_is_preserved_in_outcome_and_capture(tmp_path, reason):
    task = 'clear_keyboard_then_close_laptop'
    # This is the actual source report shape captured at native tick zero.
    report = dict(colors=None, cue_emitted=False, events=[], irreversible_failure=reason,
                  success=False, task_id=task, time=0.)
    before = deepcopy(report)
    env = native(failure=reason)
    env.run_reward = lambda: report
    outcome = read_new7_outcome(env)
    assert outcome['native_report'] == before and report == before
    assert outcome['process_score'] is None and outcome['native_score'] == 0.
    write_new(tmp_path/'private/native_case.json', dict(source='unibench_id24', task_name=task,
              id24_runtime=dict(binding=dict(execution_lock=dict(measured_provider='live')))))
    state = dict(native_evaluator=BACKEND, task_name=task, native_physics_tick=0,
                 native_partial_score=None, report=report, native_score=0., measured_provider='live')
    frame = dict(native_step_id=0, task_name=task, reward_state=state)
    assert validate_rule_capture(dict(native_evaluator=BACKEND), frame, tmp_path)
    assert report == before


@pytest.mark.parametrize('reason', [False, True, '', '   ', 0, 1, [], {}])
def test_invalid_native_failure_types_are_not_coerced_to_terminal(reason):
    with pytest.raises(ID24RuntimeError, match='native_failure_reason_invalid'):
        native_failure_reason(dict(irreversible_failure=reason))
    with pytest.raises(ID24RuntimeError, match='native_failure_reason_invalid'):
        _native_end(native(failure=reason))


def test_missing_failure_field_and_contradictory_native_success_rejected():
    with pytest.raises(ID24RuntimeError, match='native_failure_reason_missing'):
        native_failure_reason(dict(success=False))
    with pytest.raises(ID24RuntimeError, match='native_success_failure_inconsistent'):
        read_new7_outcome(native(success=True, failure='laptop_base_moved'))


def test_online_rule_archive_cannot_impersonate_legacy_or_hide_missing_report(tmp_path):
    task = 'hold_button_until_cue'
    write_new(tmp_path/'private/native_case.json', dict(source='unibench_id24', task_name=task,
              id24_runtime=dict(binding=dict(execution_lock=dict(measured_provider='live')))))
    contract = dict(native_evaluator=BACKEND)
    state = dict(native_evaluator=BACKEND, task_name=task, native_physics_tick=0,
                 native_partial_score=None, report=dict(success=False, irreversible_failure=None),
                 native_score=0., measured_provider='live')
    frame = dict(native_step_id=0, task_name=task, reward_state=state)
    assert validate_rule_capture(contract, frame, tmp_path)
    state['check_list'] = [[]]
    with pytest.raises(ID24RuntimeError, match='report_invalid'):
        validate_rule_capture(contract, frame, tmp_path)
    state.pop('check_list')
    state['native_score'] = 100.
    with pytest.raises(ID24RuntimeError, match='report_invalid'):
        validate_rule_capture(contract, frame, tmp_path)


def test_owned_provider_flushes_once_after_stopping_rule_updates(tmp_path):
    from agentbench.runtime.id24_new7_backend import close_new7_provider
    from agentbench.storage import read_json

    calls = []
    env = SimpleNamespace(_trial_active=True)
    def end():
        calls.append('end_trial')
        env._trial_active = False
        return {'success': False, 'irreversible_failure': None}
    env.end_new7_trial = end
    provider = SimpleNamespace(close=lambda: calls.append('flush_provider'))
    state = {'provider': provider}
    assert close_new7_provider(env, state, tmp_path) == []
    assert close_new7_provider(env, state, tmp_path) == []
    assert calls == ['end_trial', 'flush_provider']
    receipt = read_json(tmp_path/'provider_cleanup.json')
    assert receipt['provider_closed'] and receipt['physical_steps_added'] == 0


def test_provider_close_failure_still_flushes_independent_sensor_handles(tmp_path):
    from agentbench.runtime.id24_new7_backend import close_new7_provider

    calls = []
    def broken_close():
        raise RuntimeError('sensor close failed')
    provider = SimpleNamespace(close=broken_close,
        particles=SimpleNamespace(close=lambda: calls.append('particles')),
        stream=SimpleNamespace(close=lambda: calls.append('stream')))
    state = {'provider': provider}
    errors = close_new7_provider(SimpleNamespace(_trial_active=False), state, tmp_path)
    assert len(errors) == 1 and calls == ['particles', 'stream']
    assert state['provider_closed'] is False
