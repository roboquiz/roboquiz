"""Offline v14.1 tests: with-based forecast (no free dry run), refusal after forecast, parity, prompt bound, audit.

The fake environment and model are fixtures only, never evidence about the world model.
"""
from __future__ import annotations

import hashlib
import json

import pytest

from pyrualean.arms import ArmToolkit
from pyrualean_forecast.forecast_audit import audit
from pyrualean_forecast.forecast_prompt import MAX_ADDED_CHARS, build
from pyrualean_forecast.native_forecast import NativeForecastToolkit
from pyrualean_forecast.prompt_integration import sections
from pyrualean_forecast.tool import PredictionLimits
from .test_adaptive_duration import StrideFourClient
from .test_native_optional import make
from .test_prompt_integration import native_prompt


def setup(tmp_path, monkeypatch, enabled=True, **kwargs):
    from pyrualean_forecast import tool as module
    monkeypatch.setattr(module, 'export_video', lambda path, *a, **k: path.write_bytes(b'OFFLINE_FIXTURE'))
    env, raw = make(tmp_path, extended=False)
    toolkit = NativeForecastToolkit(raw.robo, arm='cells', workspace=tmp_path/'v14', max_turns=100,
                                    images='on-demand', feedback='pure', prediction_enabled=enabled,
                                    acwm_config={}, client_factory=StrideFourClient, **kwargs)
    return env, toolkit


def cell(toolkit, code):
    return toolkit.execute_tool('python', dict(code=code))


BLOCK = ("with robo.forecast(hold_s=0.4, reason='fixture') as f:\n"
         "    r1 = f.move_to([.2,-.15,.95], arm='right', gripper=robo.OPEN, pitch=90, path='line')\n"
         "    r2 = f.set_gripper('right', robo.CLOSE)\n"
         "    r3 = f.move_to([.2,-.15,.98], arm='right', gripper=robo.CLOSE, path='line')\n")
SYN = ['cam_head_SYNTHETIC_f001', 'cam_left_wrist_SYNTHETIC_f001', 'cam_right_wrist_SYNTHETIC_f001']


def test_disabled_condition_is_native_parity_without_forecast(tmp_path):
    left, raw = make(tmp_path/'raw', extended=False)
    right, ext = setup(tmp_path/'ext', pytest.MonkeyPatch(), enabled=False)
    code = "a=robo.move_to([.2,-.15,.95], arm='right',pitch=90,gripper=-1)\nprint(a.reached)\nb=robo.set_gripper('right',1)\nprint(b.holding)\nrobo.home()"
    a = raw.execute_tool('python', dict(code=code)); b = ext.execute_tool('python', dict(code=code))
    assert {k: v for k, v in a.result.items() if k != 'elapsed_s'} == {k: v for k, v in b.result.items() if k != 'elapsed_s'}
    assert left.actions == right.actions
    assert [x['name'] for x in ext.get_tools_spec()] == ['python', 'finish']
    probe = cell(ext, "print(hasattr(robo,'forecast'), hasattr(robo,'plan'))")
    assert probe.result['stdout'].strip() == 'False False'
    assert ext.calls_used == ext.windows_used == 0


def test_tools_spec_unchanged_when_enabled(tmp_path, monkeypatch):
    _, toolkit = setup(tmp_path, monkeypatch)
    assert [x['name'] for x in toolkit.get_tools_spec()] == ['python', 'finish']


def test_block_calls_return_nothing_and_there_is_no_plan_entry(tmp_path, monkeypatch):
    env, toolkit = setup(tmp_path, monkeypatch)
    r = cell(toolkit, BLOCK + "print(r1, r2, r3)\nprint(hasattr(robo, 'plan'))\nprint(repr(f))\n")
    assert 'exception' not in r.result, r.result
    lines = r.result['stdout'].splitlines()
    assert lines[0] == 'None None None' and lines[1] == 'False'
    assert lines[2].startswith('Forecast(available=True') and "ForecastCall(method='move_to', reached=True" in lines[2] and "ForecastCall(method='set_gripper', reached=True" in lines[2]
    assert 'steps_used=' in lines[2] and "coverage='complete'" in lines[2]
    assert env.step_count == 0 and not env.actions
    assert r.result['images'][-3:] == SYN and len(r.images) == 3


def test_unreachable_call_is_reported_only_after_rendering(tmp_path, monkeypatch):
    env, toolkit = setup(tmp_path, monkeypatch)
    r = cell(toolkit, "with robo.forecast(hold_s=0.2) as f:\n    a = f.move_to([5,5,5], arm='right', pitch=90)\n"
                      "    b = f.move_to([.2,-.15,.95], arm='right', pitch=90, gripper=robo.OPEN)\n    print('inside', a, b)\n"
                      "print(f.available)\nprint(f.calls[0].reached, f.calls[0].ik_error is not None, f.calls[1].reached)\nprint(repr(f))")
    assert 'exception' not in r.result, r.result
    lines = r.result['stdout'].splitlines()
    assert lines[0] == 'inside None None' and lines[1] == 'True' and lines[2] == 'False True True'
    assert 'out of reach' in lines[3] and 'nothing_would_move' in lines[3]
    assert env.step_count == 0 and toolkit.calls_used == 1


@pytest.mark.parametrize('code', ["with robo.forecast() as f:\n    f.move_to([.2,-.15], arm='right')",
                                  "with robo.forecast() as f:\n    f.set_gripper('right', 0)",
                                  "with robo.forecast() as f:\n    f.move_to([.2,-.15,.95], arm='up')",
                                  "with robo.forecast() as f:\n    f.home()",
                                  "with robo.forecast(hold_s=-1) as f:\n    pass",
                                  "with robo.forecast(hold_s=0.4, reason=3) as f:\n    pass"])
def test_malformed_arguments_raise_inside_the_block_without_rendering(tmp_path, monkeypatch, code):
    env, toolkit = setup(tmp_path, monkeypatch)
    r = cell(toolkit, code)
    assert 'ValueError' in r.result['exception'] and env.step_count == 0
    assert toolkit.calls_used == 0 and toolkit.windows_used == 0 and 'images' not in r.result


def test_forecast_attaches_timestamped_synthetic_panels_without_ending_the_cell(tmp_path, monkeypatch):
    env, toolkit = setup(tmp_path, monkeypatch)
    r = cell(toolkit, BLOCK + "print(repr(f))\nrobo.show('cam_head')\nprint('after forecast still running')\nf")
    assert 'exception' not in r.result, r.result
    assert 'after forecast still running' in r.result['stdout']
    assert r.result['value'].startswith('Forecast(available=True')
    names = r.result['images']
    assert names[-3:] == SYN and len(r.images) == len(names) and names[0] != names[-1]
    assert env.step_count == 0 and not env.actions
    assert toolkit.calls_used == 1 and toolkit.windows_used >= 1
    f = json.loads((toolkit.forecast_out/'forecast_001'/'result.json').read_text())
    assert f['available'] and f['no_actions_issued'] and f['synthetic_evidence']
    assert f['actions_s'] > 0 and f['hold_requested_s'] == 0.4 and f['covered_s'] >= f['actions_s']
    assert f['timestamps_s'][0] == 0 and 0 <= f['covered_s'] - f['timestamps_s'][-1] < 0.16
    assert f['model_id'] == 'OFFLINE_STRIDE_FOUR'
    assert [c['method'] for c in f['calls']] == ['move_to', 'set_gripper', 'move_to', 'hold']
    for sha, camera in zip(f['panel_sha256'], ('cam_head', 'cam_left_wrist', 'cam_right_wrist')):
        assert hashlib.sha256((toolkit.forecast_out/'forecast_001'/f'{camera}_panel.png').read_bytes()).hexdigest() == sha
    events = [json.loads(x) for x in (toolkit.forecast_out/'events.jsonl').read_text().splitlines()]
    kinds = [e['type'] for e in events]
    assert 'forecast' in kinds and kinds[-1] == 'native_tool'
    assert events[-1]['forecasts_in_cell'] == ['f001'] and events[-1]['image_names'] == names


def test_hold_only_forecast_and_horizon_truncation(tmp_path, monkeypatch):
    env, toolkit = setup(tmp_path, monkeypatch)
    r = cell(toolkit, "with robo.forecast(hold_s=1.0) as f:\n    pass\nprint(repr(f))")
    assert 'exception' not in r.result and 'available=True' in r.result['stdout'] and 'actions_s=0.0,' in r.result['stdout']
    r = cell(toolkit, BLOCK.replace('hold_s=0.4', 'hold_s=20') + "print(repr(f))")
    assert 'available=True' in r.result['stdout'] and 'truncated=True' in r.result['stdout'] and 'covered_s=7.68' in r.result['stdout'] and 'model_horizon_limit' in json.loads((toolkit.forecast_out / 'forecast_002' / 'result.json').read_text())['limiting_reasons']
    r = cell(toolkit, "with robo.forecast() as f:\n    pass\nprint(repr(f))")
    assert 'available=False' in r.result['stdout'] and 'hold_s > 0' in r.result['stdout']
    assert env.step_count == 0


def test_real_action_inside_the_block_makes_the_anchor_stale(tmp_path, monkeypatch):
    env, toolkit = setup(tmp_path, monkeypatch)
    r = cell(toolkit, "with robo.forecast(hold_s=0.2) as f:\n    f.set_gripper('right', robo.CLOSE)\n"
                      "    robo.move_to([.2,-.15,.95], arm='right', pitch=90, gripper=robo.OPEN)\nprint(repr(f))\n"
                      "with robo.forecast(hold_s=0.2) as g:\n    g.set_gripper('right', robo.CLOSE)\nprint(repr(g))")
    out = r.result['stdout']
    assert 'exception' not in r.result, r.result
    assert env.step_count > 0 and 'available=False' in out and 'moved inside this forecast block' in out
    assert 'available=True' in out and f'anchor_step={env.step_count}' in out


def test_real_action_after_forecast_is_refused_and_the_cell_stops(tmp_path, monkeypatch):
    env, toolkit = setup(tmp_path, monkeypatch)
    r = cell(toolkit, BLOCK + "robo.move_to([.2,-.15,.95], arm='right', gripper=robo.OPEN, pitch=90, path='line')\nprint('UNREACHED')")
    assert 'UNREACHED' not in r.result['stdout'] and env.step_count == 0 and not env.actions
    exc = r.result['exception']
    assert 'ValueError' in exc and 'move_to was NOT executed' in exc and 'next call' in exc and 'stops here' in exc
    assert r.result['images'][-3:] == SYN
    # read-only calls and another forecast stay allowed after a forecast
    r = cell(toolkit, "with robo.forecast(hold_s=0.4) as f:\n    pass\nrobo.show('cam_head')\nprint(type(robo.state()).__name__)\n"
                      "with robo.forecast(hold_s=0.2) as g:\n    g.set_gripper('right', robo.CLOSE)\nprint(repr(g))")
    assert 'exception' not in r.result, r.result
    assert 'Forecast(available=True, error=None' in r.result['stdout'] and 'calls=(ForecastCall(' in r.result['stdout'] and env.step_count == 0
    # boundary: real actions before the forecast run; the first one after it is refused
    r = cell(toolkit, "a = robo.set_gripper('right', robo.CLOSE)\nprint(a.steps_used)\n"
                      "with robo.forecast() as f:\n    f.move_to([.2,-.15,.95], arm='right', gripper=robo.KEEP, path='line')\nrobo.home()\nprint('UNREACHED')")
    assert env.step_count > 0 and 'UNREACHED' not in r.result['stdout'] and 'home was NOT executed' in r.result['exception']
    steps = env.step_count
    r = cell(toolkit, "m = robo.move_to([.2,-.15,.95], arm='right', gripper=robo.KEEP, path='line')\nprint(m.reached)")
    assert 'exception' not in r.result and env.step_count > steps
    report = audit(toolkit.forecast_out.parent)
    assert report['summary']['n_forecasts'] == 4 and report['summary']['n_refused_after_forecast'] == 2
    assert all(not x['executed_in_same_cell'] for x in report['forecasts'])
    first, last = report['forecasts'][0], report['forecasts'][-1]
    assert first['refusals_after'] == 1 and first['refused_methods'] == ['move_to']
    assert last['refusals_after'] == 1 and last['refused_methods'] == ['home']
    assert last['looked_at_before_acting'] and last['executed_at_all'] and last['matching_prefix_controls'] >= 1
    events = [json.loads(x) for x in (toolkit.forecast_out/'events.jsonl').read_text().splitlines()]
    refused = [e for e in events if e['type'] == 'refused_after_forecast']
    assert [e['method'] for e in refused] == ['move_to', 'home'] and all(e['forecast_id'] for e in refused)


def test_failed_forecast_also_blocks_real_actions_in_the_cell(tmp_path, monkeypatch):
    env, toolkit = setup(tmp_path, monkeypatch)
    r = cell(toolkit, "with robo.forecast() as f:\n    pass\nprint(repr(f))\nrobo.set_gripper('right', robo.CLOSE)\nprint('UNREACHED')")
    assert 'available=False' in r.result['stdout'] and 'needs hold_s > 0' in r.result['stdout']
    assert 'set_gripper was NOT executed' in r.result['exception'] and 'UNREACHED' not in r.result['stdout'] and env.step_count == 0


def test_allowances_are_refused_in_value_not_by_exception(tmp_path, monkeypatch):
    env, toolkit = setup(tmp_path, monkeypatch, limits=PredictionLimits(max_calls=1, max_windows=64))
    second = BLOCK.replace(' as f:', ' as g:').replace('= f.', '= g.')
    r = cell(toolkit, BLOCK + "print(repr(f))\n" + second + "print(repr(g))")
    out = r.result['stdout'].splitlines()
    assert out[0].startswith('Forecast(available=True') and 'allowance exhausted' in out[1]
    assert 'exception' not in r.result and env.step_count == 0


def test_unrendered_request_is_noted_and_a_rendered_one_refuses_more_calls(tmp_path, monkeypatch):
    env, toolkit = setup(tmp_path, monkeypatch)
    r = cell(toolkit, "f = robo.forecast(hold_s=0.4)\nf.set_gripper('right', robo.CLOSE)\nprint(repr(f))")
    assert 'not rendered yet' in r.result['stdout'] and 'never rendered' in r.result['forecast_note']
    assert toolkit.calls_used == 0 and 'images' not in r.result and env.step_count == 0
    r = cell(toolkit, "with robo.forecast(hold_s=0.2) as f:\n    f.set_gripper('right', robo.CLOSE)\nf.move_to([.2,-.15,.95])")
    assert 'already rendered' in r.result['exception'] and toolkit.calls_used == 1 and env.step_count == 0


def test_forecast_near_native_action_budget_explains_allowance(tmp_path, monkeypatch):
    env, toolkit = setup(tmp_path, monkeypatch)
    env.step_count = 500   # fixture step_limit is 500: no native control left
    r = cell(toolkit, BLOCK + "print(repr(f))")
    assert 'available=False' in r.result['stdout'] and 'native action allowance' in r.result['stdout']
    assert 'exception' not in r.result and toolkit.windows_used == 0
    env.step_count = 499   # one control left: shorter than the model's first frame (0.16 s)
    r = cell(toolkit, BLOCK + "print(repr(f))")
    assert 'available=False' in r.result['stdout'] and "first frame" in r.result['stdout']
    assert 'exception' not in r.result and toolkit.windows_used == 0


def test_prompt_adds_one_bounded_paragraph_and_protects_other_sections():
    native = native_prompt()
    shown = build(native)
    assert 0 < len(shown) - len(native) <= MAX_ADDED_CHARS
    before, after = sections(native), sections(shown)
    for name in ('api', 'scoring', 'knowledge', 'task_card'):
        if name in before:
            assert before[name]['sha256'] == after[name]['sha256'], name
    assert 'with robo.forecast(hold_s=0.4' in shown and 'robo.plan(' not in shown
    assert shown.index('robo.forecast') < shown.index('# How the episode is scored')
    assert 'Structured stage' not in shown and 'predict_video' not in shown
    assert 'Hard rule' in shown and 'refused' in shown and 'put the forecast last' in shown


def test_install_v14_uses_native_tools_prompt_and_nudge(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from pyrualean import openai_runtime
    from pyrualean_forecast.tool import install
    native = native_prompt()
    play = SimpleNamespace(ArmToolkit=ArmToolkit, build_prompt=lambda *a, **k: native)
    originals = install(play, condition='C', acwm_config={}, out=tmp_path/'episode', interface_profile='native_forecast_v14')
    try:
        assert openai_runtime.NUDGE_TEXT == originals[2]
        shown = play.build_prompt()
        assert 'with robo.forecast(' in shown and len(shown) - len(native) <= MAX_ADDED_CHARS
        audit_value = json.loads((tmp_path/'episode'/'prompt_delivery_audit.json').read_text())
        assert audit_value['original_chars'] == len(native) and audit_value['length_ratio'] > 1
        flags = audit_value['feature_flags']
        assert not flags['selected_node_gate'] and not flags['shared_plan_registry'] and not flags['stage_footer']
        assert flags['duration_policy'] == 'native_forecast_v14_fragment_plus_hold'
        baseline = SimpleNamespace(ArmToolkit=ArmToolkit, build_prompt=lambda *a, **k: native)
        install(baseline, condition='B', acwm_config=None, out=tmp_path/'baseline', interface_profile='native_forecast_v14')
        assert baseline.build_prompt() == native
    finally:
        play.ArmToolkit, play.build_prompt = originals[:2]
        openai_runtime.NUDGE_TEXT = originals[2]
