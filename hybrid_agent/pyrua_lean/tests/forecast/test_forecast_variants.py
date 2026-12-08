"""Offline tests of the pre-registered v14.2 prompt variants (CPU fixtures only, no model, no world model)."""
from __future__ import annotations

import json

import pytest

from pyrualean_forecast import forecast_prompt as fp
from pyrualean_forecast.forecast_prompt import MAX_ADDED_CHARS, MAX_KNOWLEDGE_ADDED_CHARS, STRENGTH, VARIANTS, build, describe
from pyrualean_forecast.prompt_integration import sections
from .test_native_forecast import cell, setup
from .test_prompt_integration import native_prompt


def test_v0_is_the_v14_1_control_prompt():
    native = native_prompt()
    assert build(native) == build(native, 'v0')
    shown = build(native, 'v0')
    assert 'forecasting is never required' in shown and 'Optional foresight' in shown
    assert STRENGTH['v0']['level'] == 0


@pytest.mark.parametrize('variant', [v for v in VARIANTS if v not in fp.INTEGRATED])
def test_every_variant_protects_api_scoring_task_card_and_its_bounds(variant):
    native = native_prompt()
    shown = build(native, variant)
    before, after = sections(native), sections(shown)
    for name in ('api', 'scoring', 'task_card'):
        assert before[name]['sha256'] == after[name]['sha256'], name
    info = describe(native, variant)
    assert info['protected_unchanged'] and info['strength'] == STRENGTH[variant]
    if variant == 'v1':
        assert info['knowledge_changed']
        assert 0 < len(shown) - len(native) <= MAX_ADDED_CHARS + MAX_KNOWLEDGE_ADDED_CHARS
    else:
        assert before['knowledge']['sha256'] == after['knowledge']['sha256']
        assert 0 < len(shown) - len(native) <= fp.BOUNDS[variant]
    assert 'with robo.forecast(hold_s=0.4' in shown and 'robo.plan(' not in shown
    assert 'Hard rule' in shown and 'put the forecast last' in shown
    assert shown.index('robo.forecast') < shown.index('# How the episode is scored')


def test_v1_states_the_standard_step_without_gating_and_adds_three_knowledge_sentences():
    native = native_prompt()
    shown = build(native, 'v1')
    assert 'never required' not in shown and 'Optional foresight' not in shown
    assert 'the standard step is to forecast' in shown
    assert 'executing without one is still accepted' in shown
    knowledge = shown.split('# Operating knowledge for RoboDojo:', 1)[1].split('# Task card', 1)[0]
    for anchor, sentence in fp.KNOWLEDGE_V1:
        assert knowledge.count(sentence) == 1 and knowledge.index(anchor) < knowledge.index(sentence)
    assert knowledge.count('forecast') == sum(s.count('forecast') for _, s in fp.KNOWLEDGE_V1)
    # the control paragraph itself stays within the v14.1 bound
    assert len(fp.control_note('v1').strip('\n')) <= MAX_ADDED_CHARS
    assert STRENGTH['v1']['level'] == 2


def test_unknown_variant_is_refused(tmp_path, monkeypatch):
    native = native_prompt()
    with pytest.raises(ValueError):
        build(native, 'v9')
    with pytest.raises(ValueError):
        setup(tmp_path, monkeypatch, prompt_variant='v9')


def test_toolkit_records_its_variant(tmp_path, monkeypatch):
    _, toolkit = setup(tmp_path, monkeypatch, prompt_variant='v1')
    assert toolkit.prompt_variant == 'v1'
    r = cell(toolkit, "print(hasattr(robo, 'forecast'))")
    assert r.result['stdout'].strip() == 'True' and 'foresight' not in r.result


def test_install_passes_the_variant_to_prompt_and_audit(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from pyrualean.arms import ArmToolkit
    from pyrualean_forecast.tool import install
    native = native_prompt()
    play = SimpleNamespace(ArmToolkit=ArmToolkit, build_prompt=lambda *a, **k: native)
    install(play, condition='C', acwm_config={}, out=tmp_path/'episode', interface_profile='native_forecast_v14', forecast_variant='v1')
    shown = play.build_prompt()
    assert 'the standard step is to forecast' in shown and fp.KNOWLEDGE_V1[0][1] in shown
    audit_value = json.loads((tmp_path/'episode'/'prompt_delivery_audit.json').read_text())
    assert audit_value['feature_flags']['forecast_variant'] == 'v1' and audit_value['feature_flags']['forecast_variant_strength'] == 2
    with pytest.raises(ValueError):
        install(play, condition='C', acwm_config={}, out=tmp_path/'episode2', interface_profile='native_forecast_v14', forecast_variant='v9')


def test_v2_example_text_and_panels_attached_to_first_cell_only(tmp_path, monkeypatch):
    native = native_prompt()
    shown = build(native, 'v2')
    assert 'Worked example' in shown and 'to the result of your first python call' in shown and 'never required' in shown
    assert 'to this message' in build(native, 'v2', example_delivery='message')
    assert describe(native, 'v2', example_delivery='message')['example_delivery'] == 'message'
    with pytest.raises(ValueError):
        build(native, 'v2', example_delivery='nowhere')
    from PIL import Image

    example_dir = tmp_path / 'example'
    example_dir.mkdir()
    monkeypatch.setenv('PYRUA_FORECAST_EXAMPLE_DIR', str(example_dir))
    with pytest.raises(FileNotFoundError, match='PYRUA_FORECAST_EXAMPLE_DIR'):
        fp.example_panels()
    for index, name in enumerate(fp.EXAMPLE_IMAGES):
        Image.new('RGB', (4, 4), (index * 70, 20, 120)).save(example_dir / f'{name}.png')
    panels = fp.example_panels()
    assert [n for n, _ in panels] == list(fp.EXAMPLE_IMAGES)
    assert all(data == (example_dir / f'{name}.png').read_bytes() for name, data in panels)
    _, toolkit = setup(tmp_path, monkeypatch, prompt_variant='v2')
    r = cell(toolkit, 'print(1)')
    assert r.result['images'] == list(fp.EXAMPLE_IMAGES) and len(r.images) == 3
    r2 = cell(toolkit, 'print(2)')
    assert 'images' not in r2.result
    _, control = setup(tmp_path / 'v0', monkeypatch, prompt_variant='v0')
    assert 'images' not in cell(control, 'print(1)').result


def test_v3_adds_cost_information_and_keeps_the_optional_wording():
    native = native_prompt()
    shown = build(native, 'v3')
    assert 'What is at stake' in shown and 'never required' in shown and 'no native actions and no score' in shown
    assert 'Worked example' not in shown and 'the standard step' not in shown
    assert len(shown) - len(native) <= fp.BOUNDS['v3'] and STRENGTH['v3']['level'] == 1
    assert describe(native, 'v3')['bound_chars'] == fp.MAX_ADDED_CHARS_COST


def test_v4_prompt_is_v0_and_hints_follow_holding_carry_and_push(tmp_path, monkeypatch):
    from pyrualean_forecast.native_forecast import HINTS, foresight_hint, update_holding
    native = native_prompt()
    assert build(native, 'v4') == build(native, 'v0') and STRENGTH['v4']['level'] == 1
    env, toolkit = setup(tmp_path, monkeypatch, prompt_variant='v4')
    env.block = 0.3   # the fingers stop apart: holding=True after a close
    r = cell(toolkit, "g = robo.set_gripper('right', robo.CLOSE); print(g.holding)")
    assert r.result['stdout'].strip() == 'True' and 'before lifting' in r.result['foresight'] and 'right arm' in r.result['foresight']
    r = cell(toolkit, "m = robo.move_to([.2,-.15,.98], arm='right', gripper=robo.CLOSE, path='line'); print(m.reached)")
    assert 'before opening over the target' in r.result['foresight']
    r = cell(toolkit, "robo.set_gripper('right', robo.OPEN)")
    assert 'foresight' not in r.result
    env.block = 0.0   # closes on nothing
    r = cell(toolkit, "robo.set_gripper('right', robo.CLOSE); m = robo.move_to([.2,-.15,.95], arm='right', gripper=robo.CLOSE, path='line')")
    assert 'before a push' in r.result['foresight']
    r = cell(toolkit, "print(robo.state().step)")
    assert 'foresight' not in r.result
    events = [json.loads(x) for x in (toolkit.forecast_out / 'events.jsonl').read_text().splitlines() if x.strip()]
    assert sum(1 for e in events if e['type'] == 'native_tool' and 'foresight' in (e.get('output') or {})) == 3
    env2, control = setup(tmp_path / 'v0', monkeypatch, prompt_variant='v0')
    env2.block = 0.3
    r = cell(control, "g = robo.set_gripper('right', robo.CLOSE); print(g.holding)")
    assert r.result['stdout'].strip() == 'True' and 'foresight' not in r.result
    holding = {'left': False, 'right': False}
    update_holding(holding, 'grip', dict(arm='left', gripper=1), True)
    assert holding['left'] and foresight_hint('grip', dict(arm='left', gripper=1), True) == HINTS['lift'].format(arm='left')
    update_holding(holding, 'move_pose', dict(arm='left', gripper=-1), None)
    assert not holding['left'] and foresight_hint('move_pose', dict(arm='left', gripper=0), False) is None
