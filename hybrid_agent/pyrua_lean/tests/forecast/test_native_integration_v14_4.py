"""v14.4 variant v6: task-independent knowledge rules, the planner-fields cost note, small grids (no GPU)."""
from __future__ import annotations

import json
import re
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

import pyrualean.play as play
from pyrualean.prompt import TaskCard
from pyrualean.robodojo_xpl_rgb import RobodojoOfficialColourRobot
from pyrualean_forecast import forecast_prompt as fp
from pyrualean_forecast import native_forecast as nf
from pyrualean_forecast.forecast_prompt import adapter_for, build, describe
from pyrualean_forecast.native_forecast import ForecastRobot, ForecastRobotV6, render_grid
from pyrualean_forecast.prompt_integration import sections
from .test_native_forecast import cell
from .test_native_integration_v14_3 import integrated_toolkit, native_prompt_v5
from .test_prompt_integration import native_prompt

CARD = TaskCard(suite='OFFLINE_FIXTURE', task='OFFLINE_FIXTURE', seed=0, task_language='Offline formatting fixture only',
                object_names=[], robot='robodojo_xpl_rgb', max_env_steps=800)


def native_prompt_v6():
    return play.build_prompt('cells', CARD, budget_s=5400, max_programs=None, images='on-demand', feedback='pure',
                             primitives='no-vla', adapter=adapter_for('v6'))


def api_section(text):
    return text.split('# API reference (the `robo` object)', 1)[1].split('# Operating knowledge for RoboDojo:', 1)[0]


def norm(text):
    return re.sub(r'[`\s]', '', text)


def test_v6_api_reference_keeps_the_signature_and_adds_only_the_planner_fields_cost_note():
    v5, v6 = native_prompt_v5(), native_prompt_v6()
    api5, api6 = api_section(v5), api_section(v6)
    assert 'robo.forecast(hold_s: float = 0.0, reason: str | None = None) -> ForecastRequest' in api6
    assert fp.API_V6_MARK in api6 and fp.API_V6_MARK not in api5
    assert 'answers sooner' in api6 and 'several seconds after the block ends' in api6
    lines5, lines6 = api5.splitlines(), api6.splitlines()
    assert [l for l in lines5 if l not in lines6] == []                       # nothing of the v5 text removed
    extra = [l for l in lines6 if l not in lines5]
    assert norm(''.join(extra)) == norm(nf.COST_NOTE_V6)                      # the note is the only addition
    fx = api6.index('robo.forecast(')
    assert fx < api6.index(fp.API_V6_MARK) < api6.index('Raises:', fx)        # inside the forecast entry, before its Raises
    assert ForecastRobotV6.__name__ == 'RobodojoOfficialColourRobot' and issubclass(ForecastRobotV6, ForecastRobot)
    assert adapter_for('v6').robot_cls is ForecastRobotV6 and adapter_for('v5').robot_cls is ForecastRobot
    assert 'a world-model forecast service' in v6.split('# API reference', 1)[0]
    assert ForecastRobotV6.RESULT_TYPES == ForecastRobot.RESULT_TYPES


def test_v6_knowledge_rules_are_task_independent_normative_and_bounded():
    native, v6 = native_prompt(), native_prompt_v6()
    shown = build(v6, 'v6', native_reference=native)
    control = shown.split('# How the episode is scored', 1)[0]
    assert control.count('Foresight: `robo.forecast`') == 1 and 'A complete pass.' in control      # control section = the v5 rhythm
    assert 'Optional foresight' not in control and 'never required' not in control
    knowledge = shown.split('# Operating knowledge for RoboDojo:', 1)[1].split('# Task card', 1)[0]
    assert knowledge.count('you must forecast') == 4                                                 # lift, release, push, hang / insert
    assert fp.RELEASE_V6 in knowledge and fp.RELEASE_V5 not in knowledge and fp.JUDGE_V5 not in knowledge
    assert fp.LIFT_V5 in knowledge and fp.PUSH_V5 in knowledge and fp.HANG_V5 in knowledge          # the four instances kept
    assert knowledge.index(fp.LIFT_V5) < knowledge.index(fp.RELEASE_ANCHOR) < knowledge.index(fp.RELEASE_V6)
    assert knowledge.index(fp.JUDGE_ANCHOR) < knowledge.index(fp.JUDGE_V6) and knowledge.index(fp.PERCEPTION_ANCHOR) < knowledge.index(fp.PERCEPTION_V6)
    for phrase in ('check the alignment', 'do not open', 'the opening\n  and the retreat', 'same questions as a real image',
                   'treat the action as failed', 'do not execute it for real to find out', 'no forecast that showed a failure',
                   'unverified, not verified', 'changes how you are in contact', 'within a few centimetres',
                   'none\n  of the three replaces another'):
        assert phrase in knowledge, phrase
    added = fp.RELEASE_V6 + fp.JUDGE_V6 + fp.PERCEPTION_V6
    for word in (' may ', 'optional', 'safe to', 'trust the', 'shows success', 'shown success'):
        assert word not in added, word                                                               # no permissive or success-direction wording
    assert not any(w in added.lower() for w in fp.OBJECT_LEVEL_WORDS)                                # no object-level criteria
    assert fp.EXC_NEW in shown and fp.EXC_OLD not in shown
    info = describe(v6, 'v6', native_reference=native)
    assert info['version'] == 'native_forecast_prompt_v14_4' and info['strength']['level'] == 3
    assert info['api_changed'] and info['knowledge_changed'] and info['protected_unchanged']
    before, after = sections(native), sections(shown)
    assert before['scoring']['sha256'] == after['scoring']['sha256'] and before['task_card']['sha256'] == after['task_card']['sha256']
    assert info['chars_added'] > 0 and info['control_note_chars'] <= fp.BOUNDS['v6']       # build() enforced the control and knowledge bounds


def test_v6_and_v5_each_need_their_own_api_reference():
    native, v5, v6 = native_prompt(), native_prompt_v5(), native_prompt_v6()
    with pytest.raises(ValueError):
        build(v5, 'v6', native_reference=native)      # the v5 API lacks the cost note
    with pytest.raises(ValueError):
        build(v6, 'v5', native_reference=native)      # the v5 prompt must not carry it
    with pytest.raises(ValueError):
        build(native, 'v6')                           # the plain native API has no forecast method
    assert build(v5, 'v5', native_reference=native) == build(v5, 'v5h', native_reference=native)   # v5 text unchanged by v14.4
    assert 'v6' in fp.VARIANTS and 'v6' in fp.INTEGRATED and fp.BOUNDS['v6'] == fp.MAX_ADDED_CHARS_RHYTHM


def test_grids_of_at_most_four_frames_are_2x2_with_320x240_tiles():
    colours = [(200, 20, 20), (20, 200, 20), (20, 20, 200), (200, 200, 20)]
    frames = [np.full((128, 160, 3), c, np.uint8) for c in colours]
    offsets = [0, 8, 16, 24]
    img = Image.open(BytesIO(render_grid(frames, offsets, 16))).convert('RGB')
    assert img.size == (640, 480)
    for (x, y), c in zip([(160, 120), (480, 120), (160, 360), (480, 360)], colours):
        assert img.getpixel((x, y)) == c
    assert img.getpixel((319, 239)) == colours[0] and img.getpixel((321, 255)) == colours[3]     # tiles fill their 320x240 cells (label box is 13 px high)
    assert img.getpixel((320, 240)) == (0, 0, 0)                                                  # the timestamp label of the fourth tile
    img3 = Image.open(BytesIO(render_grid(frames[:3], offsets[:3], 16))).convert('RGB')
    assert img3.getpixel((160, 360)) == colours[2] and img3.getpixel((480, 360)) == (255, 255, 255)
    img9 = Image.open(BytesIO(render_grid(frames * 2 + frames[:1], list(range(0, 36, 4)), 16))).convert('RGB')
    assert img9.size == (640, 480) and img9.getpixel((106, 100)) == colours[0] and img9.getpixel((530, 400)) == colours[0]


def test_v6_toolkit_adds_no_runtime_hint(tmp_path, monkeypatch):
    env, toolkit = integrated_toolkit(tmp_path, monkeypatch, 'v6')
    env.block = 0.3
    assert 'foresight' not in cell(toolkit, "robo.set_gripper('right', robo.CLOSE)").result
    assert toolkit.prompt_variant == 'v6'


def test_install_v6_patches_the_adapter_in_C_only(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from pyrualean.arms import ArmToolkit
    from pyrualean.robots import get_adapter
    from pyrualean_forecast.tool import install
    fake = SimpleNamespace(ArmToolkit=ArmToolkit, build_prompt=play.build_prompt, get_adapter=get_adapter)
    install(fake, condition='C', acwm_config={}, out=tmp_path / 'C', interface_profile='native_forecast_v14', forecast_variant='v6')
    assert fake.get_adapter('robodojo_xpl_rgb').robot_cls is ForecastRobotV6
    shown = fake.build_prompt('cells', CARD, budget_s=5400, max_programs=None, images='on-demand', feedback='pure', primitives='no-vla',
                              adapter=fake.get_adapter('robodojo_xpl_rgb'))
    assert fp.API_V6_MARK in shown and 'check the alignment' in shown and 'you must forecast' in shown and 'never required' not in shown
    audit_value = json.loads((tmp_path / 'C' / 'prompt_delivery_audit.json').read_text())
    assert audit_value['feature_flags']['forecast_variant'] == 'v6' and audit_value['feature_flags']['forecast_variant_strength'] == 3
    native_text = (tmp_path / 'C' / 'prompt_native_original.txt').read_text()
    assert 'forecast' not in api_section(native_text)
    fake_b = SimpleNamespace(ArmToolkit=ArmToolkit, build_prompt=play.build_prompt, get_adapter=get_adapter)
    install(fake_b, condition='B', acwm_config={}, out=tmp_path / 'B', interface_profile='native_forecast_v14', forecast_variant='v6')
    assert fake_b.get_adapter('robodojo_xpl_rgb').robot_cls is RobodojoOfficialColourRobot


def test_forecast_writes_track_alignment_artifacts_and_decision_labels(tmp_path, monkeypatch):
    # TRACK_ALIGNMENT items 2 and 3 (runtime): anchor state, time.npz, lossless T canvas, result keys; decision label after the next real action.
    from .test_native_forecast import BLOCK
    diag = tmp_path / 'diag'; diag.mkdir()
    monkeypatch.setenv('PYRUALEAN_DIAGNOSTIC_DIR', str(diag))
    (diag / 'scene_states.jsonl').write_text(
        json.dumps(dict(kind='metadata', version='scene_states_v1', frame='env0', quaternion_order='wxyz', candidates=[dict(object_id='cube_1')])) + '\n' +
        json.dumps(dict(kind='state', action_step=0, physics_step=844, objects=[dict(object_id='cube_1', layout_label='cube', position=[.1, .2, .8],
                                                                                 quaternion_wxyz=[1, 0, 0, 0])])) + '\n')
    env, toolkit = integrated_toolkit(tmp_path, monkeypatch, 'v6')
    r = cell(toolkit, BLOCK + "print(repr(f))")
    assert 'exception' not in r.result
    d = toolkit.forecast_out / 'forecast_001'
    res = json.loads((d / 'result.json').read_text())
    assert res['protocol'] == 'FIXED_ACTION_SELF_RECURSIVE_REPLAY_T0_ONLY' and res['native_fps'] == 25 and res['N_chunks'] >= 1 and res['N_actions'] >= 32
    canvas = np.load(d / 'prediction.npy'); t = np.load(d / 'time.npz')
    assert canvas.dtype == np.uint8 and canvas.shape[1:] == (384, 320, 3) and canvas.shape[0] == len(t['frame_index']) == res['prediction']['shape'][0]
    assert int(t['frame_index'][0]) == 0 and abs(float(t['physical_time'][1]) - t['frame_index'][1] / 25) < 1e-9
    import hashlib as _h
    assert res['prediction']['sha256'] == _h.sha256((d / 'prediction.npy').read_bytes()).hexdigest()
    anchor = json.loads((d / 'anchor_scene_state.json').read_text())
    assert anchor['forecast_id'] == 'f001' and anchor['anchor_client_step'] == 0 and anchor['snapshot_hash'] == res['snapshot_hash']
    assert anchor['objects_read'] and not anchor['pending'] and anchor['scene_state']['objects'][0]['object_id'] == 'cube_1'
    assert anchor['scene_metadata']['quaternion_order'] == 'wxyz' and res['anchor_scene_state']['objects_read'] is True
    assert not (d / 'decision.json').exists()
    # the next cell executes the same sequence for real -> executed_same
    cell(toolkit, "robo.move_to([.2,-.15,.95], arm='right', gripper=robo.OPEN, pitch=90, path='line')\nrobo.set_gripper('right', robo.CLOSE)\n"
                  "robo.move_to([.2,-.15,.98], arm='right', gripper=robo.CLOSE, path='line')")
    dec = json.loads((d / 'decision.json').read_text())
    assert dec['decision'] == 'executed_same' and dec['cells_later'] == 1 and dec['real_calls'] == 3 and dec['forecast_id'] == 'f001'
    # a second forecast followed by three cells without real actions -> no_real_action_after
    cell(toolkit, BLOCK)
    for _ in range(3):
        cell(toolkit, "print('thinking')")
    a2 = json.loads((toolkit.forecast_out / 'forecast_002' / 'anchor_scene_state.json').read_text())
    assert a2['anchor_client_step'] > 0 and a2['pending'] and not a2['objects_read'] and a2['nearest_earlier_row_step'] == 0   # no row yet -> pending
    dec2 = json.loads((toolkit.forecast_out / 'forecast_002' / 'decision.json').read_text())
    assert dec2['decision'] == 'no_real_action_after' and dec2['cells_later'] == 3
    events = [json.loads(x) for x in (toolkit.forecast_out / 'events.jsonl').read_text().splitlines() if x.strip()]
    assert [e['decision'] for e in events if e['type'] == 'forecast_decision'] == ['executed_same', 'no_real_action_after']
    assert nf.decide([], [dict(tool='grip', kwargs=dict(arm='left', gripper=-1), stateful=True, ok=True)], False)['decision'] == 'hold_only_forecast_then_acted'
