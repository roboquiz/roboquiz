"""v14.5 / variant v7 (prepared, not enabled): grasp forecast before contact, the three highest-priority moments, f.frame cropping,
the harness zoom image, and the planner-only switch of condition P."""
from __future__ import annotations

import json
import math
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

import pyrualean.play as play
from pyrualean_forecast import forecast_prompt as fp
from pyrualean_forecast import native_forecast as nf
from pyrualean_forecast.forecast_prompt import adapter_for, build, describe
from pyrualean_forecast.prompt_integration import sections
from .test_native_forecast import cell
from .test_native_integration_v14_3 import integrated_toolkit
from .test_native_forecast import BLOCK
from .test_native_integration_v14_4 import CARD, api_section, native_prompt_v6, norm
from .test_prompt_integration import native_prompt


def native_prompt_v7():
    return play.build_prompt('cells', CARD, budget_s=5400, max_programs=None, images='on-demand', feedback='pure',
                             primitives='no-vla', adapter=adapter_for('v7'))


def knowledge_of(text):
    return text.split('# Operating knowledge for RoboDojo:', 1)[1].split('# Task card', 1)[0]


def test_v7_api_reference_is_v6_plus_only_the_frame_and_zoom_note():
    v6, v7 = native_prompt_v6(), native_prompt_v7()
    a6, a7 = api_section(v6), api_section(v7)
    lines6, lines7 = a6.splitlines(), a7.splitlines()
    assert [l for l in lines6 if l not in lines7] == []
    assert norm(''.join(l for l in lines7 if l not in lines6)) == norm(nf.FRAME_NOTE_V7)
    assert fp.API_V6_MARK in a7 and fp.API_V7_MARK in a7 and fp.API_V7_MARK not in a6
    fx = a7.index('robo.forecast(')
    assert fx < a7.index(fp.API_V6_MARK) < a7.index(fp.API_V7_MARK) < a7.index('Raises:', fx)
    assert v6.replace(a6, '') == v7.replace(a7, '')                       # nothing outside the API reference differs
    assert adapter_for('v7').robot_cls is nf.ForecastRobotV7 and nf.ForecastRobotV7.__name__ == 'RobodojoOfficialColourRobot'
    assert nf.ForecastRobotV7.RESULT_TYPES == nf.ForecastRobot.RESULT_TYPES


def test_v7_grasp_forecast_before_contact_priority_and_cropping_are_task_independent_and_bounded():
    native, v7 = native_prompt(), native_prompt_v7()
    shown = build(v7, 'v7', native_reference=native)
    control = shown.split('# How the episode is scored', 1)[0]
    assert fp.RHYTHM_V7.strip() in control and fp.RHYTHM.strip() not in control
    cell1 = control.split('A complete pass.', 1)[1].split('Cell 2', 1)[0]
    assert cell1.index('with robo.forecast') < cell1.index("f.set_gripper('right', robo.CLOSE)")    # the closing is forecast, not done
    assert "    robo.set_gripper('right', robo.CLOSE)" not in cell1 and 'g.holding' in control.split('Cell 2', 1)[1]
    knowledge = knowledge_of(shown)
    assert fp.GRASP_V7 in knowledge and fp.LIFT_V5 not in knowledge                                # lift-before-forecast sentence removed
    assert knowledge.index(fp.GRASP_V7) < knowledge.index(fp.RELEASE_ANCHOR) < knowledge.index(fp.RELEASE_V6)   # wrist alignment kept
    assert fp.JUDGE_V7 in knowledge and fp.JUDGE_V6 not in knowledge and fp.PERCEPTION_V7 in knowledge
    for phrase in ('pre-contact pose', 'the descent, the closing and the\n  lift', 'No\n  second forecast is needed',
                   'come first among', 'cannot be undone', 'only after it has happened', "f.frame('cam_head', t)",
                   'do not need to move a wrist camera'):
        assert phrase in knowledge, phrase
    assert knowledge.count('you must forecast') == 3                    # release, push, hang / insert (the lift sentence is gone)
    for text in fp.NEW_V7_TEXTS:
        assert not any(w in text.lower() for w in fp.OBJECT_LEVEL_WORDS)
        for word in (' may ', 'optional', 'safe to', 'trust the', 'shows success'):
            assert word not in text, word
    before, after = sections(native), sections(shown)
    assert before['scoring']['sha256'] == after['scoring']['sha256'] and before['task_card']['sha256'] == after['task_card']['sha256']
    info = describe(v7, 'v7', native_reference=native)
    assert info['strength']['level'] == 3 and info['protected_unchanged'] and info['api_changed'] and info['knowledge_changed']
    assert info['control_note_chars'] <= fp.BOUNDS['v7']
    with pytest.raises(ValueError):
        build(native_prompt_v6(), 'v7', native_reference=native)       # v7 needs its own API reference
    with pytest.raises(ValueError):
        build(v7, 'v6', native_reference=native)                       # and v6 must not carry the v7 note


def test_v7_leaves_condition_B_byte_native(tmp_path):
    from pyrualean.arms import ArmToolkit
    from pyrualean.robots import get_adapter
    from pyrualean.robodojo_xpl_rgb import RobodojoOfficialColourRobot
    from pyrualean_forecast.tool import install
    fake = SimpleNamespace(ArmToolkit=ArmToolkit, build_prompt=play.build_prompt, get_adapter=get_adapter)
    install(fake, condition='B', acwm_config={}, out=tmp_path / 'B', interface_profile='native_forecast_v14', forecast_variant='v7')
    assert fake.get_adapter('robodojo_xpl_rgb').robot_cls is RobodojoOfficialColourRobot
    shown = fake.build_prompt('cells', CARD, budget_s=5400, max_programs=None, images='on-demand', feedback='pure', primitives='no-vla',
                              adapter=fake.get_adapter('robodojo_xpl_rgb'))
    assert shown == native_prompt()


def test_zoom_projection_target_choice_and_panel():
    a = math.radians(60)
    axis = [0.0, -0.41 + math.cos(a) * 0.6, 1.308 - math.sin(a) * 0.6]     # on the optical axis of the head camera
    r, c = nf.project_head(axis, (256, 320))
    assert abs(r - 128) < 0.5 and abs(c - 160) < 0.5
    with pytest.raises(ValueError):
        nf.project_head([0.0, -0.9, 1.5], (256, 320))                       # behind the camera
    mv = lambda z: dict(method='move_to', kwargs=dict(xyz=[.2, -.15, z]))
    grip = dict(method='set_gripper', kwargs=dict(arm='right', gripper=1))
    assert nf.zoom_target([mv(.95), grip, mv(.98), mv(.98)]) == [.2, -.15, .98]
    assert nf.zoom_target([mv(.95), mv(.95)]) == [.2, -.15, .95] and nf.zoom_target([grip]) is None
    raw, window = nf.render_zoom(np.zeros((256, 320, 3), np.uint8), np.full((256, 320, 3), 200, np.uint8), (5.0, 315.0), 1.2)
    img = Image.open(BytesIO(raw)).convert('RGB')
    assert img.size == (640, 480) and window == [0, 200, 96, 120]          # the window stays inside the frame
    assert img.getpixel((160, 300)) == (0, 0, 0) and img.getpixel((480, 300)) == (200, 200, 200)   # anchor left, last frame right
    assert img.getpixel((320, 20)) == (255, 255, 255)


def test_v7_forecast_attaches_the_zoom_image_and_v6_does_not(tmp_path, monkeypatch):
    env, toolkit = integrated_toolkit(tmp_path / 'v7', monkeypatch, 'v7')
    assert 'exception' not in cell(toolkit, BLOCK + "print(repr(f))").result
    res = json.loads((toolkit.forecast_out / 'forecast_001' / 'result.json').read_text())
    assert res['zoom']['image'] == 'cam_head_SYNTHETIC_zoom_f001' and res['zoom']['target_xyz'] == [.2, -.15, .98], res['zoom']
    assert 'cam_head_SYNTHETIC_zoom_f001' in res['images'] and len(res['images']) == 4
    assert Image.open(toolkit.forecast_out / 'forecast_001' / 'cam_head_zoom.png').size == (640, 480)
    env6, toolkit6 = integrated_toolkit(tmp_path / 'v6', monkeypatch, 'v6')
    cell(toolkit6, BLOCK)
    res6 = json.loads((toolkit6.forecast_out / 'forecast_001' / 'result.json').read_text())
    assert 'zoom' not in res6 and len(res6['images']) == 3


def test_condition_P_switch_returns_planner_fields_without_frames(tmp_path, monkeypatch):
    from .test_adaptive_duration import StrideFourClient
    monkeypatch.setenv('PYRUALEAN_FORECAST_PLANNER_ONLY', '1')
    env, toolkit = integrated_toolkit(tmp_path, monkeypatch, 'v7')
    before = StrideFourClient.calls
    assert 'exception' not in cell(toolkit, BLOCK + "print(repr(f))").result
    res = json.loads((toolkit.forecast_out / 'forecast_001' / 'result.json').read_text())
    assert res['planner_only'] and not res['frames_rendered'] and res['available'] and res['images'] == []
    assert [c['method'] for c in res['calls']][:3] == ['move_to', 'set_gripper', 'move_to'] and res['covered_s'] > 0
    assert StrideFourClient.calls == before and toolkit.windows_used == 0 and env.step_count == 0
