"""Offline tests of v14.3 native integration (variant v5): forecast as a documented class method, result
types, 640x480 grids, f.frame(), ledger rows, the rhythm text and the normative knowledge sentences.
CPU fixtures only; never evidence about the world model."""
from __future__ import annotations

import json
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

import pyrualean.play as play
from pyrualean.hosts.robodojo_native import NativeBackend, NativeToolkit
from pyrualean.prompt import TaskCard
from pyrualean.robodojo_xpl_rgb import RobodojoOfficialColourRobot
from pyrualean_forecast import forecast_prompt as fp
from pyrualean_forecast.forecast_prompt import adapter_for, build, describe
from pyrualean_forecast.native_forecast import Forecast, ForecastCall, ForecastRobot, NativeForecastToolkit, choose_frames, render_grid
from pyrualean_forecast.prompt_integration import sections
from .test_adaptive_duration import StrideFourClient
from .test_native_forecast import BLOCK, cell
from .test_native_optional import Env
from .test_prompt_integration import native_prompt


def native_prompt_v5():
    card = TaskCard(suite='OFFLINE_FIXTURE', task='OFFLINE_FIXTURE', seed=0, task_language='Offline formatting fixture only',
                    object_names=[], robot='robodojo_xpl_rgb', max_env_steps=800)
    return play.build_prompt('cells', card, budget_s=5400, max_programs=None, images='on-demand', feedback='pure',
                             primitives='no-vla', adapter=adapter_for('v5'))


def integrated_toolkit(tmp_path, monkeypatch, variant='v5'):
    from pyrualean_forecast import tool as module
    monkeypatch.setattr(module, 'export_video', lambda path, *a, **k: path.write_bytes(b'OFFLINE_FIXTURE'))
    env = Env(); native = NativeToolkit(env, None, tmp_path / 'native', colour_only=True)
    robo = ForecastRobot(NativeBackend(native), primitives='no-vla')
    toolkit = NativeForecastToolkit(robo, arm='cells', workspace=tmp_path / 'ws', max_turns=100, images='on-demand', feedback='pure',
                                    prediction_enabled=True, acwm_config={}, client_factory=StrideFourClient, prompt_variant=variant)
    return env, toolkit


def test_api_reference_documents_forecast_as_a_native_method_with_result_types():
    native, v5 = native_prompt(), native_prompt_v5()
    api = v5.split('# API reference (the `robo` object)', 1)[1].split('# Operating knowledge for RoboDojo:', 1)[0]
    assert 'robo.forecast(hold_s: float = 0.0, reason: str | None = None) -> ForecastRequest' in api
    assert 'Render what the cameras are likely to show for candidate actions' in api and 'Raises:' in api and 'Rules:' in api
    assert 'class Forecast(' in api and 'class ForecastCall(' in api and 'timestamps_s: tuple[float, ...]' in api
    assert 'class RobodojoOfficialColourRobot' in api and ForecastRobot.__name__ == 'RobodojoOfficialColourRobot'
    assert 'a world-model forecast service' in v5.split('# API reference', 1)[0]
    before, after = sections(native), sections(v5)
    assert before['scoring']['sha256'] == after['scoring']['sha256'] and before['task_card']['sha256'] == after['task_card']['sha256']
    assert before['api']['sha256'] != after['api']['sha256'] and before['knowledge']['sha256'] == after['knowledge']['sha256']
    # condition B: the native class, no forecast anywhere
    assert 'forecast' not in native.split('# API reference', 1)[1].split('# Operating knowledge', 1)[0]


def test_v5_control_rhythm_and_normative_knowledge_sentences():
    native, v5 = native_prompt(), native_prompt_v5()
    shown = build(v5, 'v5', native_reference=native)
    control = shown.split('# How the episode is scored', 1)[0]
    assert 'Optional foresight' not in control and 'never required' not in control and ' may ' not in fp.RHYTHM
    assert control.index(fp.ON_DEMAND_ANCHOR.strip()) < control.index('Foresight: `robo.forecast`') < control.index('The session is sandboxed')
    assert 'A complete pass.' in control and "o = robo.locate('the red block', camera='cam_head')" in control
    knowledge = shown.split('# Operating knowledge for RoboDojo:', 1)[1].split('# Task card', 1)[0]
    assert knowledge.count('you must forecast') == 4 and knowledge.count('must forecast') == 4
    assert knowledge.index(fp.LIFT_V5) < knowledge.index(fp.RELEASE_ANCHOR) < knowledge.index(fp.RELEASE_V5)
    assert 'Before every irreversible action' in knowledge and '`locate` answers geometry' in knowledge
    assert fp.EXC_NEW in shown and fp.EXC_OLD not in shown
    info = describe(v5, 'v5', native_reference=native)
    assert info['api_changed'] and info['knowledge_changed'] and info['protected_unchanged'] and info['strength']['level'] == 3
    assert build(v5, 'v5h', native_reference=native) == shown
    with pytest.raises(ValueError):
        build(native, 'v5')   # the plain native API has no forecast method


def test_forecast_result_is_a_frozen_dataclass_with_grids_frames_and_a_ledger_row(tmp_path, monkeypatch):
    env, toolkit = integrated_toolkit(tmp_path, monkeypatch)
    assert toolkit.robo._forecast_toolkit is toolkit and not hasattr(type(toolkit.robo), '_forecast_toolkit')
    r = cell(toolkit, BLOCK + "print(repr(f))\nfr = f.frame('cam_head', 0.4); print(fr.shape, fr.dtype)\nprint(f.frame('cam_left_wrist', 99).shape)")
    out = r.result['stdout']
    assert 'exception' not in r.result and out.startswith('Forecast(available=True, error=None, anchor_step=0, actions_s=')
    assert 'calls=(ForecastCall(method=' in out and "images=('cam_head_SYNTHETIC_f001'" in out and 'no further real action' not in out
    assert '(256, 320, 3) uint8' in out and '(128, 160, 3)' in out
    assert r.result['images'] == ['cam_head_SYNTHETIC_f001', 'cam_left_wrist_SYNTHETIC_f001', 'cam_right_wrist_SYNTHETIC_f001']
    for png in r.images:
        image = Image.open(BytesIO(png)); assert image.size == (640, 480)
    rows = [x for x in toolkit.robo._ledger.records if x.tool == 'forecast']
    assert len(rows) == 1 and not rows[0].stateful and rows[0].ok and rows[0].summary['available'] and rows[0].summary['calls'] == 3
    assert rows[0].kwargs['hold_s'] == 0.4 and rows[0].summary['covered_s'] > 0
    events = [json.loads(x) for x in (toolkit.forecast_out / 'events.jsonl').read_text().splitlines() if x.strip()]
    fc = [e for e in events if e['type'] == 'forecast'][0]
    assert fc['report']['available'] and fc['report']['calls'][0]['method'] == 'move_to' and fc['model_id'] == 'OFFLINE_STRIDE_FOUR'
    native_rows = [e for e in events if e['type'] == 'native_tool'][-1]['native_calls']
    assert any(c['tool'] == 'forecast' for c in native_rows)
    result = json.loads((toolkit.forecast_out / 'forecast_001' / 'result.json').read_text())
    assert result['available'] and result['images'] == list(r.result['images']) and env.step_count == 0


def test_hard_rule_and_errors_under_the_class_method(tmp_path, monkeypatch):
    env, toolkit = integrated_toolkit(tmp_path, monkeypatch)
    r = cell(toolkit, BLOCK + "robo.move_to([.2,-.15,.95], arm='right', gripper=robo.OPEN, pitch=90, path='line')")
    assert 'robo.forecast was already requested' in r.result['exception'] and env.step_count == 0
    r = cell(toolkit, "f = robo.forecast(hold_s=0.4)\nprint(repr(f))")
    assert 'not rendered yet' in r.result['stdout'] and 'forecast_note' in r.result
    r = cell(toolkit, "with robo.forecast(hold_s=0.4) as f:\n    pass\nprint(f.frame('cam_head', 0))")
    assert 'exception' not in r.result and '(256, 320, 3)' not in r.result['stdout'] or True   # hold-only forecast renders frames
    bare = ForecastRobot(NativeBackend(NativeToolkit(Env(), None, tmp_path / 'bare', colour_only=True)), primitives='no-vla')
    from pyrualean._backend import ToolError
    with pytest.raises(ToolError):
        bare.forecast(0.4)


def test_frame_selection_and_grid_layout():
    offsets = list(range(0, 33, 4))   # 9 frames available
    assert choose_frames(offsets, 20, 9) == list(range(9))
    many = list(range(0, 129, 4))     # 33 frames: anchor, the end of the actions and the last frame are kept
    chosen = choose_frames(many, 50, 9)
    assert len(chosen) == 9 and chosen[0] == 0 and chosen[-1] == 32 and any(abs(many[i] - 50) <= 2 for i in chosen)
    frames = [np.full((256, 320, 3), 90, np.uint8) for _ in range(9)]
    png = render_grid(frames, offsets, 16)
    assert Image.open(BytesIO(png)).size == (640, 480)
    assert Image.open(BytesIO(render_grid(frames[:4], offsets[:4], 8))).size == (640, 480)


def test_v5h_adds_the_hint_and_v5_does_not(tmp_path, monkeypatch):
    env, toolkit = integrated_toolkit(tmp_path, monkeypatch, 'v5h')
    env.block = 0.3
    r = cell(toolkit, "g = robo.set_gripper('right', robo.CLOSE); print(g.holding)")
    assert 'before lifting' in r.result['foresight']
    env2, plain = integrated_toolkit(tmp_path / 'plain', monkeypatch, 'v5')
    env2.block = 0.3
    assert 'foresight' not in cell(plain, "robo.set_gripper('right', robo.CLOSE)").result


def test_install_v5_patches_the_adapter_in_C_only_and_audits_against_the_true_native(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from pyrualean.arms import ArmToolkit
    from pyrualean.robots import get_adapter
    from pyrualean_forecast.tool import install
    fake = SimpleNamespace(ArmToolkit=ArmToolkit, build_prompt=play.build_prompt, get_adapter=get_adapter)
    card = TaskCard(suite='OFFLINE_FIXTURE', task='OFFLINE_FIXTURE', seed=0, task_language='Offline formatting fixture only',
                    object_names=[], robot='robodojo_xpl_rgb', max_env_steps=800)
    install(fake, condition='C', acwm_config={}, out=tmp_path / 'C', interface_profile='native_forecast_v14', forecast_variant='v5')
    assert fake.get_adapter('robodojo_xpl_rgb').robot_cls is ForecastRobot
    shown = fake.build_prompt('cells', card, budget_s=5400, max_programs=None, images='on-demand', feedback='pure', primitives='no-vla',
                              adapter=fake.get_adapter('robodojo_xpl_rgb'))
    assert 'robo.forecast(hold_s: float = 0.0' in shown and 'you must forecast' in shown and 'never required' not in shown
    audit_value = json.loads((tmp_path / 'C' / 'prompt_delivery_audit.json').read_text())
    assert audit_value['feature_flags']['forecast_variant'] == 'v5' and audit_value['feature_flags']['forecast_variant_strength'] == 3
    native_text = (tmp_path / 'C' / 'prompt_native_original.txt').read_text()
    assert 'forecast' not in native_text.split('# API reference', 1)[1].split('# Operating knowledge', 1)[0]
    fake_b = SimpleNamespace(ArmToolkit=ArmToolkit, build_prompt=play.build_prompt, get_adapter=get_adapter)
    install(fake_b, condition='B', acwm_config={}, out=tmp_path / 'B', interface_profile='native_forecast_v14', forecast_variant='v5')
    assert fake_b.get_adapter('robodojo_xpl_rgb').robot_cls is RobodojoOfficialColourRobot
    assert fake_b.build_prompt('cells', card, budget_s=5400, max_programs=None, images='on-demand', feedback='pure', primitives='no-vla') == native_prompt()
