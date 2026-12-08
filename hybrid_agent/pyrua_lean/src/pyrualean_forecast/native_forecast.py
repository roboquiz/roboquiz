"""v14.1: the unchanged native loop plus one in-Python construct, `with robo.forecast(...) as f:`.

No new tool, no stage declaration, no plan registry, no review gate, no execution
binding of the cell.  Inside the block the candidate actions are written with the native
`move_to` / `set_gripper` signatures; they are recorded, compiled with the library's own
IK/path planner and never sent, and they return nothing.  When the block ends the frozen
world-model service renders synthetic frames conditioned on those controls (plus a declared
hold); the frames are attached, timestamped and labelled SYNTHETIC, to the result of the
cell that asked, and only then does `f` report the planner's nominal result per call.
There is no separate dry run: the kinematic answer is never available without paying for
the forecast (v14.0 exposed it through `robo.plan()` and the model used it as a free
reachability oracle instead of forecasting).  After a forecast no real action may follow
in the same cell.  Prediction never advances the simulator and never sees future ground truth.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from io import BytesIO
from pathlib import Path
import hashlib
import json
import math
import os
import time

import numpy as np
from PIL import Image, ImageDraw

from pyrualean._backend import ToolError
from pyrualean.arms import ArmResult, ArmToolkit
from pyrualean.robodojo_xpl_rgb import RobodojoOfficialColourRobot
from pyrualean.robodojo import _angle, _arm, _command, _floats
from . import tool as _tool
from .compiler import _compile_native_prefix, compile_prefix
from .contracts import CAMS, Snapshot, digest, measured_ee20, plain
from .fragment_compiler import _nominal_after, compile_fragment
from .protocol import ACWMClient, RealHistory
from .tool import PredictionLimits

VERSION = 'native_forecast_v14_4'
ALIGNMENT_VERSION = 'track_alignment_runtime_v2'   # items 2 and 3 of TRACK_ALIGNMENT_PYRUALEAN_ACWM_20261108.md; v2: anchor from the simulator's scene_states.jsonl
MAX_PLAN_CALLS = 12
NATIVE_NAMES = {'move_pose': 'move_to', 'grip': 'set_gripper', 'home': 'home', 'pi0_pick': 'pi0_pick'}
#: v4 feedback hints (information only; never gating).  {arm} is the arm of the call.
HINTS = {
    'lift': "holding=True on the {arm} arm: before lifting, a forecast of the lift (with robo.forecast(...)) can show whether the object rises with the fingers; optional",
    'release': "the {arm} arm moved while holding: before opening over the target or moving it further, a forecast can show whether it stays in the fingers and rests where intended; optional",
    'push': "the {arm} arm moved with closed fingers and holds nothing: before a push, a forecast can show whether the object slides, tips or stays; optional",
}


def update_holding(holding, tool, kwargs, result_holding=None):
    """Track what each arm holds from native calls (one rule for the v4 hint and the adoption probe)."""
    arm = kwargs.get('arm', 'right')
    if tool == 'grip':
        holding[arm] = bool(result_holding) if int(kwargs.get('gripper', 0)) == 1 else False
    elif tool == 'move_pose' and int(kwargs.get('gripper', 0)) == -1:
        holding[arm] = False


def foresight_hint(tool, kwargs, holding_after):
    """The v4 hint after a stateful native call, or None (``holding_after``: the arm's state after the call)."""
    arm = kwargs.get('arm', 'right')
    if tool == 'grip':
        return HINTS['lift'].format(arm=arm) if int(kwargs.get('gripper', 0)) == 1 and holding_after else None
    if tool == 'move_pose':
        if holding_after:
            return HINTS['release'].format(arm=arm)
        if int(kwargs.get('gripper', 0)) == 1:
            return HINTS['push'].format(arm=arm)
    return None


REFUSAL = ("robo.forecast was already requested in this python call and its synthetic frames are attached to "
           "this call's result. {tool} was NOT executed and this cell stops here: the robot stays in the state it "
           "had at the forecast. Look at the frames, then execute the action you choose in your next call.")


class Unavailable(ValueError):
    """A forecast that cannot be produced; the cell continues and the reason is returned."""


@dataclass(frozen=True)
class PlannedMove:
    """Nominal outcome of a planned ``move_to`` (nothing was sent to the robot)."""

    arm: str
    target_xyz: tuple
    gripper: int
    path: str | None
    reachable: bool
    ik_error: str | None
    nominal_actions: int
    note: str | None = None

    # Native ``Move`` field names, nominal values: a dry run knows the planner's answer, not the outcome.
    @property
    def reached(self):
        return self.reachable

    @property
    def steps_used(self):
        return self.nominal_actions

    @property
    def blocked(self):
        return None  # unknown before real execution

    @property
    def dist_to_target_m(self):
        return 0.0 if self.reachable else None

    def __repr__(self):
        if not self.reachable:
            return f'PlannedMove(arm={self.arm!r}, reached=False, ik_error={self.ik_error!r}; nothing would move)'
        note = f', note={self.note!r}' if self.note else ''
        return (f'PlannedMove(arm={self.arm!r}, reached=True (nominal), path={self.path!r}, '
                f'steps_used={self.nominal_actions} (nominal){note}; blocked unknown until executed)')


@dataclass(frozen=True)
class PlannedGripper:
    """A planned ``set_gripper`` (the real fingers stop by feedback after 2..10 actions)."""

    arm: str
    commanded: str
    opening: float | None
    nominal_actions_max: int

    @property
    def holding(self):
        return None  # unknown before real execution

    @property
    def width_m(self):
        return None

    @property
    def steps_used(self):
        return self.nominal_actions_max

    def __repr__(self):
        return (f'PlannedGripper(arm={self.arm!r}, commanded={self.commanded!r}, '
                f'steps_used<={self.nominal_actions_max} (nominal); holding unknown until executed)')


@dataclass(frozen=True)
class ForecastCall:
    """One candidate call inside a forecast block, as the planner saw it.

    method: ``"move_to"``, ``"set_gripper"`` or ``"hold"`` (the ``hold_s`` tail).
    reached: a move: the planner found a path; a gripper call: True; the hold:
        None.  A move with ``reached`` False did not move in the forecast
        either, exactly as it would not in native execution.
    ik_error: why nothing would move (out of reach, through the table), else
        None.
    steps_used: nominal native actions the call takes; the real count may
        differ (the fingers stop by feedback, a blocked arm stops early).
    coverage: how much of the call the frames show: ``"complete"``,
        ``"partial"`` (cut by the 7.68 s horizon), ``"not_covered"`` or
        ``"nothing_would_move"``.
    """

    method: str
    reached: bool | None
    ik_error: str | None
    steps_used: int | None
    coverage: str


@dataclass(frozen=True)
class Forecast:
    """Outcome of ``robo.forecast``: the fields of ``f`` once the block has ended.

    available: the service rendered the frames.  False means nothing was
        rendered and ``error`` says why (allowance exhausted, the robot moved
        inside the block, the service unavailable, the plan shorter than the
        first frame).
    error: the reason when ``available`` is False, else None.
    anchor_step: the native step the forecast starts from (the current real
        state; nothing moved).
    actions_s: seconds the candidate actions take (nominal controls / 25).
    hold_requested_s: the ``hold_s`` asked for.
    covered_s: seconds actually rendered: the actions plus the hold, clipped
        to 7.68 s.
    truncated: the render stopped before actions plus hold (horizon or
        window allowance).
    calls: one ForecastCall per candidate call in order, then one for the
        hold when there was one.
    timestamps_s: seconds of the tiles in the attached grids (0.0 is the real
        anchor frame).
    images: names of the attached grids, ``<camera>_SYNTHETIC_<id>`` (one per
        camera, 640x480; ``f.frame(camera, t)`` gives any rendered frame as
        an array).
    """

    available: bool
    error: str | None
    anchor_step: int
    actions_s: float
    hold_requested_s: float
    covered_s: float
    truncated: bool
    calls: tuple[ForecastCall, ...]
    timestamps_s: tuple[float, ...]
    images: tuple[str, ...]


COVERAGE_WORDS = {'complete_reference_condition': 'complete', 'complete': 'complete', 'partially_covered': 'partial',
                  'not_covered': 'not_covered'}


def choose_frames(offsets, actions_end, n=9):
    """Indices of up to ``n`` display offsets: the anchor, the end of the actions, the end of the
    hold, and the rest spread evenly."""
    count = len(offsets)
    if count <= n:
        return list(range(count))
    must = {0, count - 1, min(range(count), key=lambda i: abs(offsets[i] - actions_end))}
    chosen = set(must) | {int(round(v)) for v in np.linspace(0, count - 1, n)}
    chosen = sorted(chosen)
    while len(chosen) > n:
        gaps = [(chosen[i + 1] - chosen[i - 1], chosen[i]) for i in range(1, len(chosen) - 1) if chosen[i] not in must]
        chosen.remove(min(gaps)[1])
    return chosen


def render_grid(frames, offsets, actions_end, size=(640, 480)):
    """One 640x480 grid per camera: up to 9 timestamped tiles (3x3), holding tiles marked."""
    n = len(frames); cols = 3 if n > 4 else (2 if n > 1 else 1); rows = (n + cols - 1) // cols
    cell_w, cell_h = size[0] // cols, size[1] // rows
    tile_w = min(cell_w, cell_h * 4 // 3); tile_h = tile_w * 3 // 4
    grid = Image.new('RGB', size, 'white'); draw = ImageDraw.Draw(grid)
    for position, (frame, off) in enumerate(zip(frames, offsets)):
        x0 = (position % cols) * cell_w + (cell_w - tile_w) // 2; y0 = (position // cols) * cell_h + (cell_h - tile_h) // 2
        grid.paste(Image.fromarray(np.asarray(frame, dtype=np.uint8)).resize((tile_w, tile_h)), (x0, y0))
        label = 'REAL +0.00s' if off == 0 else f'SYNTHETIC +{off/25:.2f}s' + (' holding' if off > actions_end else '')
        width = int(draw.textlength(label)) + 6
        draw.rectangle([x0, y0, x0 + width, y0 + 13], fill='black'); draw.text((x0 + 3, y0 + 1), label, fill='white')
    buffer = BytesIO(); grid.save(buffer, format='PNG'); return buffer.getvalue()


def t_canvas(frames):
    """The ACWM-track canvas: (N, 384, 320, 3) uint8, head 256x320 on top, left | right wrist 128x160 below; frame 0 is the real t0."""
    n = min(len(frames[c]) for c in CAMS)
    out = np.zeros((n, 384, 320, 3), np.uint8)
    for i in range(n):
        head, left, right = (np.asarray(frames[c][i], dtype=np.uint8) for c in CAMS)
        if head.shape[:2] != (256, 320):
            head = np.asarray(Image.fromarray(head).resize((320, 256), Image.Resampling.BILINEAR))
        if left.shape[:2] != (128, 160):
            left = np.asarray(Image.fromarray(left).resize((160, 128), Image.Resampling.BILINEAR))
        if right.shape[:2] != (128, 160):
            right = np.asarray(Image.fromarray(right).resize((160, 128), Image.Resampling.BILINEAR))
        out[i, :256] = head; out[i, 256:, :160] = left; out[i, 256:, 160:] = right
    return out


#: v7: the harness zoom image -- the head view around the plan's last move target, real anchor frame and last frame side by side.
ZOOM_VARIANTS = ('v7',)
ZOOM_WINDOW = (96, 120)                 # rows, cols of the crop in the 256x320 head frame
ZOOM_CELL = (320, 480)                  # width, height each crop is enlarged into (aspect kept)


def zoom_target(calls):
    """The xyz of the last ``move_to`` that moves (its target differs from the previous move target), or None."""
    target = previous = None
    for call in calls:
        if call.get('method') != 'move_to':
            continue
        xyz = (call.get('kwargs') or {}).get('xyz')
        if xyz is None or len(xyz) != 3:
            continue
        xyz = [float(v) for v in xyz]
        if previous is None or max(abs(a - b) for a, b in zip(xyz, previous)) > 1e-4:
            target = xyz
        previous = xyz
    return target


def project_head(xyz, shape):
    """(row, col) of world point ``xyz`` in a head frame of ``shape`` (the fixed head camera, rows / cols scaled separately from
    its native 480x640); ValueError when the point is behind the camera or outside the frame."""
    from pyrualean.hosts import robodojo_sight as sight
    view = sight.head_view()
    p = np.linalg.inv(np.asarray(view.pose, dtype=np.float64)) @ np.array([*map(float, xyz), 1.0])
    depth = -p[2]
    if depth <= 1e-6:
        raise ValueError('the target is behind the head camera')
    native_h, native_w = sight.IMAGE_SHAPE
    row = (view.cy - view.fy * p[1] / depth) * shape[0] / native_h
    col = (view.cx + view.fx * p[0] / depth) * shape[1] / native_w
    if not (0 <= row < shape[0] and 0 <= col < shape[1]):
        raise ValueError(f'the target projects outside the head frame (row {row:.0f}, col {col:.0f})')
    return float(row), float(col)


def render_zoom(anchor_frame, last_frame, pixel, t_last, window=ZOOM_WINDOW, size=(640, 480)):
    """Two crops of ``window`` around ``pixel`` (kept inside the frame), enlarged side by side on a 640x480 panel with time labels;
    returns (png bytes, [row0, col0, rows, cols])."""
    first = np.asarray(anchor_frame, dtype=np.uint8); last = np.asarray(last_frame, dtype=np.uint8)
    h, w = first.shape[:2]; wh, ww = min(window[0], h), min(window[1], w)
    r0 = int(min(max(round(pixel[0] - wh / 2), 0), h - wh)); c0 = int(min(max(round(pixel[1] - ww / 2), 0), w - ww))
    scale = min(ZOOM_CELL[0] / ww, ZOOM_CELL[1] / wh)
    cw, ch = int(round(ww * scale)), int(round(wh * scale))
    panel = Image.new('RGB', size, (255, 255, 255)); draw = ImageDraw.Draw(panel)
    for i, (frame, label) in enumerate(((first, 'REAL +0.00s zoom'), (last, f'SYNTHETIC +{t_last:.2f}s zoom'))):
        crop = Image.fromarray(frame[r0:r0 + wh, c0:c0 + ww]).resize((cw, ch), Image.Resampling.BILINEAR)
        x0 = i * (size[0] // 2) + (size[0] // 2 - cw) // 2; y0 = (size[1] - ch) // 2
        panel.paste(crop, (x0, y0))
        px, py = x0 + (pixel[1] - c0) * scale, y0 + (pixel[0] - r0) * scale
        draw.line([(px - 6, py), (px + 6, py)], fill=(255, 0, 255)); draw.line([(px, py - 6), (px, py + 6)], fill=(255, 0, 255))
        draw.rectangle([x0, y0, x0 + 7 * len(label) + 6, y0 + 13], fill=(0, 0, 0)); draw.text((x0 + 3, y0 + 1), label, fill=(255, 255, 255))
    out = BytesIO(); panel.save(out, format='PNG')
    return out.getvalue(), [r0, c0, wh, ww]


def anchor_scene_row(step, root=None):
    """The simulator's scene state at client step ``step``: (metadata, last row with action_step <= step) from
    offline_diagnostics/scene_states.jsonl (written by the simulator process before the observation of that step is sent)."""
    from .offline_diagnostics import SCENE_FILE
    base = root or os.environ.get('PYRUALEAN_DIAGNOSTIC_DIR')
    if not base or not isinstance(step, int):
        return None, None
    path = Path(base) / SCENE_FILE
    if not path.is_file():
        return None, None
    meta = best = None
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue    # a line the simulator is still writing
        if row.get('kind') == 'metadata':
            meta = row
        elif isinstance(row.get('action_step'), int) and row['action_step'] <= step and (best is None or row['action_step'] >= best['action_step']):
            best = row
    return meta, best


def alignment_artifacts(directory, env, snapshot, frames, offsets, compiled, windows, first_offset, forecast_id):
    """Item 2 of the track alignment: anchor_scene_state.json (resettable anchor: the simulator's object poses, joints, EE pose, gripper and
    clocks at the anchor client step), time.npz (frame_index, physical_time) and the lossless prediction.npy canvas; returns the
    result.json additions.  The policy process cannot read simulator state (it sees observations only), so the anchor comes from the
    simulator-side scene_states.jsonl; when the row of the anchor step is not there yet the anchor is marked pending and the episode-end
    post-processing fills it from the same file by anchor_client_step."""
    status = snapshot.status if isinstance(getattr(snapshot, 'status', None), dict) else {}
    step = status.get('step')
    try:
        meta, row = anchor_scene_row(step)
    except Exception as error:  # noqa: BLE001 - the anchor record must never break a forecast
        meta, row = None, dict(error=f'{type(error).__name__}: {error}')
    exact = isinstance(row, dict) and isinstance(step, int) and row.get('action_step') == step
    objects = [o for o in (row or {}).get('objects', []) if isinstance(o, dict) and 'position' in o] if exact else []
    objects_read = bool(objects)
    anchor = dict(version=ALIGNMENT_VERSION, forecast_id=forecast_id, anchor_client_step=step, snapshot_hash=snapshot.fingerprint,
                  snapshot_state20=plain(getattr(snapshot, 'state20', None)), scene_state=row if exact else None,
                  objects_read=objects_read, pending=not objects_read,
                  nearest_earlier_row_step=(row or {}).get('action_step') if isinstance(row, dict) and not exact else None,
                  scene_metadata={k: (meta or {}).get(k) for k in ('version', 'frame', 'quaternion_order', 'position_unit', 'observation_hz',
                                                                    'control_dt_s', 'physics_dt_s', 'candidates')},
                  scene_source='offline_diagnostics/scene_states.jsonl (simulator process, one row per client action step)',
                  pending_rule='episode-end post-processing fills scene_state from scene_states.jsonl by anchor_client_step',
                  purpose='reset the simulator to this anchor and replay plan.npz (ee20, 25 Hz) to obtain the ground truth of this forecast')
    (directory / 'anchor_scene_state.json').write_text(json.dumps(anchor, indent=1, default=str) + '\n')
    index = np.asarray(list(offsets), dtype=np.int32)
    np.savez(directory / 'time.npz', frame_index=index, physical_time=index.astype(np.float64) / 25.0)
    canvas = t_canvas(frames); np.save(directory / 'prediction.npy', canvas)
    sha = hashlib.sha256((directory / 'prediction.npy').read_bytes()).hexdigest()
    return dict(alignment_version=ALIGNMENT_VERSION, protocol='FIXED_ACTION_SELF_RECURSIVE_REPLAY_T0_ONLY', split='agent_in_the_loop', native_fps=25,
                frame_stride=int(first_offset), N_actions=int(len(compiled.ee20)), N_chunks=int(windows),
                prediction=dict(path='prediction.npy', sha256=sha, shape=list(canvas.shape), dtype='uint8', frame0='real t0, bilinear resize as the service input'),
                time=dict(path='time.npz'), reference_actions=dict(path='plan.npz', key='ee20'),
                anchor_scene_state=dict(path='anchor_scene_state.json', objects_read=objects_read, pending=not objects_read,
                                        source='offline_diagnostics/scene_states.jsonl', anchor_client_step=step))


def _norm_call(c):
    k = c.get('kwargs') or {}
    if c['method'] == 'move_to':
        return ('move_to', k.get('arm', 'right'), tuple(round(float(v), 3) for v in k['xyz']), int(k.get('gripper', 0)))
    return ('set_gripper', k.get('arm', 'right'), int(k.get('gripper', 0)))


def _ledger_call_to_plan(call):
    k = call.get('kwargs') or {}
    if call['tool'] == 'move_pose':
        return dict(method='move_to', kwargs=dict(xyz=list(k['xyz']), arm=k.get('arm', 'right'), gripper=int(k.get('gripper', 0))))
    if call['tool'] == 'grip':
        return dict(method='set_gripper', kwargs=dict(arm=k['arm'], gripper=int(k['gripper'])))
    return None


def decide(plan_calls, cell_calls, had_forecast):
    """Item 3: the decision a cell takes after a forecast, from its real stateful calls (same labels as forecast_timing_evidence).
    None = this cell neither acted nor forecast again (still pending)."""
    real = [r for r in (_ledger_call_to_plan(x) for x in cell_calls if x.get('stateful') and x.get('ok') and x['tool'] in ('move_pose', 'grip')) if r]
    if not real and had_forecast:
        return dict(decision='forecast_again', real_calls=0)
    if not real:
        return None
    if not plan_calls:
        return dict(decision='hold_only_forecast_then_acted', real_calls=len(real))
    want = [_norm_call(p) for p in plan_calls]; got = [_norm_call(r) for r in real]
    if got[:len(want)] == want:
        return dict(decision='executed_same', real_calls=len(real))
    close = 0
    for w in want:
        for g in got:
            if w[0] == g[0] and w[1] == g[1] and (w[0] == 'set_gripper' and w[2] == g[2] or w[0] == 'move_to' and max(abs(a - b) for a, b in zip(w[2], g[2])) <= 0.02):
                close += 1; break
    if close:
        return dict(decision='executed_modified', real_calls=len(real), matched_calls=close, of=len(want))
    return dict(decision='different_action', real_calls=len(real))


class _PlannerOnly(Exception):
    """Control flow of condition P: the plan is compiled, the world model is not called."""

    def __init__(self, compiled, windows):
        super().__init__('planner only'); self.compiled = compiled; self.windows = windows


def planned_calls(plan, compiled, actions_s, hold):
    """ForecastCall rows, covered seconds and limiting reasons of a compiled plan (no frames needed)."""
    covered_s = int(compiled.covered_controls) / 25
    limiting = list(compiled.metadata.get('limiting_reasons') or compiled.metadata.get('cutoff_reasons') or [])
    if covered_s + 1e-9 < actions_s + hold and 'model_horizon_limit' not in limiting:
        limiting.append('model_horizon_limit')
    coverage = {c['source_instruction']['id']: c.get('coverage') for c in compiled.metadata.get('source_instruction_coverage', [])}
    rows = []
    for i, step in enumerate(plan.steps):
        word = COVERAGE_WORDS.get(coverage.get(f'call_{i+1}'), 'not_covered')
        if isinstance(step, PlannedMove):
            rows.append(ForecastCall('move_to', bool(step.reachable), step.ik_error, int(step.nominal_actions) if step.reachable else 0,
                                     word if step.reachable else 'nothing_would_move'))
        else:
            rows.append(ForecastCall('set_gripper', True, None, int(step.nominal_actions_max), word))
    if 'hold' in coverage:
        rows.append(ForecastCall('hold', None, None, None, COVERAGE_WORDS.get(coverage['hold'], 'not_covered')))
    return rows, covered_s, limiting


class Plan:
    """Dry-run proxy: the same calls as ``robo``, compiled with the native planner, never sent."""

    def __init__(self, toolkit):
        self._toolkit = toolkit
        self.anchor = toolkit._capture()
        self.anchor_step = int(self.anchor.status['step'])
        self.calls = []     # native calls that would issue controls (reference condition)
        self.steps = []     # every planned call in order, including refused/no-op ones
        self._nominal = self.anchor
        self.reference_controls = 0

    def __repr__(self):
        return (f'Plan(anchor_step={self.anchor_step}, calls={len(self.steps)}, '
                f'compiled={len(self.calls)}, reference_s={self.reference_controls/25:.2f})')

    def _check(self):
        if len(self.steps) >= MAX_PLAN_CALLS:
            raise ValueError(f'a forecast block holds at most {MAX_PLAN_CALLS} calls; forecast these and plan the rest after real feedback')
        current = self._toolkit._capture()
        if current.fingerprint != self.anchor.fingerprint:
            raise ValueError('the robot moved after this forecast block started; finish real actions first, then start a new `with robo.forecast(...)` block')

    def _append(self, call, rows, body_count, reference_steps):
        self.calls.append(call)
        self._nominal = _nominal_after(self._nominal, rows[-1], len(self.calls) - 1)
        self.reference_controls += len(rows)

    def move_to(self, xyz, arm='right', gripper=0, pitch=None, yaw=None, roll=None, path='auto'):
        from pyrualean.hosts import robodojo_tools as motion
        arm = _arm(arm); target = _floats(xyz, 3, 'xyz'); command = _command(gripper, allow_keep=True)
        if path not in ('auto', 'line', 'joint'):
            raise ValueError(f"path must be 'auto', 'line' or 'joint', got {path!r}")
        kwargs = {'xyz': list(target), 'arm': arm, 'gripper': command, 'path': path}
        for name, value in (('pitch', pitch), ('yaw', yaw), ('roll', roll)):
            angle = _angle(value, name)
            if angle is not None:
                kwargs[name] = angle
        self._check()
        call = dict(method='move_to', kwargs=kwargs, id=f'call_{len(self.steps)+1}')
        home = self._toolkit._home()
        try:
            body = _compile_native_prefix(self._nominal, [call], 7.68, home, max_horizon_s=7.68, ignore_remaining=True)
            count = body.deterministic_controls
            if count > len(body.joint_targets):
                body = _compile_native_prefix(self._nominal, [call], count/25, home, max_horizon_s=count/25, ignore_remaining=True)
        except ValueError:
            state = self._nominal.state; q = motion._joints(state, arm)
            goal, want = motion._target(arm, q, kwargs['xyz'], kwargs.get('pitch'), kwargs.get('yaw'), kwargs.get('roll'))
            flipped, _ = motion._target(arm, q, kwargs['xyz'], want[0], want[1], want[2] + 180.)
            empty = motion._opening(state, arm) >= motion.OPEN_FOR_HALF_TURN and command != 0
            why = None
            for goal_pose in (goal, flipped) if empty else (goal,):
                _ways, _taken, reason, _note = motion._plan(arm, q, goal_pose, path, home)
                if reason is not None and (why is None or why.startswith('out of reach')):
                    why = reason
            if why and why.startswith('out of reach'):
                alternatives = motion._alternatives(arm, q, list(target), want, home)
                why += ('; reachable instead: ' + ', or '.join(alternatives) if alternatives
                        else '; nothing close is reachable either: use the other arm or move the object')
            result = PlannedMove(arm, target, command, None, False, why or 'unreachable', 0)
            self.steps.append(result)   # native semantics: nothing moves, the next call starts from the same state
            return result
        rows = np.array(body.joint_targets[:body.deterministic_controls], copy=True)
        rows = np.concatenate([rows, np.repeat(rows[-1:], motion.SETTLE_ACTIONS, axis=0)])
        result = PlannedMove(arm, target, command, body.metadata['selected_native_path'], True, None,
                             int(body.deterministic_controls), body.metadata['native_note'])
        self.steps.append(result); self._append(call, rows, body.deterministic_controls, motion.SETTLE_ACTIONS)
        return result

    def set_gripper(self, arm, gripper, opening=None):
        from pyrualean.hosts import robodojo_tools as motion
        arm = _arm(arm); command = _command(gripper, allow_keep=False)
        kwargs = {'arm': arm, 'gripper': command}
        if opening is not None:
            try:
                fraction = float(opening)
            except (TypeError, ValueError) as exc:
                raise ValueError(f'opening must be a number in (0, 1], got {opening!r}') from exc
            if command != -1 or not 0.0 < fraction <= 1.0:
                raise ValueError('opening goes with robo.OPEN and must be in (0, 1]')
            kwargs['opening'] = fraction
        self._check()
        call = dict(method='set_gripper', kwargs=kwargs, id=f'call_{len(self.steps)+1}')
        body = _compile_native_prefix(self._nominal, [call], 7.68, self._toolkit._home(), max_horizon_s=7.68, ignore_remaining=True)
        rows = np.array(body.joint_targets[:body.deterministic_controls], copy=True)
        rows = np.concatenate([rows, np.repeat(rows[-1:], motion.GRIP_MAX_ACTIONS - len(rows), axis=0)])
        result = PlannedGripper(arm, 'closed' if command > 0 else 'open', kwargs.get('opening'), motion.GRIP_MAX_ACTIONS)
        self.steps.append(result); self._append(call, rows, body.deterministic_controls, motion.GRIP_MAX_ACTIONS)
        return result

    def home(self, arm='both'):
        raise ValueError('home cannot be forecast: plan move_to / set_gripper calls, or run home for real')


class ForecastRequest:
    """`with robo.forecast(hold_s, reason) as f:` records candidate actions and renders them when the block ends.

    The calls inside return nothing: the planner's answer (reached / ik_error / nominal steps) is
    part of the Forecast that comes back with the frames, never a free dry run.  After the block
    ``f`` exposes the Forecast fields and ``f.frame(camera, t)``.
    """

    def __init__(self, toolkit, hold_s=0.0, reason=None):
        try:
            hold = float(hold_s)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'hold_s must be seconds >= 0, got {hold_s!r}') from exc
        if not math.isfinite(hold) or hold < 0:
            raise ValueError(f'hold_s must be seconds >= 0, got {hold_s!r}')
        if reason is not None and not isinstance(reason, str):
            raise ValueError('reason must be a short string or None')
        self._toolkit = toolkit; self.hold_s = hold; self.reason = reason
        self._plan = Plan(toolkit); self.result = None; self._frames = None
        toolkit._cell_requests.append(self)

    def move_to(self, xyz, arm='right', gripper=0, pitch=None, yaw=None, roll=None, path='auto'):
        if self.result is not None:
            raise ValueError('this forecast was already rendered; start a new `with robo.forecast(...)` block')
        self._plan.move_to(xyz, arm=arm, gripper=gripper, pitch=pitch, yaw=yaw, roll=roll, path=path)
        return None

    def set_gripper(self, arm, gripper, opening=None):
        if self.result is not None:
            raise ValueError('this forecast was already rendered; start a new `with robo.forecast(...)` block')
        self._plan.set_gripper(arm, gripper, opening=opening)
        return None

    def home(self, arm='both'):
        return self._plan.home(arm)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.render()
        return False

    def render(self):
        if self.result is None:
            self.result, self._frames = self._toolkit._forecast(self._plan, self.hold_s, self.reason)
        return self.result

    def frame(self, camera='cam_head', t=0.0):
        """The synthetic frame of ``camera`` nearest to ``t`` seconds, as a uint8 array (RGB), like ``robo.image``.

        Native output resolution (cam_head 256x320, the wrist cameras 128x160); crop or ``display`` it.
        """
        if self.result is None:
            raise ValueError('no frames yet: they exist once the `with robo.forecast(...)` block has ended')
        if not self.result.available or not self._frames:
            raise ValueError(f'no frames: {self.result.error}')
        if camera not in CAMS:
            raise ValueError(f'camera must be one of {list(CAMS)}, got {camera!r}')
        stamps = self._frames['timestamps_s']
        index = min(range(len(stamps)), key=lambda i: abs(stamps[i] - float(t)))
        return np.ascontiguousarray(self._frames[camera][index], dtype=np.uint8)

    def __getattr__(self, name):
        if name.startswith('_') or self.__dict__.get('result') is None:
            raise AttributeError(name)
        return getattr(self.result, name)

    def __repr__(self):
        if self.result is None:
            return 'ForecastRequest(not rendered yet: the frames are rendered when the with-block ends)'
        return repr(self.result)


class ForecastRobot(RobodojoOfficialColourRobot):
    """The native robot class plus ``forecast`` (condition C of the native_forecast profile)."""

    __doc__ = RobodojoOfficialColourRobot.__doc__   # the API reference shows the native class text
    RESULT_TYPES = (*RobodojoOfficialColourRobot.RESULT_TYPES, Forecast, ForecastCall)

    def forecast(self, hold_s: float = 0.0, reason: str | None = None) -> ForecastRequest:
        """Render what the cameras are likely to show for candidate actions, before executing them.

        Use it as a context manager at the END of a cell:
        ``with robo.forecast(hold_s=0.4, reason='...') as f:`` and write the
        candidate actions inside the block as ``f.move_to(...)`` /
        ``f.set_gripper(...)`` with the native arguments and constants.  Nothing
        moves and the calls return None.  When the block ends, the attached
        world model renders those actions plus ``hold_s`` seconds of holding
        still (at most 7.68 s in all) from the current real state, and three
        SYNTHETIC grids (one per camera, 640x480, up to 9 timestamped tiles,
        holding tiles marked) named ``<camera>_SYNTHETIC_<id>`` are attached
        to this call's result next to any ``robo.show`` images.  The block is
        the only form: a request made without ``with`` renders nothing.

        Args:
            hold_s: seconds of holding still after the last candidate action,
                so the frames show whether the object stays where the action
                left it (0.3-1.0 s is usual; 0 shows the actions only).
            reason: a short note of what the forecast is meant to decide
                (recorded, not interpreted).
        Returns:
            ``f``; after the block it carries the Forecast fields
            (``available``, ``calls``, ``covered_s``, ``truncated``, ...) and
            ``f.frame(camera, t)`` returns the synthetic frame nearest to
            ``t`` seconds as a uint8 array, like ``robo.image``.
        Rules:
            After a forecast no real action runs in the same cell:
            ``move_to``, ``set_gripper`` and ``home`` raise ValueError and the
            cell ends there; read the frames and act in the next cell.
            Read-only calls and another forecast still work.  A forecast
            spends no native actions and is not scored; 16 forecasts (64
            model windows) per episode.  Frames are an estimate, not a
            measurement: judge the executed action by the real images and
            state afterwards.
        Raises:
            ValueError: a malformed argument, a call that cannot be forecast
                (``home``), or a real action after the forecast in the same
                cell (nothing is executed).
        """
        toolkit = getattr(self, '_forecast_toolkit', None)
        if toolkit is None:
            raise ToolError('forecast', 'no world-model service is attached to this session', {})
        return toolkit._forecast_request(hold_s, reason)


# The subclass is an implementation detail: the API reference and the contract name the native class.
ForecastRobot.__name__ = ForecastRobot.__qualname__ = RobodojoOfficialColourRobot.__name__


#: v6 (v14.4): the one addition to the method text - when the planner fields return, and what answers a pure
#: reachability question sooner.  Cost only; nothing is discouraged.
COST_NOTE_V6 = ('            The planner fields of each call (``reached``, ``ik_error``,\n'
                '            ``steps_used``) are returned only when the frames are rendered,\n'
                '            several seconds after the block ends; for a pure reachability\n'
                '            question a direct ``move_to``, or a forecast with ``hold_s=0``\n'
                '            (the actions only), answers sooner.\n')
RAISES_ANCHOR = '        Raises:\n'


class ForecastRobotV6(ForecastRobot):
    """ForecastRobot whose ``forecast`` text also states when the planner fields return (v6 / v14.4)."""

    __doc__ = RobodojoOfficialColourRobot.__doc__

    def forecast(self, hold_s: float = 0.0, reason: str | None = None) -> ForecastRequest:
        return ForecastRobot.forecast(self, hold_s, reason)

    assert ForecastRobot.forecast.__doc__.count(RAISES_ANCHOR) == 1
    forecast.__doc__ = ForecastRobot.forecast.__doc__.replace(RAISES_ANCHOR, COST_NOTE_V6 + RAISES_ANCHOR)


ForecastRobotV6.__name__ = ForecastRobotV6.__qualname__ = RobodojoOfficialColourRobot.__name__


#: v7: the method text adds how to look closely with f.frame (crop the full head frame around the target's pixel) and names
#: the harness zoom image; the v6 cost note is kept.
FRAME_NOTE_V7 = ('            To look closely at the target, take the full head frame\n'
                 "            (``f.frame('cam_head', t)``, 256x320) and crop it around the\n"
                 "            target's pixel: ``robo.locate`` gives its ``centroid`` in the\n"
                 "            camera image and ``robo.camera_meta('cam_head')`` projects a\n"
                 '            point; scale either to the 256x320 frame.  No wrist camera has\n'
                 '            to be moved into view for a forecast.  When the plan has a\n'
                 '            ``move_to``, ``cam_head_SYNTHETIC_zoom_<id>`` is attached too:\n'
                 '            the head view around the last move target, the real anchor\n'
                 '            frame and the last frame side by side, enlarged.\n')
API_V7_MARK = 'cam_head_SYNTHETIC_zoom_'


class ForecastRobotV7(ForecastRobot):
    """ForecastRobot whose ``forecast`` text carries the v6 cost note and the v7 frame / zoom note."""

    __doc__ = RobodojoOfficialColourRobot.__doc__

    def forecast(self, hold_s: float = 0.0, reason: str | None = None) -> ForecastRequest:
        return ForecastRobot.forecast(self, hold_s, reason)

    forecast.__doc__ = ForecastRobot.forecast.__doc__.replace(RAISES_ANCHOR, COST_NOTE_V6 + FRAME_NOTE_V7 + RAISES_ANCHOR)


ForecastRobotV7.__name__ = ForecastRobotV7.__qualname__ = RobodojoOfficialColourRobot.__name__


class NativeForecastToolkit(ArmToolkit):
    """The native toolkit plus ``robo.plan`` / ``robo.forecast`` when prediction is enabled."""

    def __init__(self, *args, prediction_enabled=False, acwm_config=None, forecast_out=None,
                 limits=None, client_factory=ACWMClient, prompt_variant='v0', **kwargs):
        super().__init__(*args, **kwargs)
        from .forecast_prompt import VARIANTS
        if prompt_variant not in VARIANTS:
            raise ValueError(f'Unknown forecast prompt variant {prompt_variant!r}; known: {VARIANTS}')
        self.prompt_variant = prompt_variant
        self._pending_decisions = {}; self._plan_calls = {}   # item 3: forecasts awaiting the next real action
        self._example_attached = False   # v2: the worked example's panels ride on the first python call's result
        self._holding = {'left': False, 'right': False}; self._cell_hint = None   # v4: point-of-decision hint
        self.prediction_enabled = prediction_enabled
        # Condition P (prepared for a later decision, off): forecasts return the planner fields and coverage only, no frames.
        self.planner_only = os.environ.get('PYRUALEAN_FORECAST_PLANNER_ONLY') == '1'
        self.acwm_config = acwm_config
        self.forecast_out = Path(forecast_out or self.workspace.parent / 'forecasts')
        self.forecast_out.mkdir(parents=True, exist_ok=False)
        self.limits = limits or PredictionLimits(); self.client_factory = client_factory
        self.native = self.robo._backend.toolkit; self.env = self.native._primitives.env
        # Observers identical in both conditions; no native motion or feedback function is replaced.
        self.history = RealHistory(self.env)
        self.calls_used = 0; self.windows_used = 0; self.forecasts = []
        self._panels = []; self._cell_forecasts = []; self._cell_refusals = []; self._cell_requests = []; self._last_command_targets = None
        self._forecast_in_cell = False
        self.events = self.forecast_out / 'events.jsonl'
        from .offline_diagnostics import observe_stop
        previous_stop = self.robo._stop_episode
        def observed_stop(reason):
            observe_stop(self.forecast_out.parent, reason)
            return previous_stop(reason)
        self.robo._stop_episode = observed_stop
        previous = self.env.step
        def observed_step(action):
            before = int(self.env.get_status()['step'])
            result = previous(action)
            after = int(self.env.get_status()['step'])
            if after == before + 1:
                self._last_command_targets = [v for arm in ('left', 'right') for key in (arm+'_arm_joint_state', arm+'_ee_joint_state') for v in action[key]]
            measured = measured_ee20(result[0]['state']).tolist() if after == before + 1 else None
            self._event(type='actual_control', client_before=before, client_after=after, issued=plain(action),
                        observed_ee20=measured, cached_terminal_observation=after != before + 1)
            return result
        self.env.step = observed_step
        if prediction_enabled:
            # v14.3: a ForecastRobot carries `forecast` as a documented class method (API reference and result
            # types generated from the class); any other robot gets the v14.1 instance attribute.
            if isinstance(self.robo, ForecastRobot):
                self.robo._forecast_toolkit = self
            else:
                self.robo.forecast = self._forecast_request
            # After a forecast request, no real action in the same cell: every stateful native primitive
            # dispatches through _stateful, so one guard covers move_to, set_gripper, home and pi0_pick.
            original_stateful = self.robo._stateful
            def guarded_stateful(tool, kwargs, build):
                if self._forecast_in_cell:
                    name = NATIVE_NAMES.get(tool, tool)
                    self._cell_refusals.append(name)
                    self._event(type='refused_after_forecast', tool=tool, method=name, kwargs=plain(kwargs),
                                forecast_id=self._cell_forecasts[-1] if self._cell_forecasts else None,
                                client_step=int(self.env.get_status()['step']))
                    raise ValueError(REFUSAL.format(tool=name))
                result = original_stateful(tool, kwargs, build)
                update_holding(self._holding, tool, kwargs, getattr(result, 'holding', None))
                if self.prompt_variant in ('v4', 'v5h'):
                    hint = foresight_hint(tool, kwargs, self._holding.get(kwargs.get('arm', 'right'), False))
                    if hint:
                        self._cell_hint = hint
                return result
            self.robo._stateful = guarded_stateful

    # -- bookkeeping --------------------------------------------------------

    def _event(self, **value):
        context = None
        try:
            context = json.loads((self.forecast_out.parent / 'offline_diagnostics/policy_cell.json').read_text())
        except Exception:
            pass
        with self.events.open('a') as stream:
            stream.write(json.dumps(dict(unix=time.time(), monotonic=time.monotonic(), policy_cell=context,
                                         **plain(value)), allow_nan=False) + '\n')

    def _capture(self):
        grips = dict(getattr(self.native._primitives, '_grip_commands', {}))
        return Snapshot.capture(self.env, grips, self._last_command_targets)

    def _home(self):
        return self.native._tools['move_pose'].args[1]

    def execute_tool(self, name, input_dict):
        start = int(self.env.get_status()['step']); first = len(self.robo._ledger)
        self._cell_forecasts = []; self._cell_refusals = []; self._cell_requests = []; self._forecast_in_cell = False; self._cell_hint = None
        if self.prompt_variant == 'v2' and self.prediction_enabled and not self._example_attached and name == 'python':
            from .forecast_prompt import example_panels
            self._panels.extend(example_panels()); self._example_attached = True
        result = super().execute_tool(name, input_dict)
        end = int(self.env.get_status()['step'])
        if self._cell_hint:
            result.result['foresight'] = self._cell_hint
        unrendered = [r for r in self._cell_requests if r.result is None]
        if unrendered:
            result.result['forecast_note'] = (f'{len(unrendered)} forecast request(s) were created but never rendered: '
                                              'use `with robo.forecast(hold_s=...) as f:` so the forecast renders when the block ends')
        calls = [x.to_dict() for x in self.robo._ledger.records[first:]]
        self._label_decisions(calls, bool(self._cell_forecasts))
        for fid in self._cell_forecasts:
            self._pending_decisions[fid] = dict(cells=0)
        self._event(type='native_tool', tool=name, arguments=input_dict, client_before=start, client_after=end,
                    native_calls=calls, forecasts_in_cell=list(self._cell_forecasts), refused_after_forecast=list(self._cell_refusals),
                    output={k: v for k, v in result.result.items() if k != 'images'}, image_names=result.result.get('images'))
        return result

    def _label_decisions(self, calls, had_forecast):
        """Item 3: write forecast_NNN/decision.json once the following cells show what the model did (at most three cells later)."""
        for fid, info in list(self._pending_decisions.items()):
            info['cells'] += 1
            verdict = decide(self._plan_calls.get(fid) or [], calls, had_forecast)
            if verdict is None and info['cells'] < 3:
                continue
            if verdict is None:
                verdict = dict(decision='no_real_action_after', real_calls=0)
            verdict.update(forecast_id=fid, cells_later=info['cells'], version=ALIGNMENT_VERSION,
                           executed=[dict(tool=x['tool'], kwargs=x.get('kwargs'), summary=x.get('summary')) for x in calls if x.get('stateful')][:6])
            try:
                (self.forecast_out / f"forecast_{int(fid[1:]):03d}" / 'decision.json').write_text(json.dumps(plain(verdict), indent=1, default=str) + '\n')
            except Exception as error:  # noqa: BLE001 - a label must never break a cell
                verdict['write_error'] = f'{type(error).__name__}: {error}'
            self._event(type='forecast_decision', **verdict)
            del self._pending_decisions[fid]

    def _attach_images(self, result, moved, extra):
        out = super()._attach_images(result, moved, extra)
        pending, self._panels = self._panels, []
        for name, png in pending:
            out.images.append(png)
            out.result.setdefault('images', []).append(name)
        return out

    # -- model-facing calls (instance attributes of robo) ---------------------

    def _forecast_request(self, hold_s=0.0, reason=None):
        return ForecastRequest(self, hold_s, reason)

    def _forecast(self, plan, hold_s=0.0, reason=None):
        """Render ``plan`` plus ``hold_s`` of holding still; returns (Forecast, frames) and records a ledger row."""
        if not isinstance(plan, Plan) or plan._toolkit is not self:
            raise ValueError('internal: forecast needs a plan recorded by robo.forecast')
        try:
            hold = float(hold_s)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'hold_s must be seconds >= 0, got {hold_s!r}') from exc
        if not math.isfinite(hold) or hold < 0:
            raise ValueError(f'hold_s must be seconds >= 0, got {hold_s!r}')
        if reason is not None and not isinstance(reason, str):
            raise ValueError('reason must be a short string or None')
        started = time.perf_counter(); before = int(self.env.get_status()['step'])
        self.calls_used += 1; index = self.calls_used; forecast_id = f'f{index:03d}'
        directory = self.forecast_out / f'forecast_{index:03d}'; directory.mkdir(exist_ok=False)
        (directory / 'request.json').write_text(json.dumps(dict(
            forecast_id=forecast_id, anchor_step=plan.anchor_step, calls=plan.calls, hold_s=hold, reason=reason,
            planned=[repr(x) for x in plan.steps]), indent=2) + '\n')
        from . import snapshot as _snapshot
        if _snapshot.enabled() and os.environ.get('PYRUALEAN_DIAGNOSTIC_DIR'):
            try:   # v15: the simulator snapshots this anchor before its next action; nothing here reaches the model
                _snapshot.request(Path(os.environ['PYRUALEAN_DIAGNOSTIC_DIR']).parent, plan.anchor_step, forecast_id)
            except Exception:
                pass
        # One non-stateful ledger row per forecast, like every other library call (calls.jsonl, diagnostics).
        record = self.robo._ledger.open('forecast', dict(hold_s=hold, calls=len(plan.calls), reason=reason), stateful=False)
        fields = dict(available=False, error=None, anchor_step=int(plan.anchor_step), actions_s=0.0, hold_requested_s=hold,
                      covered_s=0.0, truncated=False, calls=(), timestamps_s=(), images=())
        frames_out = None; compiled = None; snapshot = None; hashes = []; windows_records = []; limiting = []; model_id = None; zoom = None
        try:
            if self.finish is not None or self.turn_budget_exhausted:
                raise Unavailable('the episode is over; no forecast')
            if index > self.limits.max_calls:
                raise Unavailable(f'forecast allowance exhausted ({self.limits.max_calls} per episode)')
            snapshot = self._capture()
            if snapshot.fingerprint != plan.anchor.fingerprint:
                raise Unavailable('the robot moved inside this forecast block before it rendered; put real actions before the block and forecast from the new state')
            home = self._home(); remaining_windows = self.limits.max_windows - self.windows_used
            if remaining_windows < 1:
                raise Unavailable(f'forecast window allowance exhausted ({self.limits.max_windows} windows per episode)')
            if plan.calls:
                calls = list(plan.calls)
                base = compile_fragment(snapshot, calls, home, max_horizon_s=self.limits.max_horizon_s, window_budget=remaining_windows)
                actions_controls = int(base.metadata['available_condition_controls'])
                if hold > 0:
                    until = min(actions_controls/25 + hold, self.limits.max_horizon_s)
                    if until*25 > actions_controls + 1e-9:
                        calls.append(dict(method='hold_last_target', kwargs=dict(until_s=until), id='hold'))
                compiled = compile_fragment(snapshot, calls, home, max_horizon_s=self.limits.max_horizon_s, window_budget=remaining_windows)
                fields['actions_s'] = actions_controls/25
            else:
                if hold <= 0:
                    raise Unavailable('an empty plan needs hold_s > 0 (forecast the scene holding still) or planned calls')
                duration = min(hold, self.limits.max_horizon_s)
                compiled = compile_prefix(snapshot, [dict(method='hold_current_pose', kwargs=dict(duration_s=duration), id='hold')],
                                          duration, home, max_horizon_s=self.limits.max_horizon_s)
            windows = len(compiled.ee20) // 32
            if self.windows_used + windows > self.limits.max_windows:
                raise Unavailable('forecast window allowance insufficient for this plan; shorten it or the hold')
            self.windows_used += windows
            (directory / 'plan.json').write_text(json.dumps(dict(plan_id=compiled.plan_id, snapshot_hash=snapshot.fingerprint,
                calls=compiled.spec, **compiled.metadata), indent=2) + '\n')
            np.savez_compressed(directory / 'plan.npz', joint14=compiled.joint_targets, ee20=compiled.ee20)
            if self.planner_only:
                raise _PlannerOnly(compiled, windows)
            client = self.client_factory(self.acwm_config)
            cap = getattr(client, 'cap', None) or client.health()
            first_offset = int(cap['output_offsets'][0])
            if int(compiled.covered_controls) < first_offset:
                self.windows_used -= windows
                raise Unavailable(f'the planned controls cover less than the model\'s first frame ({first_offset/25:.2f} s); '
                                  'add a hold_s or more actions, or act directly')
            frames, windows_records = client.predict(snapshot, compiled, self.history, directory / 'service')
            meta = json.loads((directory / 'service' / 'metadata.json').read_text()); offsets = list(meta['display_offsets'])
            covered = int(compiled.covered_controls); actions_end = round(fields['actions_s'] * 25)
            chosen = choose_frames(offsets, actions_end, self.limits.panels_per_camera)
            names = []
            for camera in CAMS:
                stride = client.cap['output_offsets'][0]
                _tool.export_video(directory / (camera + '_prediction.mp4'), frames[camera], fps=25/stride)
                raw = render_grid([frames[camera][i] for i in chosen], [offsets[i] for i in chosen], actions_end)
                (directory / (camera + '_panel.png')).write_bytes(raw)
                name = f'{camera}_SYNTHETIC_{forecast_id}'; names.append(name); hashes.append(hashlib.sha256(raw).hexdigest())
                self._panels.append((name, raw))
            if self.prompt_variant in ZOOM_VARIANTS:
                zoom = dict(image=None, window_rc=None)
                try:
                    target = zoom_target(plan.calls)
                    if target is None:
                        raise ValueError('no move_to target in the plan')
                    head = frames['cam_head']; pixel = project_head(target, np.asarray(head[0]).shape[:2])
                    t_last = (offsets[len(head) - 1] if len(offsets) >= len(head) else offsets[-1]) / 25
                    raw, window = render_zoom(head[0], head[-1], pixel, t_last)
                    name = f'cam_head_SYNTHETIC_zoom_{forecast_id}'
                    (directory / 'cam_head_zoom.png').write_bytes(raw)
                    names.append(name); hashes.append(hashlib.sha256(raw).hexdigest()); self._panels.append((name, raw))
                    zoom.update(image=name, target_xyz=target, pixel_rc=[round(pixel[0], 1), round(pixel[1], 1)], window_rc=window,
                                last_frame_s=t_last)
                except Exception as error:  # noqa: BLE001 - the zoom image never breaks a forecast
                    zoom.update(error=f'{type(error).__name__}: {error}')
            current = self._capture()
            if current.fingerprint != snapshot.fingerprint:
                raise RuntimeError('Real state changed during forecast; discard output')
            requested_total = fields['actions_s'] + hold
            covered_s = covered/25
            limiting = list(compiled.metadata.get('limiting_reasons') or compiled.metadata.get('cutoff_reasons') or [])
            if covered_s + 1e-9 < requested_total and 'model_horizon_limit' not in limiting:
                limiting.append('model_horizon_limit')
            coverage = {c['source_instruction']['id']: c.get('coverage') for c in compiled.metadata.get('source_instruction_coverage', [])}
            calls_out = []
            for i, step in enumerate(plan.steps):
                word = COVERAGE_WORDS.get(coverage.get(f'call_{i+1}'), 'not_covered')
                if isinstance(step, PlannedMove):
                    calls_out.append(ForecastCall('move_to', bool(step.reachable), step.ik_error,
                                                  int(step.nominal_actions) if step.reachable else 0,
                                                  word if step.reachable else 'nothing_would_move'))
                else:
                    calls_out.append(ForecastCall('set_gripper', True, None, int(step.nominal_actions_max), word))
            if 'hold' in coverage:
                calls_out.append(ForecastCall('hold', None, None, None, COVERAGE_WORDS.get(coverage['hold'], 'not_covered')))
            fields.update(available=True, covered_s=covered_s,
                          truncated=bool(compiled.metadata.get('truncated')) or covered_s + 1e-9 < requested_total,
                          calls=tuple(calls_out), timestamps_s=tuple(round(offsets[i]/25, 4) for i in chosen), images=tuple(names))
            model_id = client.cap['model_id']
            frames_out = dict(timestamps_s=[off/25 for off in offsets], **{c: [np.asarray(x, dtype=np.uint8) for x in frames[c]] for c in CAMS})
            try:
                alignment = alignment_artifacts(directory, self.env, snapshot, frames, offsets, compiled, windows, first_offset, forecast_id)
            except Exception as error:  # noqa: BLE001 - alignment records never break a forecast
                alignment = dict(alignment_error=f'{type(error).__name__}: {error}')
            self._plan_calls[forecast_id] = list(plan.calls)
            (directory / 'result.json').write_text(json.dumps(dict(forecast_id=forecast_id, **asdict(Forecast(**fields)),
                limiting_reasons=limiting, model_id=model_id, panel_sha256=hashes, windows=windows_records,
                plan_id=compiled.plan_id, snapshot_hash=snapshot.fingerprint, synthetic_evidence=True, no_actions_issued=True, **alignment,
                **({'zoom': zoom} if zoom is not None else {})),
                indent=2, default=str) + '\n')
        except _PlannerOnly as only:
            # Condition P (prepared, not run): the planner fields and the coverage, no world-model call, no frames, no windows spent.
            self.windows_used -= only.windows
            calls_out, covered_s, limiting = planned_calls(plan, only.compiled, fields['actions_s'], hold)
            fields.update(available=True, covered_s=covered_s, truncated=covered_s + 1e-9 < fields['actions_s'] + hold,
                          calls=tuple(calls_out), timestamps_s=(), images=())
            self._plan_calls[forecast_id] = list(plan.calls)
            (directory / 'result.json').write_text(json.dumps(dict(forecast_id=forecast_id, **asdict(Forecast(**fields)),
                limiting_reasons=limiting, plan_id=only.compiled.plan_id, snapshot_hash=snapshot.fingerprint, planner_only=True,
                frames_rendered=False, no_actions_issued=True), indent=2, default=str) + '\n')
        except RuntimeError as error:
            record.error = f'{type(error).__name__}: {error}'; record.elapsed_s = time.perf_counter() - started
            raise
        except Exception as error:
            fields['error'] = f'{type(error).__name__}: {error}'
            if 'fit the current allowance' in str(error) or 'native_action_allowance' in str(getattr(error, 'details', '')):
                fields['error'] = ('the remaining native action allowance (step_limit minus the current step) is shorter than the '
                                   'planned controls; plan fewer actions or act directly')
            (directory / 'failure.json').write_text(json.dumps(dict(error=fields['error'], details=getattr(error, 'details', None)),
                                                               indent=2, default=str) + '\n')
        after = int(self.env.get_status()['step'])
        if after != before:
            raise RuntimeError('Forecast unexpectedly advanced the simulator')
        value = Forecast(**fields)
        record.ok = True; record.elapsed_s = time.perf_counter() - started
        record.summary = dict(available=value.available, covered_s=value.covered_s, actions_s=value.actions_s, hold_s=hold,
                              truncated=value.truncated, calls=len(plan.calls), error=value.error)
        self._forecast_in_cell = True   # success or failure: no real action for the rest of this cell
        self._event(type='forecast', forecast_id=forecast_id, directory=str(directory), available=value.available,
                    error=value.error, anchor_step=plan.anchor_step, calls=plan.calls, planned=[repr(x) for x in plan.steps],
                    hold_s=hold, reason=reason, plan_id=getattr(compiled, 'plan_id', None),
                    covered_controls=getattr(compiled, 'covered_controls', 0), actions_s=value.actions_s,
                    covered_s=value.covered_s, truncated=value.truncated, images=list(value.images), report=asdict(value),
                    limiting_reasons=limiting, model_id=model_id, elapsed_s=time.perf_counter()-started, windows_used_total=self.windows_used)
        self.forecasts.append(dict(forecast_id=forecast_id, available=value.available, anchor_step=plan.anchor_step))
        self._cell_forecasts.append(forecast_id)
        return value, frames_out


__all__ = ['VERSION', 'ALIGNMENT_VERSION', 't_canvas', 'alignment_artifacts', 'decide', 'Plan', 'PlannedMove', 'PlannedGripper', 'Forecast', 'ForecastCall', 'ForecastRequest', 'ForecastRobot',
           'NativeForecastToolkit', 'Unavailable', 'HINTS', 'foresight_hint', 'update_holding', 'choose_frames', 'render_grid',
           'ForecastRobotV6', 'ForecastRobotV7', 'zoom_target', 'project_head', 'render_zoom', 'planned_calls']
