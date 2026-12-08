"""Deterministic right-arm EE tracking diagnostic; dry-run is the default.

This is a generated Cartesian reference, not a policy evaluation. The same
bounded Piper IK and joint interpolation as the evaluation client are used.
Hardware execution is restricted to an evaluator-owned Client process. A
saved plan must match live starting feedback before any command is published.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.agilex_eval_client.eef_trajectory import rot6d_to_matrix
from tools.agilex_eval_client.piper_ik import PiperIK, PIPER_DEFAULT_LOWER, PIPER_DEFAULT_UPPER
from tools.agilex_eval_client.replay import validate_joint14
from tools.agilex_eval_client.trajectory import plan_joint_chunk


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def rotation_error(a, b):
    return float(np.degrees(np.arccos(np.clip((np.trace(np.asarray(a).T @ b) - 1) / 2, -1, 1))))


def _finite(value, shape, label):
    a = np.asarray(value, dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(label + ' has invalid shape or nonfinite values')
    return a


def generate_reference(origin, *, center_offset=(.14, 0., .04), amplitude_m=.02,
                       speeds_m_s=(.02, .05, .10), dt=.1, approach_s=6., dwell_s=.6):
    """Quintic stop-to-stop axes, equal geometry at each requested peak speed.

    At a 10Hz reference rate, duration rounding and discretization reduce the
    actual sampled speed. Both requested and achieved speeds are reported.
    """
    origin = _finite(origin, (3,), 'origin')
    offset = _finite(center_offset, (3,), 'center offset')
    if not .002 <= amplitude_m <= .03 or np.linalg.norm(offset) > .15:
        raise ValueError('test amplitude must be 2..30mm and center offset <=150mm')
    if not speeds_m_s or any(not math.isfinite(v) or not .005 <= v <= .12 for v in speeds_m_s):
        raise ValueError('requested speeds must be 5..120mm/s')
    if dt != .1 or not math.isfinite(approach_s) or approach_s < 4. or not .5 <= dwell_s <= 5.:
        raise ValueError('use 10Hz references, approach >=4s, dwell .5..5s')
    rows = []
    previous = origin.copy()

    def append(xyz, label, **meta):
        rows.append(dict(index=len(rows), timeSec=(len(rows) + 1) * dt,
                         rightXyzM=np.asarray(xyz).tolist(), segment=label, **meta))

    def hold(label, seconds, **meta):
        for _ in range(int(math.ceil(seconds / dt - 1e-9))):
            append(previous, label, phase='hold', **meta)

    def move(target, label, duration, **meta):
        nonlocal previous
        count = max(4, int(math.ceil(duration / dt - 1e-9)))
        start = previous.copy()
        for i in range(1, count + 1):
            u = i / count
            blend = 10*u**3 - 15*u**4 + 6*u**5
            append(start + (target - start) * blend, label, phase='move', **meta)
        previous = target.copy()

    hold('initial_hold', 2.)
    center = origin + offset
    move(center, 'approach', approach_s)
    hold('center_hold', 1.)
    for speed in speeds_m_s:
        for axis, name in enumerate('xyz'):
            label = '%s_%03dmm_s' % (name, round(speed * 1000))
            for leg, displacement in enumerate((amplitude_m, 0., -amplitude_m, 0.)):
                target = center.copy(); target[axis] += displacement
                move(target, label + '_move', 1.875 * amplitude_m / speed,
                     axis=name, leg=leg, requestedPeakSpeedMsec=speed)
                hold(label + '_settle', dwell_s, axis=name, leg=leg,
                     requestedPeakSpeedMsec=speed)
    move(origin, 'return_to_start', approach_s)
    hold('final_hold', 2.)
    return rows


def build_plan(snapshot, *, max_ik_position_m=.002, max_joint_speed_rad_s=1.5, **reference_options):
    start = validate_joint14(snapshot['joint14'], 'live starting joints')
    eef = _finite(snapshot['eef20'], (20,), 'live EEF20')
    rotation = rot6d_to_matrix(eef[13:19])
    solver = PiperIK(PIPER_DEFAULT_LOWER, PIPER_DEFAULT_UPPER,
                     max_position_error_m=max_ik_position_m)
    if not 0 < max_ik_position_m <= .01 or not 0 < max_joint_speed_rad_s <= 2.:
        raise ValueError('invalid diagnostic IK or joint-speed budget')
    fk_xyz, fk_r = solver.forward(start[7:13])
    frame_error = float(np.linalg.norm(fk_xyz - eef[10:13]))
    if frame_error > .003 or rotation_error(fk_r, rotation) > 1.:
        raise ValueError('native right EE and measured-joint FK do not match; frame/timing check failed')
    rows = generate_reference(eef[10:13], **reference_options)
    targets = []; seed = start[7:13].copy()
    for row in rows:
        # Retain the exact starting command during the baseline and at the end.
        if row['segment'] in ('initial_hold', 'final_hold') or (
                row['segment'] == 'return_to_start' and np.linalg.norm(np.array(row['rightXyzM']) - eef[10:13]) < 1e-10):
            q = start[7:13].copy()
        elif targets and row['phase'] == 'hold':
            q = seed.copy()
        else:
            result = solver.solve(row['rightXyzM'], rotation, seed)
            q = np.array(result.joints)
        achieved, achieved_r = solver.forward(q)
        pos_error = float(np.linalg.norm(achieved - row['rightXyzM']))
        angle_error = rotation_error(achieved_r, rotation)
        if pos_error > max_ik_position_m + 1e-12 or angle_error > 3.:
            raise ValueError('diagnostic IK residual too large at waypoint %d: %.3fmm / %.3fdeg' %
                             (row['index'], pos_error*1000, angle_error))
        target = start.copy(); target[7:13] = q
        validate_joint14(target)
        targets.append(target); seed = q.copy()
        row.update(rightRotation=rotation.tolist(), rightJoint7=target[7:].tolist(),
                   ikXyzM=achieved.tolist(), ikRotation=achieved_r.tolist(),
                   ikPositionErrorMm=pos_error*1000, ikRotationErrorDeg=angle_error)
    trajectory = plan_joint_chunk(targets, start, action_dt=.1, interp_factor=5,
                                   blend_steps=5, smooth_gripper=False)
    commands = []
    for p in trajectory.points:
        q = np.array(p.positions)
        if not np.allclose(q[:7], start[:7], rtol=0, atol=1e-15) or q[13] != start[13]:
            raise ValueError('diagnostic must keep left target and right gripper unchanged')
        xyz, rot = solver.forward(q[7:13])
        commands.append(dict(time_from_start=p.time_from_start, rightJoint7=q[7:].tolist(),
                             rightXyzM=xyz.tolist(), rightRotation=rot.tolist(),
                             waypointIndex=p.model_step, completesWaypoint=p.completes_model_step,
                             segment=rows[p.model_step]['segment']))
    qs = np.array([start[7:13]] + [p['rightJoint7'][:6] for p in commands])
    times = np.r_[0., [p['time_from_start'] for p in commands]]
    rates = np.abs(np.diff(qs, axis=0)) / np.diff(times)[:, None]
    max_rate = float(rates.max())
    if max_rate > max_joint_speed_rad_s:
        ci, ji = np.unravel_index(np.argmax(rates), rates.shape)
        raise ValueError('planned joint speed %.3frad/s exceeds diagnostic budget %.3f at %s waypoint %d J%d; reduce amplitude/speed or choose another center' %
                         (max_rate, max_joint_speed_rad_s, commands[ci]['segment'], commands[ci]['waypointIndex'], ji+1))
    xyzs = np.array([p['rightXyzM'] for p in commands])
    velocity = np.linalg.norm(np.diff(np.vstack([eef[10:13], xyzs]), axis=0), axis=1) / np.diff(times)
    segments = {}
    for i, p in enumerate(commands):
        value = segments.setdefault(p['segment'], dict(samples=0, maxCommandSpeedMmSec=0., firstTimeSec=p['time_from_start']))
        value['samples'] += 1
        value['lastTimeSec'] = p['time_from_start']
        value['maxCommandSpeedMmSec'] = max(value['maxCommandSpeedMmSec'], float(velocity[i]*1000))
    return dict(schemaVersion=1, kind='right_ee_tracking_diagnostic', policyInferenceUsed=False,
                publishedArm='right', untouched=['left_arm', 'grippers', 'base'],
                sourceFrame='native_per_arm_base', createdAt=time.time(), initialSnapshot=snapshot,
                startRightJoint7=start[7:].tolist(),
                options=dict(reference_options, max_ik_position_m=max_ik_position_m,
                             max_joint_speed_rad_s=max_joint_speed_rad_s),
                referenceFrequencyHz=10, commandFrequencyHz=50, interpolationFactor=5,
                rotationMode='fixed_initial_native_orientation', waypoints=rows, commands=commands,
                summary=dict(waypoints=len(rows), commands=len(commands), plannedDurationSec=trajectory.duration,
                             maxIKPositionErrorMm=max(r['ikPositionErrorMm'] for r in rows),
                             maxIKRotationErrorDeg=max(r['ikRotationErrorDeg'] for r in rows),
                             maxJointSpeedRadSec=max_rate, maxJointCommandStepRad=float(np.abs(np.diff(qs, axis=0)).max()),
                             boundsMinM=xyzs.min(axis=0).tolist(), boundsMaxM=xyzs.max(axis=0).tolist(),
                             maxCommandSpeedMmSec=float(velocity.max()*1000), segments=segments,
                             collisionValidationPerformed=False, hardwareExecutionValidated=False,
                             physicalBoundsRelaxed=False, framePositionErrorMm=frame_error*1000))


def validate_start(plan, snapshot, *, now=None, max_age_s=.25):
    now = time.time() if now is None else now
    stamps = [snapshot.get('capturedAt')]
    if 'poseStamps' in snapshot:
        stamps.extend(snapshot['poseStamps'].get(side) for side in ('left', 'right'))
    if any(isinstance(s, bool) or not isinstance(s, (int, float)) or not math.isfinite(s)
           or not -.1 <= now - s <= max_age_s for s in stamps):
        raise ValueError('live starting feedback is stale or has invalid timestamps')
    expected = np.array(plan['initialSnapshot']['joint14'])
    actual = validate_joint14(snapshot['joint14'])
    if np.max(np.abs(actual[[0,1,2,3,4,5,7,8,9,10,11,12]] - expected[[0,1,2,3,4,5,7,8,9,10,11,12]])) > .02:
        raise ValueError('starting joints changed since dry-run; prepare a new plan')
    for off in (0, 10):
        a = snapshot['eef20']; b = plan['initialSnapshot']['eef20']
        if np.linalg.norm(np.array(a[off:off+3]) - b[off:off+3]) > .002 or rotation_error(
                rot6d_to_matrix(a[off+3:off+9]), rot6d_to_matrix(b[off+3:off+9])) > 1.:
            raise ValueError('starting EE changed since dry-run; prepare a new plan')
    if np.max(np.abs(actual[[6,13]] - expected[[6,13]])) > .001:
        raise ValueError('gripper feedback changed since dry-run')


def compute_results(plan, records, feedback):
    from tools.agilex_eval_client.ee_tracking_metrics import analyze_tracking
    # Subscribers may continue appending while the report is computed. Freeze
    # one cohort so timestamps, positions and rotations always have equal length.
    poses = list(feedback.poses['right'])
    measurements = ([p['ts'] for p in poses], [p['xyz'] for p in poses], [p['rotation'] for p in poses])
    output = {'policyInferenceUsed': False, 'hardwareFeedbackSource': '/puppet/end_pose_right',
              'nativeFeedbackIsExternalMetrology': False, 'comparisons': {}}
    for kind in ('original_model_target', 'ik_target', 'command_fk'):
        selected = records if kind == 'command_fk' else [r for r in records if r['completesWaypoint']]
        times, xyz, rotations, labels = [], [], [], []
        for r in selected:
            row = r if kind == 'command_fk' else plan['waypoints'][r['waypointIndex']]
            times.append(r['ts']); labels.append(row['segment'])
            prefix = 'ik' if kind == 'ik_target' else 'right'
            xyz.append(row[prefix+'XyzM']); rotations.append(row[prefix+'Rotation'])
        output['comparisons'][kind] = analyze_tracking(times, xyz, rotations, *measurements,
                                                       target_kind=kind, segments=labels)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', default=os.environ.get('ROBOT_EVAL_PACKAGE'))
    parser.add_argument('--plan-file')
    parser.add_argument('--snapshot-file', help='offline dry-run input only; never used for live execute checks')
    parser.add_argument('--center-offset-m', nargs=3, type=float, default=[.14, 0., .04])
    parser.add_argument('--amplitude-m', type=float, default=.02)
    parser.add_argument('--speeds-mm-s', nargs='+', type=float, default=[20., 50., 100.])
    parser.add_argument('--capture-seconds', type=float, default=3.)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--execute-actions', action='store_true')
    mode.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    if not args.output_dir or not math.isfinite(args.capture_seconds) or not .5 <= args.capture_seconds <= 30:
        parser.error('output-dir and capture-seconds in [.5,30] required')
    if args.execute_actions and (not args.plan_file or args.snapshot_file):
        parser.error('execute requires a saved plan and fresh live feedback, never --snapshot-file')
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    # Do not overwrite either a prior diagnostic result or a formal package.
    if (out/'ee_tracking_result.json').exists() or (out/'feedback.jsonl').exists():
        parser.error('use a fresh output directory')
    feedback = None
    result = dict(status='preparing', executeActions=args.execute_actions, hardwareCommandsPublished=0,
                  policyInferenceUsed=False, startedAt=time.time())
    records = []
    try:
        prepared = None
        if args.plan_file:
            plan_bytes = Path(args.plan_file).read_bytes()
            prepared = json.loads(plan_bytes)
            # Rebuild before subscribing: IK work must not delay fresh native
            # feedback or leave queued pre-plan messages at execution startup.
            plan = build_plan(prepared['initialSnapshot'], **prepared['options'])
            if plan['commands'] != prepared['commands'] or plan['waypoints'] != prepared['waypoints']:
                raise ValueError('saved plan no longer matches deterministic planner')
            result['preparedPlanSha256'] = hashlib.sha256(plan_bytes).hexdigest()
        if args.snapshot_file:
            snapshot = json.loads(Path(args.snapshot_file).read_text())
        else:
            from tools.agilex_eval_client.ee_tracking_runtime import PassiveFeedback
            feedback = PassiveFeedback(out/'feedback.jsonl')
            feedback.wait_ready(5.)
            deadline = time.monotonic() + args.capture_seconds
            while time.monotonic() < deadline:
                feedback.check_feedback(); time.sleep(.02)
            snapshot = feedback.snapshot()
        save_json(out/'initial_snapshot.json', snapshot)
        if prepared is not None:
            validate_start(prepared, snapshot)
        else:
            plan = build_plan(snapshot, center_offset=args.center_offset_m,
                              amplitude_m=args.amplitude_m, speeds_m_s=[v/1000 for v in args.speeds_mm_s])
        save_json(out/'ee_tracking_plan.json', plan)
        result['planSummary'] = plan['summary']
        if args.execute_actions:
            from tools.agilex_eval_client.ee_tracking_runtime import execute_plan
            # A managed owner must release the existing holder; this tool never
            # sends reset/enable/home nor steals control from the website.
            execution = execute_plan(plan, feedback, out, 'http://127.0.0.1:5054')
            records = execution['publishedCommands']
            result.update(status=execution['status'], hardwareCommandsPublished=len(records))
            save_json(out/'ee_tracking_metrics.json', compute_results(plan, records, feedback))
            if not execution['success']:
                result['error'] = execution.get('error', 'tracking execution did not complete')
                return 1
        else:
            result.update(status='dry_run_ready', liveFeedbackChecked=feedback is not None,
                          measuredTrackingMetrics=None, measuredTrackingNAReason='no_test_motion_published')
        print(json.dumps({k: result[k] for k in ('status', 'hardwareCommandsPublished', 'planSummary')}, ensure_ascii=False), flush=True)
        return 0
    except BaseException as exc:
        result.update(status='failed', error=str(exc), errorType=type(exc).__name__)
        records = getattr(exc, 'tracking_records', records)
        result['hardwareCommandsPublished'] = len(records)
        if feedback is not None and records:
            save_json(out/'ee_tracking_metrics.json', compute_results(plan, records, feedback))
        print('[ee-test] failed: '+str(exc), file=sys.stderr, flush=True)
        return 1
    finally:
        if feedback is not None:
            feedback.close()
        result['finishedAt'] = time.time()
        save_json(out/'ee_tracking_result.json', result)


if __name__ == '__main__':
    raise SystemExit(main())
