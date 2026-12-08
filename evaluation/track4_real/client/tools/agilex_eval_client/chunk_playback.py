"""Local, interruptible playback of absolute joint or EEF chunks.

Images/inference are requested once per chunk. ROS publication happens only
in the caller thread. Model steps and interpolated command samples have
separate traces and counters. No motor enable, home, or fault reset occurs.
"""
from __future__ import annotations

import copy
from collections.abc import Mapping
import hashlib
import json
import math
from numbers import Integral
import time

import numpy as np

from benchmarks.utils.client import build_payload
from .client import ACTION_DIMS, ActionContractError, DriverHealthError, empty_publication, validate_action
from .trajectory import plan_joint_chunk
from .image_history import augment_policy_payload


def _publication(publisher):
    value = dict(publisher.publication) if publisher is not None else empty_publication()
    return {**value, 'executed': bool(value['commandPairPublished']),
            'executedMeaning': 'ROS command pair published; hardware execution/arrival not acknowledged'}


def _policy_metadata(response):
    if not isinstance(response, Mapping):
        return None
    return {k: copy.deepcopy(v) for k, v in response.items()
            if k not in ('actions', 'inferenceMetadata')}


def _write(handle, record):
    handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
    handle.flush()


def wait_until(deadline, publisher, *, clock=time.monotonic, sleep=time.sleep):
    while True:
        if publisher is not None:
            publisher.check_health()
        remaining = deadline - clock()
        if remaining <= 0:
            return
        sleep(min(0.01, remaining))


def _initial_anchor(state, metadata):
    validate_action(state, 'joint')
    lower, upper = np.asarray(metadata.get('clipLower')), np.asarray(metadata.get('clipUpper'))
    if (lower.shape != (14,) or upper.shape != (14,) or lower.dtype.kind not in 'fiu'
            or upper.dtype.kind not in 'fiu' or not np.isfinite(lower).all()
            or not np.isfinite(upper).all() or not (lower < upper).all()):
        raise ActionContractError('chunk interpolation requires explicit physical joint bounds')
    # Small sensor offsets may put measured zero just outside a physical bound.
    # Use the SAME advertised physical bounds as the adapter, not a new limit.
    return np.clip(np.asarray(state, dtype=float), lower, upper).tolist()


def execute_chunked_rollout(client, reader, publisher, trace, command_trace, *,
                            instruction, max_steps, control_frequency, interp_factor=5,
                            blend_steps=20, chunk_trace=None, eef_joint_bridge=None, time_scale=1.0,
                            execution_steps=None, initial_blend_steps=None,
                            initial_observation_prediction=None,
                            clock=time.monotonic, wall=time.time, sleep=time.sleep):
    mode = client.server_metadata.get('representation')
    if mode not in ACTION_DIMS:
        raise ActionContractError('unsupported chunk action representation')
    if eef_joint_bridge is not None and mode != 'eef':
        raise ActionContractError('Piper EEF joint bridge requires an EEF policy')
    command_mode = 'joint' if eef_joint_bridge is not None else mode
    waypoint_only = (interp_factor == 1 and blend_steps == 0
                     and initial_blend_steps in (None, 0))
    if waypoint_only:
        playback_mode = ('eef_joint_ik_waypoints' if eef_joint_bridge is not None
                         else 'eef_waypoints' if mode == 'eef' else 'joint_waypoints')
    else:
        playback_mode = ('eef_joint_ik_piper_interp' if eef_joint_bridge is not None
                         else 'eef_slerp' if mode == 'eef' else 'piper_interp')
    if mode == 'eef':
        from .eef_trajectory import canonicalize_eef20, plan_eef_chunk
        planner = plan_eef_chunk
    else:
        planner = plan_joint_chunk
    dt = float(client.server_metadata['action_dt'])
    if not math.isclose(dt, 1.0 / control_frequency, rel_tol=1e-6, abs_tol=1e-9):
        raise ActionContractError('configured waypoint frequency differs from server action_dt')
    if isinstance(time_scale, bool) or not np.isfinite(time_scale) or time_scale < 1:
        raise ActionContractError('playback time scale must be finite and >= 1 (slowing only)')
    if execution_steps is not None and (isinstance(execution_steps, bool)
            or not isinstance(execution_steps, Integral) or execution_steps <= 0):
        raise ActionContractError('chunk execution steps must be a positive integer or None')
    if initial_blend_steps is not None and (isinstance(initial_blend_steps, bool)
            or not isinstance(initial_blend_steps, Integral) or initial_blend_steps < 0):
        raise ActionContractError('initial blend steps must be a nonnegative integer or None')
    execution_steps = int(execution_steps) if execution_steps is not None else None
    initial_blend_steps = int(initial_blend_steps) if initial_blend_steps is not None else None
    playback_dt = dt * float(time_scale)
    if publisher is not None:
        publisher.configure_publish_frequency(interp_factor / playback_dt)
    instruction_hash = hashlib.sha256(instruction.encode()).hexdigest()
    completed, commands, chunk_number = 0, 0, 0
    last_target, response, point, state = None, None, None, None
    measured_joints = bridge_plan = None
    selected_count = discarded_count = current_blend = None
    pending_observation = copy.deepcopy(initial_observation_prediction)
    started = clock()
    if pending_observation is not None:
        print(f'[client] T1 phase=execute step=0/{max_steps}; 正式执行开始，'
              f'最多执行 {max_steps} 个模型步；观察阶段推理不计入上限', flush=True)
    try:
        while completed < max_steps:
            response, point, state = None, None, None
            measured_joints = bridge_plan = None
            selected_count = discarded_count = current_blend = None
            client.last_action = client.last_response = None
            def read_observation():
                images, state = reader.read(mode)
                joints = reader.read_joint_state() if eef_joint_bridge is not None else None
                return images, state, joints
            if pending_observation is not None:
                if publisher is not None:
                    publisher.publication = empty_publication()
                    publisher.check_health()
                state = pending_observation['state']
                measured_joints = pending_observation.get('measuredJoints')
                response = pending_observation['response']
                observed_at = pending_observation['observedAt']
                request_duration = pending_observation['requestDurationSec']
                feedback_evidence = pending_observation.get('observationFeedback')
                client.last_response = copy.deepcopy(response)
                observation_source = 't1_final_color_retained'
                pending_observation = None
            else:
                if publisher is not None:
                    publisher.publication = empty_publication()
                    images, state, measured_joints = publisher.run_checked(read_observation)
                else:
                    images, state, measured_joints = read_observation()
                observed_at = wall()
                feedback_evidence = getattr(reader, 'feedback_evidence', lambda: None)()
                payload = build_payload(head=images['head'], left_wrist=images['left_wrist'],
                                        right_wrist=images['right_wrist'], prompt=instruction, state=state)
                payload = augment_policy_payload(reader, payload)
                request_start = clock()
                response = client.predict_chunk(payload)
                request_duration = clock() - request_start
                observation_source = 'current_camera_observation'
            # predict_chunk validates the complete wire response first. Only
            # its selected original-waypoint prefix is planned/executed; the
            # unused suffix must never survive into the next observation.
            predicted_count = len(response['actions'])
            selected_count = min(predicted_count, max_steps - completed,
                                 execution_steps if execution_steps is not None else predicted_count)
            discarded_count = predicted_count - selected_count
            replan = completed + selected_count < max_steps
            current_blend = (initial_blend_steps if chunk_number == 0 and initial_blend_steps is not None
                             else blend_steps)
            # Persist the complete model output BEFORE planning/publication.
            # A firmware fault during the first bridge can otherwise leave no
            # original action or observation in the model-step trace at all.
            if chunk_trace is not None:
                _write(chunk_trace, {
                    'ts': wall(), 'event': 'inference_chunk_received',
                    'chunk': chunk_number + 1, 'modelStepOffset': completed,
                    'interface': mode, 'uri': client.server_url,
                    'instruction': instruction, 'instructionSha256': instruction_hash,
                    'state': state, 'observationCapturedAt': observed_at,
                    'observationSource': observation_source,
                    'measuredJoints': measured_joints,
                    'observationFeedback': feedback_evidence,
                    'rawActions': response['actions'],
                    'selectedModelStepCount': selected_count,
                    'discardedModelStepCount': discarded_count,
                    'chunkExecutionSteps': execution_steps,
                    'recedingHorizonEnabled': execution_steps is not None,
                    'replanAfterSelectedPrefix': replan,
                    'boundaryBlendSteps': current_blend,
                    'policyResponse': _policy_metadata(response),
                    'inferenceMetadata': response.get('inferenceMetadata'),
                    'requestDurationSec': request_duration,
                    'driverFeedback': publisher.health.feedback_snapshot() if publisher is not None else None,
                    'commandPublished': False, 'executed': False,
                    'executedMeaning': 'received model output only; no commands published by this record',
                })
            # Truncate ORIGINAL model waypoints, before interpolation/blending.
            actions = response['actions'][:selected_count]
            if eef_joint_bridge is not None:
                bridge_plan = eef_joint_bridge.prepare(actions, state, measured_joints,
                                                       start_joints=last_target)
                first_anchor = list(bridge_plan.start_joints)
                plan = plan_joint_chunk(bridge_plan.joint_actions, first_anchor, action_dt=playback_dt,
                                        interp_factor=interp_factor, blend_steps=current_blend)
                if chunk_trace is not None:
                    _write(chunk_trace, {
                        'ts': wall(), 'event': 'eef_joint_bridge_planned',
                        'chunk': chunk_number + 1, 'modelStepOffset': completed,
                        'policyInterface': mode, 'commandInterface': command_mode,
                        'selectedModelStepCount': selected_count,
                        'discardedModelStepCount': discarded_count,
                        'replanAfterSelectedPrefix': replan,
                        'boundaryBlendSteps': current_blend,
                        'bridge': bridge_plan.as_dict(),
                        'commandPublished': False, 'executed': False,
                    })
            elif last_target is None:
                first_anchor = (canonicalize_eef20(state).tolist() if mode == 'eef'
                                else _initial_anchor(state, client.server_metadata))
                if mode == 'eef' and any(not 0 <= first_anchor[i] <= 1 for i in (9, 19)):
                    raise ActionContractError('observed EEF gripper must be normalized to [0, 1]')
            else:
                first_anchor = last_target
            if eef_joint_bridge is None:
                plan = planner(actions, first_anchor, action_dt=playback_dt,
                               interp_factor=interp_factor, blend_steps=current_blend)
            chunk_number += 1
            if execution_steps is not None:
                print(f'[client] chunk={chunk_number} predicted={predicted_count} '
                      f'execute_prefix={selected_count} discarded_suffix={discarded_count} '
                      f'boundary_blend_substeps={current_blend} replan={str(replan).lower()}', flush=True)
            chunk_model_offset = completed
            anchor = last_sent = clock()
            previous_planned = 0.0
            chunk_commands = 0
            chunk_lateness = 0.0
            metadata = _policy_metadata(response)
            for point in plan.points:
                # If scheduling slips, extend playback rather than sending a
                # burst of overdue commands. Inference waits never create debt.
                segment = point.time_from_start - previous_planned
                deadline = max(anchor + point.time_from_start, last_sent + segment)
                client.last_action = list(point.positions)
                if publisher is not None:
                    publisher.publication = empty_publication()
                wait_until(deadline, publisher, clock=clock, sleep=sleep)
                if publisher is not None:
                    publisher.publish(point.positions, command_mode)
                    if not publisher.publication['commandPairPublished']:
                        raise ActionContractError('chunk command pair was not fully published')
                last_sent = clock()
                previous_planned = point.time_from_start
                lateness = max(0.0, last_sent - (anchor + point.time_from_start))
                chunk_lateness = max(chunk_lateness, lateness)
                last_target = list(point.positions)
                commands += 1
                chunk_commands += 1
                command = {'ts': wall(), 'commandIndex': commands - 1,
                           'chunk': chunk_number,
                           'modelStep': chunk_model_offset + point.model_step, 'interface': command_mode,
                           'policyInterface': mode, 'commandInterface': command_mode,
                           'chunkModelStep': point.model_step, 'fraction': point.fraction,
                           'boundaryBlendWeight': point.blend_weight,
                           'completesModelStep': point.completes_model_step,
                           'action': last_target, 'plannedChunkTimeSec': point.time_from_start,
                           'scheduleLatenessSec': lateness, 'policyResponse': metadata,
                           **_publication(publisher)}
                _write(command_trace, command)
                if point.completes_model_step:
                    record = {'ts': command['ts'], 'step': completed, 'uri': client.server_url,
                              'interface': command_mode, 'policyInterface': mode,
                              'commandInterface': command_mode, 'instruction': instruction,
                              'instructionSha256': instruction_hash, 'actionDim': ACTION_DIMS[command_mode],
                              'rawActionDim': ACTION_DIMS[mode],
                              'action': last_target, 'rawAction': actions[point.model_step],
                              'state': state, 'stateInterface': mode,
                              'measuredJoints': measured_joints, 'observationCapturedAt': observed_at,
                              'observationFeedback': feedback_evidence,
                              'observationReusedWithinChunk': True,
                              'inferenceMetadata': response.get('inferenceMetadata'),
                              'policyResponse': metadata,
                              'driverFeedback': publisher.health.feedback_snapshot() if publisher is not None else None,
                              'bridgeDiagnostics': (bridge_plan.diagnostics['waypoints'][point.model_step]
                                                    if bridge_plan is not None else None),
                              'trajectory': {'mode': playback_mode, 'chunk': chunk_number,
                                             'rotationInterpolation': ('quaternion_slerp'
                                                 if mode == 'eef' and bridge_plan is None and not waypoint_only else None),
                                             'gripperInterpolation': 'zero_order_hold',
                                             'chunkModelStep': point.model_step,
                                             'interpolationFactor': interp_factor, 'boundaryBlendSteps': current_blend,
                                             'chunkExecutionSteps': execution_steps,
                                             'selectedModelStepCount': selected_count,
                                             'discardedModelStepCount': discarded_count,
                                             'replanAfterSelectedPrefix': replan,
                                             'actionDtSec': dt, 'plannedChunkDurationSec': plan.duration,
                                             'playbackTimeScale': float(time_scale), 'playbackWaypointDtSec': playback_dt,
                                             'commandCountInChunk': chunk_commands,
                                             'commandTraceIndex': commands - 1,
                                             'maxScheduleLatenessSec': chunk_lateness,
                                             'requestDurationSec': request_duration,
                                             'startTarget': first_anchor},
                              **_publication(publisher)}
                    _write(trace, record)
                    completed += 1
                    if completed == 1 or completed % 10 == 0 or completed == max_steps:
                        print(f'[client] progress step={completed}/{max_steps} interface={mode} '
                              f'playback={playback_mode} commands={commands} '
                              f'elapsed={clock() - started:.1f}s', flush=True)
            if execution_steps is not None:
                print(f'[client] prefix_complete chunk={chunk_number} step={completed}/{max_steps} '
                      f'commands={commands}; next={"fresh_observation" if completed < max_steps else "finish"}',
                      flush=True)
        return completed
    except Exception as exc:
        # Preserve the exact in-flight command, including a partial left/right
        # publish. No later point or network response may resume this loop.
        reason = 'driver_health_interlock' if isinstance(exc, DriverHealthError) else 'chunk_playback_error'
        _write(trace, {'ts': wall(), 'event': 'client_stopped', 'reason': reason,
                       'error': str(exc), 'step': completed, 'completedModelSteps': completed,
                       'completedCommandSamples': commands, 'interface': command_mode,
                       'policyInterface': mode, 'commandInterface': command_mode,
                       'action': client.last_action,
                       'lastPublishedTarget': last_target,
                       'state': state,
                       'measuredJoints': measured_joints,
                       'selectedModelStepCount': selected_count,
                       'discardedModelStepCount': discarded_count,
                       'boundaryBlendSteps': current_blend,
                       'bridgeDiagnostics': getattr(exc, 'diagnostics', None),
                       'driverFeedback': publisher.health.feedback_snapshot() if publisher is not None else None,
                       'policyResponse': _policy_metadata(client.last_response) if client.last_response else None,
                       'inferenceMetadata': (client.last_response.get('inferenceMetadata')
                                             if isinstance(client.last_response, Mapping) else None),
                       'chunkModelStep': point.model_step if point is not None else None,
                       **_publication(publisher)})
        exc.trace_recorded = True
        raise
