"""An optional prediction tool beside the unchanged native Python/finish tools."""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import copy
import hashlib
import json
import time

import numpy as np
from PIL import Image, ImageDraw

from pyrualean.arms import ArmResult, ArmToolkit
from .compiler import compile_prefix, normalize_plan
from .contracts import CAMS, Snapshot, measured_ee20, plain
from .protocol import ACWMClient, RealHistory


@dataclass(frozen=True)
class PredictionLimits:
    default_horizon_s: float = 5.12
    max_horizon_s: float = 7.68
    max_extensions: int = 1
    max_calls: int = 16
    max_windows: int = 64
    panels_per_camera: int = 9


PREDICTION_NOTE = """
Optional physical foresight: when the next supported action has uncertain physical
consequences AND different outcomes could change your next action, you may call
predict_video before acting. Non-exhaustive examples include releasing an object
(will it land on support or fall outside?), lifting after a grasp (will the object
follow, slip or collide?), pushing/rotating (will it align, tip or leave support?),
and moving a door/lid (will it reach the intended state or be obstructed?). These
are examples, not required trigger points. Routine actions may execute directly;
you need not already see a definite risk to explore an uncertain consequence.
Prediction does not solve localization, logical calculation or hidden contact-force
measurement. Use real observations and existing tools to ground geometric changes.

After predicted images arrive, briefly report in your NEXT ordinary reply:
Evidence (relevant time and object/target relation); Assessment (no clear risk /
clear risk / cannot tell); Decision (keep / modify / predict again / observe reality);
Change (specific changed parameter and basis, or none). No detailed internal reasoning
or extra review round is required. Keeping the plan is valid. Synthetic pixels are
hypotheses, not exact 3D coordinates or proof of native task success.

A reply containing predict_video or extend_prediction may not execute ANY Python
(including read-only code) or finish in that same batch. Those calls receive a
recoverable refusal; they are never queued. Inspect the sampled synthetic camera
panels in the next visual request, then explicitly request execution in a later
reply. Ordinary Python actions remain native and prediction is entirely optional.
After execution, use fresh real feedback. A changed plan is not covered by the old
forecast. See the tool description for supported plans, explicit holds, coverage,
model resolution and resource limits. The API sees sampled panels, not a full MP4.
"""

TOOL_DESCRIPTION_VERSION = "action_first_examples_v6"
EXECUTION_BINDING_SCHEMA = 'pyrualean.prediction_execution_binding.v2'

PLAN_EXAMPLES = (
    'Format examples, not task solutions or results; replace illustrative coordinates with grounded real observations. '
    '1) Grasp-follow/lift check after real gripper-closing feedback (grasp success is still uncertain): {"action_plan":[{"method":"move_to","kwargs":{"xyz":[0.2,-0.15,0.95],"arm":"right","pitch":90,"gripper":0,"path":"line"}},{"method":"hold_last_target","kwargs":{"until_s":5.12}}],"horizon_s":5.12,"reason":"Check whether the object follows this grounded lift, slips or collides; use the prediction to decide whether to keep or revise the lift"}. '
    '2) Opening/release followed by a declared wait: {"action_plan":[{"method":"set_gripper","kwargs":{"arm":"right","gripper":-1}},{"method":"hold_last_target","kwargs":{"until_s":5.12}}],"horizon_s":5.12,"reason":"Check support or falling after opening, with the compiled target explicitly held"}. '
    '3) Grounded push from a real observed contact setup: {"action_plan":[{"method":"move_to","kwargs":{"xyz":[0.2,-0.10,0.80],"arm":"right","pitch":90,"gripper":0,"path":"line"}},{"method":"hold_last_target","kwargs":{"until_s":5.12}}],"horizon_s":5.12,"reason":"Check the object displacement, alignment, tipping or loss of support during this grounded push before choosing its direction and endpoint"}. '
    'A hold after a native deterministic prefix is an explicit control hypothesis; native feedback-dependent continuation is not assumed. '
    'To examine release, include opening and subsequent time; a forecast that keeps grasping cannot establish what happens after release. '
    'Do not combine an unexecuted grasp, feedback-dependent lift and release into a supposedly known future program. '
    'Stationary hold remains supported when passive scene evolution could change the decision, for example conveyor motion or settling; it is not a required first query or the default way to use this tool. '
)

C_NUDGE_TEXT = ("The episode is not over and you have not called finish. Continue with an available tool: "
    "python to inspect or execute, optional predict_video if uncertain physical consequences could change your action, "
    "optional extend_prediction for an eligible unchanged prediction, or finish. Prediction is not required.")


def tool_spec(limits):
    return dict(name="predict_video", description=(
        "Preview uncertain physical consequences before an action when different outcomes could change your decision "
        "(possible contact/collision, push effects, or moving objects). Optional; clear actions may execute directly. "
        'The examples prioritize a grounded grasp-follow lift, release and push; each contains one native deterministic action followed by an explicit hold. Default horizon5.12s. '
        "Inspect timestamped SYNTHETIC images, then independently keep/change the action or inspect reality. "
        "No real action/time advance. One native deterministic prefix plus an explicit hold is supported, not future-feedback programs or arbitrary Python. "
        + PLAN_EXAMPLES +
        f"horizon_s <= {limits.max_horizon_s}; {limits.max_calls} attempts / {limits.max_windows} windows. "
        "Insufficient coverage is refused before inference. Every new call reanchors to real history; predictions can be wrong and never prove success."),
        input_schema=dict(type="object", properties=dict(
            action_plan=dict(type="array", minItems=1, maxItems=12, items=dict(type="object",
                properties=dict(id=dict(type='string'),intent=dict(type='string',description='Uninterpreted planner intention, not an outcome'),
                                method=dict(type="string", enum=["move_to", "set_gripper","hold_current_pose","hold_current_targets","hold_last_target"]),
                                kwargs=dict(type="object",description=(
                                    "move_to: required xyz[3] metres; optional arm left/right(default right), pitch/yaw/roll degrees, "
                                    "gripper OPEN=-1/KEEP=0/CLOSE=1(default0), path auto/line/joint(default auto). "
                                    "set_gripper: required arm and gripper(-1 or1), optional opening(0,1] only with OPEN. "
                                    "hold_current_pose or hold_current_targets: required duration_s>0 seconds, <=7.68; "
                                    "pose holds both measured arms/gripper openings; targets requires verified last issued command. "
                                    "hold_last_target: required until_s>0 absolute seconds from anchor, <=7.68, "
                                    "after exactly one native prefix; no future feedback is assumed."))), required=["method", "kwargs"],
                additionalProperties=False)),
            horizon_s=dict(type="number", exclusiveMinimum=0, maximum=limits.max_horizon_s,default=limits.default_horizon_s),
            reason=dict(type="string", description="Why a forecast would help the current decision")),
            required=["action_plan"], additionalProperties=False))


def extend_spec(limits):
    return dict(name='extend_prediction',description=(
        f'Optionally extend the current unchanged prediction once, toward {limits.max_horizon_s}s total. '
        'Requires the same plan and real state; no real execution or new GT. Stops at feedback/plan boundary. '
        'Returns new timestamped synthetic pixels and cache/recomputation ranges.'),
        input_schema=dict(type='object',properties=dict(prediction_id=dict(type='string')),
                          required=['prediction_id'],additionalProperties=False))


def export_video(path, frames, fps):
    from imageio.v2 import mimwrite
    mimwrite(path, frames, fps=fps, macro_block_size=None)


class ForecastToolkit(ArmToolkit):
    def __init__(self, *args, prediction_enabled=False, acwm_config=None,
                 forecast_out=None, limits=None, client_factory=ACWMClient, **kwargs):
        super().__init__(*args, **kwargs)
        self.prediction_enabled = prediction_enabled
        self.acwm_config = acwm_config
        self.forecast_out = Path(forecast_out or self.workspace.parent / "forecasts")
        self.forecast_out.mkdir(parents=True, exist_ok=False)
        self.limits = limits or PredictionLimits(); self.client_factory = client_factory
        self.native = self.robo._backend.toolkit; self.env = self.native._primitives.env
        # This observer is identical in B/C. No native motion or feedback function is replaced.
        self.history = RealHistory(self.env)
        self.calls_used = 0; self.windows_used = 0; self.active_prediction = None
        self._active_plan = None; self._tool_controls = []; self._tool_control_outcomes = []
        self._extension_attempted = False; self._prediction_args = None; self._last_service_dir = None
        self._last_command_targets = None
        self.events = self.forecast_out / "events.jsonl"
        from .offline_diagnostics import observe_stop
        previous_stop = self.robo._stop_episode
        def observed_stop(reason):
            observe_stop(self.forecast_out.parent, reason)
            return previous_stop(reason)
        self.robo._stop_episode = observed_stop
        previous = self.env.step
        def observed_step(action):
            before = int(self.env.get_status()["step"])
            result = previous(action)
            after = int(self.env.get_status()["step"])
            if after==before+1:
                self._last_command_targets=[v for arm in ("left","right") for key in (arm+"_arm_joint_state",arm+"_ee_joint_state") for v in action[key]]
            measured = measured_ee20(result[0]["state"]).tolist() if after == before+1 else None
            self._tool_controls.append(plain(action))
            self._tool_control_outcomes.append(dict(client_before=before,client_after=after,
                advanced_once=after==before+1,observed_ee20=measured))
            self._event(type="actual_control", client_before=before, client_after=after,
                        issued=plain(action), observed_ee20=measured,
                        cached_terminal_observation=after != before+1)
            return result
        self.env.step = observed_step

    def _event(self, **value):
        context = None
        try:
            context = json.loads((self.forecast_out.parent/'offline_diagnostics/policy_cell.json').read_text())
        except Exception:
            pass
        with self.events.open("a") as stream:
            stream.write(json.dumps(dict(unix=time.time(), monotonic=time.monotonic(),
                                         policy_cell=context, **plain(value)), allow_nan=False) + "\n")

    def get_tools_spec(self):
        tools = super().get_tools_spec()
        return tools + [tool_spec(self.limits),extend_spec(self.limits)] if self.prediction_enabled else tools

    def prediction_argument_names(self):
        return {'action_plan', 'horizon_s', 'reason'}

    def execute_tool(self, name, input_dict):
        if name not in ("predict_video",'extend_prediction'):
            start = int(self.env.get_status()["step"]); first = len(self.robo._ledger)
            self._tool_controls = []; self._tool_control_outcomes = []
            result = super().execute_tool(name, input_dict)
            end = int(self.env.get_status()["step"])
            calls = [x.to_dict() for x in self.robo._ledger.records[first:]]
            binding = self._execution_binding(calls, start)
            self._event(type="native_tool", tool=name, arguments=input_dict, client_before=start,
                        client_after=end, native_calls=calls, output=result.result,
                        preceding_prediction=self.active_prediction, prediction_execution_binding=binding,
                        note="association only; changed plan is not covered by preceding forecast")
            if end != start:
                self._event(type="forecast_retired", prediction=self.active_prediction,
                            reason="real action; subsequent prediction must reanchor to real history")
                self.active_prediction = None
                self._active_plan = None
            return result
        if not self.prediction_enabled:
            return super().execute_tool(name, input_dict)
        with self._lock:
            started = time.perf_counter(); before = int(self.env.get_status()["step"])
            self.calls_used += 1
            directory = self.forecast_out / f"prediction_{self.calls_used:03d}"
            directory.mkdir(exist_ok=False)
            (directory / "request.json").write_text(json.dumps(input_dict, indent=2) + "\n")
            try:
                if self.finish is not None or self.turn_budget_exhausted:
                    raise ValueError("Episode already finished or native Python budget exhausted")
                if self.calls_used > self.limits.max_calls:
                    raise ValueError("Prediction call allowance exhausted")
                if name=='extend_prediction':
                    if set(input_dict)!={'prediction_id'} or self.active_prediction is None or input_dict['prediction_id']!=self.active_prediction['prediction_id']:
                        raise ValueError('Unknown or retired prediction_id; obtain a fresh real-anchored forecast')
                    current=Snapshot.capture(self.env,dict(getattr(self.native._primitives,'_grip_commands',{})),self._last_command_targets)
                    if current.fingerprint!=self._active_plan.snapshot_hash:
                        self.active_prediction=None;self._active_plan=None
                        raise ValueError('Real snapshot changed; old prediction cannot be extended')
                    if self._extension_attempted:raise ValueError('This prediction already used its one extension attempt')
                    self._extension_attempted=True
                    if self._active_plan.covered_controls>=min(self._active_plan.metadata['available_condition_controls'],round(self.limits.max_horizon_s*25)):
                        raise ValueError('No additional explicit condition controls; extend the declared plan in a fresh query, not with invented feedback/holding')
                    previous=self._active_plan.covered_controls
                    result=self._predict(dict(self._prediction_args,horizon_s=self.limits.max_horizon_s),directory,
                        prediction_id=input_dict['prediction_id'],reuse_from=self._last_service_dir,previous_controls=previous)
                else:
                    if not set(input_dict) <= self.prediction_argument_names():
                        raise ValueError("Unknown prediction arguments")
                    if self.active_prediction:
                        self._event(type='forecast_retired',prediction=self.active_prediction,reason='new prediction query/plan')
                        self.active_prediction=None;self._active_plan=None
                    self._extension_attempted=False
                    result = self._predict(input_dict, directory)
            except Exception as exc:
                result = ArmResult(dict(getattr(exc,'details',{}),error=f"{type(exc).__name__}: {exc}",
                                        no_actions_issued=True, forecast_available=False))
                (directory / "failure.json").write_text(json.dumps(result.result, indent=2) + "\n")
            after = int(self.env.get_status()["step"])
            if after != before:
                raise RuntimeError("Prediction unexpectedly advanced simulator")
            self._event(type=name, directory=str(directory), arguments=input_dict,
                        client_step=after, elapsed_s=time.perf_counter()-started,
                        output=result.result, image_hashes=[hashlib.sha256(x).hexdigest() for x in result.images])
            self.turns.append(dict(index=len(self.turns), tool=name,
                                  elapsed_s=time.perf_counter()-started,
                                  ok="error" not in result.result, moved=False, env_steps=0,
                                  terminated=self.robo._reported_success(), sandbox_flags=[]))
            return result

    def _execution_binding(self, calls, start):
        if self._active_plan is None or not self._tool_controls:
            return None
        motion_calls = [x for x in calls if x["stateful"] and x["tool"] in ("move_pose", "grip", "home")]
        native = motion_calls[0] if motion_calls else None
        names = {"move_pose": "move_to", "grip": "set_gripper"}
        try:
            normalized = normalize_plan([dict(method=names[native["tool"]], kwargs=native["kwargs"])])
        except (ValueError, KeyError, TypeError):
            normalized = None
        plan = self._active_plan; expected = plan.spec["calls"][0]
        match = normalized is not None and all(normalized[0][k]==expected[k] for k in ('method','kwargs'))
        anchored = start == self.active_prediction["anchor_step"]
        count = min(len(self._tool_controls), plan.covered_controls)
        differences = []
        for row, actual in zip(plan.joint_targets[:count], self._tool_controls):
            values = []
            for arm in ("left", "right"):
                values.extend(actual[arm+"_arm_joint_state"]); values.extend(actual[arm+"_ee_joint_state"])
            differences.append(float(np.max(np.abs(row-np.asarray(values)))))
        holding_hypothesis=expected['method'] in ('hold_current_pose','hold_current_targets')
        if holding_hypothesis:match=bool(differences) and max(differences)<=1e-8
        legacy = dict(plan_id=plan.plan_id, first_native_call=native, plan_call_matches=match,
                    anchor_matches=anchored, plan_changed_or_stale=not (match and anchored),
                    actual_control_attempts=len(self._tool_controls), compared_prefix_controls=count,
                    maximum_issued_target_difference=max(differences, default=None),
                    holding_hypothesis_numeric_prefix_match=match if holding_hypothesis else None,
                    full_requested_condition_executed=count>=plan.covered_controls,
                    first_target_difference_control=next((i+1 for i, d in enumerate(differences) if d > 1e-8), None),
                    future_feedback_and_later_operations_not_covered=True,
                    interpretation="Only matching state, plan and issued prefix qualify as forecast/actual comparison; measured tracking is separate.")
        # Keep v1's raw length/attempt evidence explicitly, without treating it
        # as proof that a control condition or a physical outcome happened.
        complete_outcomes = len(self._tool_control_outcomes) == len(self._tool_controls)
        advanced = [(a,o) for a,o in zip(self._tool_controls,self._tool_control_outcomes)
                    if o['advanced_once'] and o['client_after']==o['client_before']+1]
        compared = min(len(advanced), plan.covered_controls)
        target_differences = []
        tracking = {'left': [], 'right': []}
        timeline_matches = True
        for i,(row,(action,outcome)) in enumerate(zip(plan.joint_targets[:compared],advanced)):
            values = [v for arm in ('left','right') for key in (arm+'_arm_joint_state',arm+'_ee_joint_state') for v in action[key]]
            target_differences.append(float(np.max(np.abs(row-np.asarray(values)))))
            timeline_matches &= outcome['client_before'] == self.active_prediction['anchor_step']+i
            observed = outcome.get('observed_ee20')
            if observed is not None:
                observed = np.asarray(observed,dtype=float)
                if observed.shape == (20,) and np.isfinite(observed).all():
                    for arm,offset in [('left',0),('right',10)]:
                        tracking[arm].append(float(np.linalg.norm(observed[offset:offset+3]-plan.ee20[i,offset:offset+3])))
        targets_match = bool(target_differences) and max(target_differences)<=1e-8
        if holding_hypothesis:
            match = targets_match
        first_difference = next((i+1 for i,d in enumerate(target_differences) if d>1e-8),None)
        advanced_sufficient = len(advanced)>=plan.covered_controls
        strict = bool(complete_outcomes and anchored and match and timeline_matches and
                      advanced_sufficient and targets_match)
        return dict(schema=EXECUTION_BINDING_SCHEMA,plan_id=plan.plan_id,
            first_native_call=native,anchor_matches=anchored,plan_call_matches=match,
            plan_changed_or_stale=not (anchored and match),
            issued_condition_diverged=not (anchored and match and targets_match and timeline_matches),
            actual_control_attempts=len(self._tool_controls),actual_advanced_controls=len(advanced),
            nonadvanced_or_cached_attempts=len(self._tool_controls)-len(advanced),
            attempted_length_sufficient=len(self._tool_controls)>=plan.covered_controls,
            advanced_length_sufficient=advanced_sufficient,complete_outcome_evidence=complete_outcomes,
            compared_prefix_controls=compared,advanced_timeline_matches=bool(timeline_matches),
            maximum_issued_target_difference=max(target_differences,default=None),
            first_target_difference_control=first_difference,
            first_target_difference_client_step=(advanced[first_difference-1][1]['client_before'] if first_difference else None),
            matching_command_prefix_controls=(first_difference-1 if first_difference else compared),
            feedback_boundary=plan.metadata.get('feedback_boundary'),
            deterministic_prefix_controls=plan.deterministic_controls,
            condition_segments=plan.metadata.get('condition_segments'),
            full_requested_command_condition_matched=strict,
            measured_EE_tracking=dict(scope='SDK link6 xyz versus nominal planned FK xyz; not grasp-point or object-outcome agreement',
                **{arm:dict(samples=len(v),maximum_position_l2_m=max(v,default=None),
                           RMS_position_l2_m=float(np.sqrt(np.mean(np.square(v)))) if v else None)
                   for arm,v in tracking.items()}),
            object_outcome_match=None,future_feedback_and_later_operations_not_covered=True,
            legacy_v1=legacy,
            legacy_v1_caveat='full_requested_condition_executed was length-only, including nonadvanced attempts; it is not a physical-execution verdict.',
            interpretation='Strict command-condition matching requires the real anchor, normalized plan, advancing contiguous controls and matching targets. Measured tracking and real object outcomes remain separate. Later changed commands are not covered by the old forecast.')

    def _compile_prediction(self, snapshot, args, home, *, previous_controls=0, reuse_from=None):
        return compile_prefix(snapshot, args['action_plan'], args.get('horizon_s',self.limits.default_horizon_s), home,
                              max_horizon_s=self.limits.max_horizon_s)

    def _prepare_prediction_client(self, plan):
        return None

    def _panel_title(self, offset, plan):
        return ("REAL anchor" if offset == 0 else "SYNTHETIC") + f" +{offset/25:.2f}s"

    def _prediction_feedback(self, plan, offsets):
        return {}

    def _predict(self, args, directory,*,prediction_id=None,reuse_from=None,previous_controls=0):
        primitives = self.native._primitives
        grips = dict(getattr(primitives, "_grip_commands", {}))
        snapshot = Snapshot.capture(self.env, grips,self._last_command_targets)
        home = self.native._tools["move_pose"].args[1]
        plan = self._compile_prediction(snapshot,args,home,previous_controls=previous_controls,reuse_from=reuse_from)
        if prediction_id is not None and plan.plan_id!=self._active_plan.plan_id:
            raise ValueError('Full plan hash changed; old prediction cannot be extended')
        windows = len(plan.ee20)//32
        reserved_windows=windows-(previous_controls//32 if reuse_from else 0)
        if self.windows_used + reserved_windows > self.limits.max_windows:
            raise ValueError("Prediction window allowance insufficient; no silent truncation")
        prepared_client = self._prepare_prediction_client(plan)
        self.windows_used += reserved_windows  # Failed/partial reservations remain charged.
        (directory / "plan.json").write_text(json.dumps(dict(plan_id=plan.plan_id,
                    snapshot_hash=snapshot.fingerprint, calls=plan.spec, **plan.metadata), indent=2)+"\n")
        np.savez_compressed(directory / "plan.npz", joint14=plan.joint_targets, ee20=plan.ee20)
        client = prepared_client or self.client_factory(self.acwm_config)
        frames, records = client.predict(snapshot, plan, self.history, directory / "service",reuse_from=reuse_from)
        meta = json.loads((directory / "service" / "metadata.json").read_text())
        offsets = meta["display_offsets"]
        images = []; hashes = []
        for camera in CAMS:
            stride = client.cap["output_offsets"][0]
            export_video(directory / (camera + "_prediction.mp4"), frames[camera], fps=25/stride)
            first=next((i for i,off in enumerate(offsets) if off>=previous_controls),0)
            if previous_controls:
                export_video(directory/(camera+'_new_segment.mp4'),frames[camera][first:],fps=25/stride)
            chosen = sorted(set(np.linspace(first, len(offsets)-1,
                                           min(self.limits.panels_per_camera, len(offsets)-first)).astype(int)))
            # At most 3 columns, readable individual native-resolution frames, timestamped.
            width, height = (320, 256) if camera == CAMS[0] else (160, 128)
            cols = min(3, len(chosen)); rows = (len(chosen)+cols-1)//cols
            panel = Image.new("RGB", (cols*width, rows*(height+32)), "white")
            draw = ImageDraw.Draw(panel)
            for position, index in enumerate(chosen):
                x, y = position%cols*width, position//cols*(height+32)
                draw.text((x+3, y+2), self._panel_title(offsets[index], plan), fill="black")
                panel.paste(Image.fromarray(frames[camera][index]), (x, y+32))
            buffer = BytesIO(); panel.save(buffer, format="PNG"); raw = buffer.getvalue()
            (directory / (camera + "_panel.png")).write_bytes(raw)
            images.append(raw); hashes.append(hashlib.sha256(raw).hexdigest())
        current = Snapshot.capture(self.env, grips,self._last_command_targets)
        if current.fingerprint != snapshot.fingerprint:
            raise RuntimeError("Real state changed during forecast; discard output")
        if self.active_prediction and prediction_id is None:
            self._event(type="forecast_retired", prediction=self.active_prediction,
                        reason="new query; a changed plan must use its own forecast")
        prediction_id=prediction_id or f'{plan.plan_id[:24]}_{self.calls_used:03d}'
        self.active_prediction = dict(prediction_id=prediction_id,plan_id=plan.plan_id, anchor_step=snapshot.status["step"],
                                      exact_plan=plan.spec, image_hashes=hashes)
        self._active_plan = plan
        self._prediction_args=copy.deepcopy(args);self._last_service_dir=directory/'service'
        value = dict(prediction_id=prediction_id,plan_hash=plan.plan_id,initial_snapshot_hash=snapshot.fingerprint,
                     anchor_client_step=snapshot.status["step"],
                     no_actions_issued=True, synthetic_evidence=True, **plan.metadata,
                     model_id=client.cap["model_id"], native_future_offsets=client.cap["output_offsets"],
                     model_native_temporal_resolution_s=client.cap["output_offsets"][0]/25,
                     autoregressive_windows=windows,
                     extension=previous_controls>0,extensions_remaining=0 if self._extension_attempted else self.limits.max_extensions,
                     previous_covered_controls=previous_controls,actual_predicted_controls=plan.covered_controls,
                     cumulative_prediction_seconds=plan.covered_controls/25,
                     new_time_range_s=[previous_controls/25,plan.covered_controls/25],
                     panel_timestamps_s=[offsets[i]/25 for i in chosen],
                     valid_future_frame_count=sum(offset>0 for offset in offsets),
                     valid_display_offsets=offsets,last_visual_horizon_s=max(offsets)/25,
                     padding_or_anchor_frames_counted_as_foresight=False,
                     cache_and_recomputation={k:meta.get(k) for k in ('reused_window_indices','new_window_indices','recomputation_or_new_controls_from','extension_mode')},
                     reanchor="window0 uses real RGB/EE history; later windows use generated RGB and planned EE",
                     windows=records, panel_sha256=hashes,
                     images=[camera + "_SYNTHETIC_" + plan.plan_id[:12] for camera in CAMS],
                     note="Forecast alone never establishes task success; execute ordinary native Python or revise/inspect/query.")
        value.update(self._prediction_feedback(plan, offsets))
        (directory / "result.json").write_text(json.dumps(value, indent=2)+"\n")
        return ArmResult(value, images)


def install(play_module, *, condition, acwm_config, out, limits=None, prompt_variant='original', plan_registry=False,
            interface_profile='strict_v7', forecast_variant='v0'):
    """Per-process entry hook; no changes to upstream source or robot/backend."""
    if condition not in ("B", "C"):
        raise ValueError("condition must be B or C")
    if prompt_variant not in ('original', 'integrated'):
        raise ValueError('Unknown frozen prompt variant')
    if interface_profile not in ('strict_v7','adaptive_v9','selected_stage_v10','complete_fragment_v12','native_continuation_v13','native_forecast_v14'):
        raise ValueError('Unknown interface profile')
    from .forecast_prompt import VARIANTS as FORECAST_VARIANTS, STRENGTH as FORECAST_STRENGTH, INTEGRATED as FORECAST_INTEGRATED, adapter_for as forecast_adapter_for
    if forecast_variant not in FORECAST_VARIANTS:
        raise ValueError('Unknown forecast prompt variant')
    forecast_integrated = interface_profile=='native_forecast_v14' and condition=='C' and forecast_variant in FORECAST_INTEGRATED
    native_get_adapter = getattr(play_module, 'get_adapter', None)
    if forecast_integrated and native_get_adapter is not None:
        # v14.3: condition C instantiates ForecastRobot (forecast as a documented class method); B stays native.
        integrated_adapter = forecast_adapter_for(forecast_variant)
        def get_adapter(name):
            adapter = native_get_adapter(name)
            return integrated_adapter if adapter.name == integrated_adapter.name else adapter
        play_module.get_adapter = get_adapter
    if condition == "C" and acwm_config is None:
        raise ValueError("C requires pinned model server config")
    native_toolkit = play_module.ArmToolkit; native_prompt = play_module.build_prompt
    from pyrualean import openai_runtime
    native_nudge=openai_runtime.NUDGE_TEXT
    if condition=='C':openai_runtime.NUDGE_TEXT=C_NUDGE_TEXT
    if interface_profile in ('selected_stage_v10','complete_fragment_v12','native_continuation_v13'):
        from .stage_prompt import NUDGE
        openai_runtime.NUDGE_TEXT=NUDGE
    if interface_profile=='native_forecast_v14':
        openai_runtime.NUDGE_TEXT=native_nudge  # v14: the native reminder, unchanged
    def factory(*args, **kwargs):
        toolkit = ForecastToolkit
        if plan_registry:
            from .registered_plan import RegisteredPlanToolkit
            toolkit = RegisteredPlanToolkit
        if interface_profile=='adaptive_v9':
            from .adaptive_duration import AdaptiveForecastToolkit,AdaptiveRegisteredPlanToolkit
            toolkit=AdaptiveRegisteredPlanToolkit if plan_registry else AdaptiveForecastToolkit
        if interface_profile in ('selected_stage_v10','complete_fragment_v12','native_continuation_v13'):
            from .stage_gate import SelectedStageToolkit
            toolkit=SelectedStageToolkit
        if interface_profile=='complete_fragment_v12':
            from .fragment import FragmentToolkit
            toolkit=FragmentToolkit
        if interface_profile=='native_continuation_v13':
            from .continuation import ContinuationToolkit
            toolkit=ContinuationToolkit
        if interface_profile=='native_forecast_v14':
            from .native_forecast import NativeForecastToolkit
            toolkit=NativeForecastToolkit
        variant_kw=dict(prompt_variant=forecast_variant) if interface_profile=='native_forecast_v14' else {}
        instance=toolkit(*args, **kwargs, prediction_enabled=condition == "C",
                               acwm_config=acwm_config, forecast_out=Path(out)/"forecasts", limits=limits, **variant_kw)
        specs=instance.get_tools_spec()
        (Path(out)/'effective_tool_surface.json').write_text(json.dumps(dict(interface_profile=interface_profile,
            prediction_backend_enabled=condition=='C',tools=specs,
            tools_sha256=hashlib.sha256(json.dumps(specs,sort_keys=True).encode()).hexdigest()),indent=2)+'\n')
        return instance
    def prompt(*args, **kwargs):
        from .prompt_integration import integrated, save_audit
        base = None
        if forecast_integrated and native_get_adapter is not None:
            robot_name = getattr(kwargs.get('adapter'), 'name', None) or getattr(args[1] if len(args) > 1 else None, 'robot', 'robodojo_xpl_rgb')
            native = native_prompt(*args, **{**kwargs, 'adapter': native_get_adapter(robot_name)})   # the true native text, for the audit
            base = native_prompt(*args, **{**kwargs, 'adapter': forecast_adapter_for(forecast_variant)})
        else:
            native = native_prompt(*args, **kwargs)
        original = (PREDICTION_NOTE.strip()+"\n\n"+native) if condition == "C" and interface_profile != 'native_forecast_v14' else native
        shown = original if prompt_variant == 'original' else integrated(native, condition == 'C')
        if interface_profile in ('selected_stage_v10','complete_fragment_v12','native_continuation_v13'):
            from .stage_prompt import build
            shown=build(native)
        if interface_profile=='complete_fragment_v12':
            from .fragment_prompt import build
            shown=build(native)
        if interface_profile=='native_continuation_v13':
            from .continuation_prompt import build
            shown=build(native)
        if interface_profile=='native_forecast_v14':
            from .forecast_prompt import build
            shown=build(base if base is not None else native, variant=forecast_variant, native_reference=native) if condition=='C' else native
        if interface_profile=='adaptive_v9' and condition=='C':
            from .prompt_integration import FLOW_C
            note=('Timing v9: by default forecast the full valid declared condition, bounded by the existing '
                  '7.68s model/window/native-action limits. 5.12s is a reference, not a minimum or automatic '
                  'cutoff. Use preview_mode=partial for an intentional shorter horizon. All actual/uncovered '
                  'ranges, padding and native future timestamps are explicit. No future sample means no '
                  'usable forecast; real anchors and repeated frames are not counted as foresight.\n\n')
            if prompt_variant=='integrated':
                flow=FLOW_C.replace('default 5.12 s, maximum 7.68 s,','full declared valid condition, 5.12 s reference and actual 7.68 s model bound,')
                shown=shown.replace(FLOW_C.strip(),note.strip()+'\n\n'+flow.strip(),1)
            else:shown=note+shown
        save_audit(Path(out), native, shown, original, prompt_variant, condition,
            enforce_comparison_length=interface_profile=='strict_v7',
            extra_features=dict(interface_profile=interface_profile,
                forecast_variant=forecast_variant if interface_profile=='native_forecast_v14' and condition=='C' else None,
                forecast_variant_strength=FORECAST_STRENGTH[forecast_variant]['level'] if interface_profile=='native_forecast_v14' and condition=='C' else None,shared_plan_registry=plan_registry or interface_profile in ('selected_stage_v10','complete_fragment_v12','native_continuation_v13'),
                selected_node_gate=interface_profile in ('selected_stage_v10','complete_fragment_v12','native_continuation_v13'),
                mandatory_stage_declaration=interface_profile in ('selected_stage_v10','complete_fragment_v12','native_continuation_v13'),
                mandatory_execution_boundary=interface_profile in ('selected_stage_v10','complete_fragment_v12','native_continuation_v13'),
                registered_route_only=interface_profile in ('selected_stage_v10','complete_fragment_v12','native_continuation_v13'),
                stage_footer=interface_profile in ('selected_stage_v10','complete_fragment_v12','native_continuation_v13'),
                task_footer=False if interface_profile in ('selected_stage_v10','complete_fragment_v12','native_continuation_v13') else prompt_variant=='integrated' and condition=='C',
                duration_policy='native_forecast_v14_fragment_plus_hold' if interface_profile=='native_forecast_v14' else 'complete_native_reference_fragment_v12' if interface_profile in ('complete_fragment_v12','native_continuation_v13') else 'full_declared_adaptive_duration_v9' if interface_profile!='strict_v7' else 'strict_declared_coverage_v7'))
        return shown
    play_module.ArmToolkit = factory; play_module.build_prompt = prompt
    return native_toolkit, native_prompt, native_nudge
