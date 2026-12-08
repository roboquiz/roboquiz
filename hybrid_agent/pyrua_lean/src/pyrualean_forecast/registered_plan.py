"""Opt-in v8 plan identity. Native execution remains an ordinary Python cell.

This module is absent from the frozen v7 cohort. An explicit conditioning hold
belongs to the forecast hypothesis; it never becomes an invented native wait.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import time

from pyrualean.arms import ArmResult
from .compiler import compile_prefix, normalize_plan
from .contracts import Snapshot, digest
from .tool import ForecastToolkit, tool_spec

VERSION = 'registered_native_plan_v8'


def registered_specs(limits, prediction_enabled):
    plan_schema = copy.deepcopy(tool_spec(limits)['input_schema']['properties']['action_plan'])
    lookup = dict(type='object', properties=dict(plan_id=dict(type='string')),
                  required=['plan_id'], additionalProperties=False)
    specs = [dict(name='register_plan', description=(
        'Optional: register one grounded native move_to or set_gripper at the current REAL state. '
        'Returns plan_id and resolved defaults, without acting or forecasting. '
        'May include one hold_last_target as an explicitly hypothetical forecast condition. '
        'Future-feedback branches, loops and later native actions are refused. '
        'Ordinary Python remains directly available. A changed plan needs a new registration; '
        'any real state change makes an old registration stale.'),
        input_schema=dict(type='object', properties=dict(action_plan=plan_schema),
                          required=['action_plan'], additionalProperties=False)),
        dict(name='execute_plan', description=(
            'Explicitly execute the registered native action using its original Python API and REAL feedback. '
            'Consumes one ordinary Python-call budget. Does NOT replay compiled joint commands or execute '
            'the forecast-only hold. Native settling/gripper stopping remain feedback-dependent. '
            'Optional forecasting is never required; if this plan was forecast, its actual synthetic panels '
            'must first reach a successful subsequent model request. Never combine execution and prediction '
            'in one reply. Consumed, changed or stale registrations are refused.'), input_schema=lookup)]
    if prediction_enabled:
        specs.append(dict(name='predict_plan', description=(
            'Optionally predict the registered action/declared hypothesis without advancing reality. '
            'Uses exactly the registered parameters and REAL anchor; no copied or retyped action is needed. '
            'Returns timestamped synthetic images to inspect in the next request before explicit execution. '
            f'Default {limits.default_horizon_s}s, maximum {limits.max_horizon_s}s. '
            'Insufficient explicit condition coverage is refused, never silently padded as covered. '
            'A forecast hold is not a prediction of native feedback-dependent continuation.'),
            input_schema=dict(type='object', properties=dict(plan_id=dict(type='string'),
                horizon_s=dict(type='number', exclusiveMinimum=0, maximum=limits.max_horizon_s,
                               default=limits.default_horizon_s), reason=dict(type='string')),
                required=['plan_id'], additionalProperties=False)))
    return specs


class RegisteredPlanToolkit(ForecastToolkit):
    """A separate opt-in interface; no Python interception or automatic rollout."""

    plan_registry_enabled = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._registered_plans = {}
        self._registration_count = 0

    def get_tools_spec(self):
        return super().get_tools_spec() + registered_specs(self.limits, self.prediction_enabled)

    def _real_snapshot(self):
        return Snapshot.capture(self.env, dict(getattr(self.native._primitives, '_grip_commands', {})),
                                self._last_command_targets)

    def _registered(self, plan_id):
        record = self._registered_plans.get(plan_id)
        if record is None:
            raise ValueError('Unknown registered plan_id')
        if record['status'] != 'registered':
            raise ValueError('Consumed or retired plan; register a new grounded plan')
        if digest(record['bound_content']) != record['content_sha256']:
            record['status'] = 'retired'
            raise ValueError('Registered content changed; old prediction is invalid')
        if self._real_snapshot().fingerprint != record['bound_content']['snapshot_hash']:
            record['status'] = 'retired'
            raise ValueError('Stale real anchor; obtain real feedback and register a new plan')
        return record

    def _register(self, args):
        if set(args) != {'action_plan'}:
            raise ValueError('register_plan requires only action_plan')
        calls = normalize_plan(args['action_plan'])
        if calls[0]['method'] not in ('move_to', 'set_gripper') or len(calls)>2 or (
                len(calls)==2 and calls[1]['method'] != 'hold_last_target'):
            raise ValueError('Register exactly one native action, optionally one forecast-only hold_last_target; no future-feedback branch')
        snapshot = self._real_snapshot()
        # Resolve the same native defaults once at the bound anchor. _target is
        # pure kinematics used by the original implementation, not future GT.
        kw = calls[0]['kwargs']
        if calls[0]['method'] == 'move_to':
            from pyrualean.hosts import robodojo_tools as motion
            _, angles = motion._target(kw['arm'], motion._joints(snapshot.state, kw['arm']),
                                      kw['xyz'], kw.get('pitch'), kw.get('yaw'), kw.get('roll'))
            kw.update(zip(('pitch','yaw','roll'), angles))
        home = self.native._tools['move_pose'].args[1]
        probe = self._compile_registration(snapshot, calls, home)
        bound = dict(schema=VERSION, snapshot_hash=snapshot.fingerprint,
                     anchor_client_step=snapshot.status['step'], action_plan=calls,
                     executable_native_call=copy.deepcopy(calls[0]))
        self._registration_count += 1
        plan_id = digest(dict(bound=bound, registration=self._registration_count))[:32]
        record = dict(plan_id=plan_id, status='registered', bound_content=copy.deepcopy(bound),
                      content_sha256=digest(bound), forecast=None, visual_receipt=None)
        self._registered_plans[plan_id] = record
        return ArmResult(dict(plan_id=plan_id, **copy.deepcopy(bound), no_actions_issued=True,
            no_prediction_issued=True, compiled_plan_hash=probe.plan_id,
            native_deterministic_prefix_controls=probe.deterministic_controls,
            feedback_boundary=probe.metadata['feedback_boundary'],
            condition_segments=probe.metadata['condition_segments'],
            execution_scope='only the first native method, with original feedback stopping; forecast-only hold is NOT executed',
            native_execution_duration_known=False))

    def _compile_registration(self,snapshot,calls,home):
        return compile_prefix(snapshot,calls,.04,home,max_horizon_s=self.limits.max_horizon_s)

    def acknowledge_visual_request(self, body, request_index):
        """Called only after HTTP200/choices from the actual model transport.

        Records exact decoded PNG hashes present on the wire. HTTP acceptance
        proves delivery, not that the model understood the scene.
        """
        received = set()
        for message in body.get('messages', []):
            content = message.get('content')
            if not isinstance(content, list):
                continue
            for part in content:
                url = part.get('image_url', {}).get('url', '') if part.get('type')=='image_url' else ''
                if url.startswith('data:image/png;base64,'):
                    try:
                        received.add(hashlib.sha256(base64.b64decode(url.split(',',1)[1], validate=True)).hexdigest())
                    except ValueError:
                        continue
        for record in self._registered_plans.values():
            forecast = record['forecast']
            if record['status']=='registered' and forecast and record['visual_receipt'] is None:
                hashes = forecast['image_hashes']
                if hashes and set(hashes) <= received:
                    record['visual_receipt'] = dict(request_index=request_index, image_hashes=hashes,
                        prediction_id=forecast['prediction_id'], model_request_accepted=True,
                        interpretation='Exact PNG bytes delivered; comprehension is not established')
                    self._event(type='registered_plan_visual_delivery', plan_id=record['plan_id'],
                                receipt=record['visual_receipt'])

    def _execute_registered(self, record):
        call = record['bound_content']['executable_native_call']
        # Literal validated kwargs only. The native Python cell
        # spends the same call budget and supplies native feedback.
        code = 'robo.'+call['method']+'(**'+repr(call['kwargs'])+')'
        record['status'] = 'consumed'  # No implicit retry on a refusal/partial action.
        result = super().execute_tool('python', dict(code=code))
        result.result['registered_plan_execution'] = dict(plan_id=record['plan_id'],
            executable_native_call=copy.deepcopy(call), visual_receipt=copy.deepcopy(record['visual_receipt']),
            forecast_only_holds_executed=False, execution='original native Python API with real feedback')
        return result

    def execute_tool(self, name, input_dict):
        if name not in ('register_plan','predict_plan','execute_plan'):
            result = super().execute_tool(name, input_dict)
            if name=='extend_prediction' and result.images and 'error' not in result.result:
                for record in self._registered_plans.values():
                    if record['forecast'] and self.active_prediction and (
                            record['forecast']['prediction_id']==self.active_prediction['prediction_id']):
                        record['forecast']=copy.deepcopy(self.active_prediction)
                        record['visual_receipt']=None
            return result
        started = time.perf_counter()
        before = int(self.env.get_status()['step'])
        try:
            if self.finish is not None or self.turn_budget_exhausted:
                raise ValueError('Episode finished or native Python budget exhausted')
            if name=='register_plan':
                result = self._register(input_dict)
            else:
                allowed = {'plan_id','horizon_s','reason'} if name=='predict_plan' else {'plan_id'}
                if not set(input_dict)<=allowed or 'plan_id' not in input_dict:
                    raise ValueError('Invalid registered tool arguments')
                record = self._registered(input_dict['plan_id'])
                if name=='predict_plan':
                    if not self.prediction_enabled:
                        raise ValueError('Prediction tool unavailable')
                    args = dict(action_plan=copy.deepcopy(record['bound_content']['action_plan']))
                    args.update({k:v for k,v in input_dict.items() if k!='plan_id'})
                    result = super().execute_tool('predict_video', args)
                    if result.images and 'error' not in result.result:
                        record['forecast'] = copy.deepcopy(self.active_prediction)
                        record['visual_receipt'] = None
                        result.result['registered_plan_id'] = record['plan_id']
                else:
                    forecast = record['forecast']
                    if forecast and (not record['visual_receipt'] or not self.active_prediction or
                            self.active_prediction['prediction_id'] != forecast['prediction_id']):
                        raise ValueError('Forecast not delivered or no longer current; inspect a fresh registered forecast in a later model request')
                    result = self._execute_registered(record)
        except (ValueError, KeyError, TypeError) as exc:
            result = ArmResult(dict(error=f'{type(exc).__name__}: {exc}', not_executed=True))
        after = int(self.env.get_status()['step'])
        if name!='execute_plan' and after!=before:
            raise RuntimeError('Plan registration/prediction unexpectedly advanced reality')
        self._event(type=name, arguments=input_dict, output=result.result,
                    client_before=before, client_after=after, interface_version=VERSION,
                    elapsed_s=time.perf_counter()-started)
        return result
