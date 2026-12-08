"""Public-evidence policy stop: never query hidden scene/reward truth."""
import collections
import hashlib
import json
from pathlib import Path

from .io import InputError, write_json

REVISION = 'public-evidence-early-stop-v1'
CATEGORIZED_REVISION = 'public-evidence-early-stop-v2'
REJECTION_STATISTICS_REVISION = 'categorized-rejections-v1'
THRESHOLDS = dict(consecutive_action_rejections=6, requests_without_native_progress=20,
                  stationary_executed_actions=12, joint_rad=.002, gripper_command=.01,
                  eef_position_m=.001, image_mean_255=1., voluntary_min_native_steps=5)
STOP_SPEC = dict(type='function', function=dict(name='robodojo_stop',
    description='End this episode when visible evidence shows recovery is no longer worthwhile. '
                'This is a recorded policy abandonment, not proof of native failure. '
                'Use after at least 5 native steps; cite current original observation image paths.',
    parameters=dict(type='object', properties=dict(
        reason=dict(type='string', minLength=20),
        cause=dict(type='string', enum=['irreversible_scene','insufficient_control','repeated_stall']),
        evidence_paths=dict(type='array',minItems=1,maxItems=3,items=dict(type='string'))),
        required=['reason','cause','evidence_paths'], additionalProperties=False)))
PROMPT = ('\n# Early termination protocol\n'
    'Continue while useful recovery remains. If the current images show an irreversible scene, '
    'insufficient available control, or repeated unsuccessful recovery, call robodojo_stop with '
    'specific visible evidence and original observation image paths. Do not claim certainty beyond '
    'the evidence. Do not stop merely because a grasp failed once; try a concrete correction first. '
    'Host guards stop 6 consecutive rejected physical inputs, 20 requests without native-step '
    'progress, or 12 executed actions with unchanged joints/EEF and essentially unchanged three '
    'camera images. Successful motion or visual change resets the stationary window. '
    'Native completion always takes priority. No extra summary request is needed.\n')
CATEGORIZED_PROMPT = PROMPT.replace(
    'Host guards stop 6 consecutive rejected physical inputs, 20 requests without native-step ',
    'Host guards stop 6 consecutive physical action constraint rejections. Tool format errors '
    'are counted separately and do not increase or reset that physical rejection count; only '
    'a successfully executed physical action resets it. Guards also stop 20 requests without native-step ')


class EarlyStopReached(Exception):
    """Normal policy termination, not an infrastructure exception."""


def file_record(path):
    path = Path(path)
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


class EarlyStopGuard:
    def __init__(self, policy, categorized_rejections=False):
        self.policy = policy
        self.categorized_rejections = categorized_rejections
        self.revision = CATEGORIZED_REVISION if categorized_rejections else REVISION
        self.rejections = self.idle_requests = 0
        self.tool_format_errors = self.physical_action_rejections = 0
        self.last_tick = None
        self.frames = collections.deque(maxlen=THRESHOLDS['stationary_executed_actions']+1)

    def statistics(self):
        """Serializable counters for the opt-in contract, without modifying legacy evidence."""
        return dict(rejection_statistics_revision=REJECTION_STATISTICS_REVISION,
                    tool_format_errors=self.tool_format_errors,
                    physical_action_rejections=self.physical_action_rejections,
                    consecutive_physical_rejections=self.rejections,
                    requests_without_native_progress=self.idle_requests)

    def snapshot(self, rollout):
        path = getattr(rollout, 'observation_path', None)
        if not path or not Path(path).is_file(): return None
        data = json.loads(Path(path).read_text())
        state, eef, images = data.get('current_state'), data.get('current_eef'), data.get('images')
        if not isinstance(state,list) or len(state)!=14 or not isinstance(eef,dict) or len(images or [])!=3:
            return None
        return dict(observation_path=str(path), step=rollout.tick, state=state, eef=eef, images=images)

    def stop(self, rollout, code, *, reason=None, paths=None):
        if rollout.phase=='done': return
        evidence = []
        frame = self.snapshot(rollout)
        if frame:
            evidence.append(file_record(frame['observation_path']))
            evidence.extend(file_record(i['path']) for i in frame['images'])
        evidence.extend(file_record(p) for p in (paths or []))
        thresholds = THRESHOLDS
        if self.categorized_rejections:
            thresholds = {key: value for key, value in THRESHOLDS.items()
                          if key != 'consecutive_action_rejections'}
            thresholds['consecutive_physical_action_rejections'] = THRESHOLDS['consecutive_action_rejections']
        record = dict(schema=self.revision,
                      reason_code=code, reason=reason,
                      termination_kind='model_abandonment' if code.startswith('model_') else 'host_stall_guard',
                      impossibility_proven=False, native_step_id=rollout.tick,
                      episode_id=rollout.episode, model_calls=self.policy.model_calls,
                      token_usage=dict(self.policy.token_usage), thresholds=thresholds,
                      evidence=evidence, valid_policy_stop=True, action_replay=False)
        if self.categorized_rejections:
            record['rejection_statistics'] = self.statistics()
        write_json(self.policy.output/'early_stop.json', record)
        rollout.finish('policy_early_stop')
        raise EarlyStopReached(code)

    def voluntary(self, rollout, reason, cause, evidence_paths):
        if (not isinstance(reason,str) or len(reason.strip())<20 or
            cause not in ('irreversible_scene','insufficient_control','repeated_stall') or
            not isinstance(evidence_paths,list) or not 1<=len(evidence_paths)<=3 or
            rollout.tick < THRESHOLDS['voluntary_min_native_steps']):
            raise InputError('Stop requires 5 native steps, a concrete reason >=20 characters, cause and 1..3 observation images')
        paths=[]
        for value in evidence_paths:
            path=self.policy.analysis.path(value)
            if not path.is_relative_to(self.policy.output/'observations') or path.suffix.lower() not in ('.png','.jpg','.jpeg') or not path.is_file():
                raise InputError('Cite original images in this episode observations directory')
            paths.append(path)
        self.stop(rollout,'model_'+cause,reason=reason.strip(),paths=paths)

    def before_request(self, rollout):
        if rollout.phase=='done': return
        if self.last_tick==rollout.tick: self.idle_requests+=1
        else: self.idle_requests=0; self.last_tick=rollout.tick
        if self.idle_requests>=THRESHOLDS['requests_without_native_progress']:
            self.stop(rollout,'no_native_step_progress')

    @staticmethod
    def stationary(first, last):
        from PIL import Image, ImageChops, ImageStat
        for i,(a,b) in enumerate(zip(first['state'],last['state'])):
            limit=THRESHOLDS['gripper_command'] if i in (6,13) else THRESHOLDS['joint_rad']
            if abs(a-b)>limit: return False
        for arm in ('left','right'):
            a,b=first['eef'][arm]['position'],last['eef'][arm]['position']
            if sum((x-y)**2 for x,y in zip(a,b))**.5>THRESHOLDS['eef_position_m']:return False
        if [i['camera'] for i in first['images']] != [i['camera'] for i in last['images']]:return False
        for a,b in zip(first['images'],last['images']):
            with Image.open(a['path']) as x, Image.open(b['path']) as y:
                if x.size!=y.size:return False
                difference=ImageChops.difference(x.convert('RGB'),y.convert('RGB'))
                if max(ImageStat.Stat(difference).mean)>THRESHOLDS['image_mean_255']:return False
        return True

    def after_tool(self, rollout, name, success, rejection_category=None):
        physical = name in ('robodojo_act', 'robodojo_execute')
        if self.categorized_rejections and not success:
            # Unclassified rejected inputs remain format errors; never infer physical
            # constraint failures from the tool name or from an error string.
            if rejection_category == 'physical_action' and physical:
                self.physical_action_rejections += 1
                self.rejections += 1
            else:
                self.tool_format_errors += 1
        if self.categorized_rejections and physical and success:
            self.rejections = 0
        if rollout.phase=='done': return
        if name=='robodojo_start' and success:
            frame=self.snapshot(rollout)
            if frame:self.frames.append(frame)
        if not physical:return
        if not self.categorized_rejections:
            self.rejections=0 if success else self.rejections+1
        if self.rejections>=THRESHOLDS['consecutive_action_rejections']:
            self.stop(rollout,'consecutive_physical_action_rejections'
                      if self.categorized_rejections else 'consecutive_action_rejections')
        if not success:return
        frame=self.snapshot(rollout)
        if frame is None:self.frames.clear();return
        if self.frames and not self.stationary(self.frames[0],frame):self.frames.clear()
        self.frames.append(frame)
        if len(self.frames)==self.frames.maxlen:
            self.stop(rollout,'stationary_executed_actions')


def apply_classification(record, attempt, identity, outcome, result, failure, exit_record, interrupted):
    """Early stops are policy trials; native success stays null until native completion."""
    path=Path(attempt)/'controller/early_stop.json'
    stop=json.loads(path.read_text()) if path.is_file() else {}
    common_reasons = ('no_native_step_progress', 'stationary_executed_actions',
                      'model_irreversible_scene', 'model_insufficient_control', 'model_repeated_stall')
    legacy_stop = (stop.get('schema') == REVISION and
                   stop.get('reason_code') in (*common_reasons, 'consecutive_action_rejections'))
    stats = stop.get('rejection_statistics', {})
    valid_stats = (isinstance(stats, dict) and
                   stats.get('rejection_statistics_revision') == REJECTION_STATISTICS_REVISION and
                   all(type(stats.get(key)) is int and stats[key] >= 0 for key in (
                       'tool_format_errors', 'physical_action_rejections',
                       'consecutive_physical_rejections', 'requests_without_native_progress')) and
                   stats['consecutive_physical_rejections'] <= stats['physical_action_rejections'])
    categorized_stop = (stop.get('schema') == CATEGORIZED_REVISION and valid_stats and
                         stop.get('reason_code') in (*common_reasons, 'consecutive_physical_action_rejections'))
    if categorized_stop and stop.get('reason_code') == 'consecutive_physical_action_rejections':
        categorized_stop = (stats['consecutive_physical_rejections'] >= THRESHOLDS['consecutive_action_rejections'] and
                            isinstance(stop.get('thresholds'), dict) and
                            stop.get('thresholds', {}).get('consecutive_physical_action_rejections') ==
                            THRESHOLDS['consecutive_action_rejections'])
    eligible=(not interrupted and not exit_record.get('interrupted') and not failure and
              exit_record.get('controller_exit')==0 and (legacy_stop or categorized_stop) and
              stop.get('valid_policy_stop') is True and stop.get('impossibility_proven') is False and
              outcome.get('evaluation_case')==identity and result.get('evaluation_case')==identity and
              outcome.get('complete') is False and result.get('complete') is False and
              outcome.get('reason')=='policy_early_stop' and result.get('reason')=='policy_early_stop' and
              stop.get('native_step_id')==outcome.get('native_control_steps'))
    if eligible:
        record.update(status='policy_early_stopped', count_as_task_result=True, task_success=False,
                      native_success=None, native_complete=False, native_score=outcome.get('native_score'),
                      early_stop_reason=stop['reason_code'], retryable=False, stop_campaign=False)
        record['evidence']['controller/early_stop.json']=file_record(path)['sha256']
        if categorized_stop:
            record.update(early_stop_revision=CATEGORIZED_REVISION,
                          rejection_statistics=stats)
    else:
        record.update(native_complete=record['status']=='valid_native_result',
                      task_success=record.get('native_success') if record['count_as_task_result'] else None)
    return record
