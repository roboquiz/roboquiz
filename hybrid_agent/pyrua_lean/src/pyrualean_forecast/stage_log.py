"""Read-only native criterion stage log (v15 change B; switch PYRUALEAN_STAGE_LOG=1, default off).

offline_diagnostics/stage_log.jsonl: a ``structure`` line at attach (every registered check stage, query, trigger check / query,
final check and score mode, stringified), then one ``progress`` line after every native take_action_batch (RewardManager.step has
run inside it) and one after every is_episode_end (get_reward(final_check=True) has run inside it).
Only attributes are read: no check / step / get_* / call_func_parser method of the reward manager or the parser is called, so the
native criterion evaluation is exactly as without the log.  (The track3 reward-manager sink is not used: it belongs to a newer reward
manager that changes predicate evaluation.)
``derived_reward`` mirrors the native get_reward rule from the attributes: success flag set, no check / final check / trigger
check stage left, every query and trigger query at exactly its aim.  Before the final check runs, final stages are still pending, so
the episode-end line is the one to compare with environment_success.
"""
import json
import os
import time

VERSION = 'stage_log_v1'
FILE = 'stage_log.jsonl'
SWITCH = 'PYRUALEAN_STAGE_LOG'


def enabled():
    return os.environ.get(SWITCH) == '1'


def text(value, limit=400):
    try:
        out = repr(value)
    except Exception as error:   # noqa: BLE001
        out = f'<unrepresentable {type(error).__name__}>'
    return out if len(out) <= limit else out[:limit] + '...'


def _first(seq, idx=0):
    try:
        return seq[idx]
    except Exception:
        return None


def structure(rm, env_idx=0):
    checks = list(rm.check_list[env_idx])
    return dict(check_stages=[[text(c) for c in stage] if isinstance(stage, (list, tuple)) else [text(stage)] for stage in checks],
                total_check_stages=len(checks),
                queries=[dict(checks=[text(c) for c in q[0]], aim=q[1]) for q in rm.query_list[env_idx]],
                trigger_checks=[dict(condition=[text(c) for c in t[0]], checks=[text(c) for c in t[1]], mode=t[2]) for t in rm.trigger_check_list[env_idx]],
                trigger_queries=[dict(condition=[text(c) for c in t[0]], checks=[text(c) for c in t[1]], mode=t[2], aim=t[4])
                                 for t in rm.trigger_query_list[env_idx]],
                final_check_stages=[[text(c) for c in stage] for stage in rm.final_check_list[env_idx]],
                score_mode=(_first(rm.score_meta, env_idx) or {}).get('mode'),
                final_score_mode=(_first(getattr(rm, 'final_score_meta', []), env_idx) or {}).get('mode'),
                score_entries=len(_first(getattr(rm, 'score_list', []), env_idx) or []))


def progress(env, rm, total, env_idx=0):
    queries = [dict(aim=q[1], current=q[2]) for q in rm.query_list[env_idx]]
    trigger_queries = [dict(aim=t[4], current=t[5], pre_status=t[3]) for t in rm.trigger_query_list[env_idx]]
    remaining = len(rm.check_list[env_idx])
    success = bool(env.success[env_idx])
    final_left = len(rm.final_check_list[env_idx])
    trigger_left = len(rm.trigger_check_list[env_idx])
    derived = (success and remaining == 0 and final_left == 0 and trigger_left == 0
               and all(q['current'] == q['aim'] for q in queries) and all(q['current'] == q['aim'] for q in trigger_queries))
    return dict(remaining_check_stages=remaining, completed_check_stages=total - remaining, total_check_stages=total,
                subtask_progress=(total - remaining) / total if total else None,
                queries=queries, query_over_aim=any(q['current'] > q['aim'] for q in queries),
                trigger_checks_left=trigger_left, trigger_check_pre_status=[t[3] for t in rm.trigger_check_list[env_idx]],
                trigger_queries=trigger_queries, final_check_stages_left=final_left,
                score=dict(mode=(_first(rm.score_meta, env_idx) or {}).get('mode'),
                           completed_count=_first(getattr(rm, 'score_completed_count', []), env_idx),
                           achieved=_first(getattr(rm, 'score_achieved', []), env_idx)),
                final_score=dict(mode=(_first(getattr(rm, 'final_score_meta', []), env_idx) or {}).get('mode'),
                                 completed_count=_first(getattr(rm, 'final_score_completed_count', []), env_idx)),
                success_flag=success, end_flag=bool(_first(getattr(env, 'end_flag', []), env_idx)),
                derived_reward=1.0 if derived else 0.0)


class StageLog:
    def __init__(self, path, env, observer):
        self.path, self.env, self.observer = path, env, observer
        self.rm = env.reward_manager
        value = structure(self.rm)
        self.total = value['total_check_stages']
        self.write(dict(kind='structure', version=VERSION, unix=time.time(), env_idx=0, read_only=True,
                        source='attributes of the native RewardManager (no check / step / get_* call)', **value))
        self.record('attach')

    def write(self, value):
        with self.path.open('a') as stream:
            stream.write(json.dumps(value, default=str, allow_nan=False) + '\n')

    def record(self, trigger, **extra):
        try:
            taken = getattr(self.env, 'take_action_cnt', None)
            row = dict(kind='progress', version=VERSION, unix=time.time(), trigger=trigger,
                       action_step=int(taken[0]) if taken is not None else None,
                       physics_step=getattr(getattr(self.env, 'sim', None), '_sim_step_counter', None),
                       **progress(self.env, self.rm, self.total), **extra)
            self.write(row)
        except Exception as error:   # noqa: BLE001 - the log never changes the episode
            self.observer.warning(error)
