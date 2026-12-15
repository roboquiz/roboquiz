"""Bridge measured task frames into native RoboDojo score/reward logging.

The simulator must provide _measured_task_frame(env_idx), including the
contact, support, joint and particle fields consumed by six_task_rules.
The adapter refuses to score when that evidence is unavailable.
"""
from .episode_binding import load_episode, resolve_rule_profile
from .task_contracts import episode_contract
from .six_task_score import SixTaskScore


class SixTaskRuntimeAdapter:
    def __init__(self, env, index, rule_profile=None):
        provider = getattr(env, '_measured_task_frame', None)
        if not callable(provider):
            raise RuntimeError(
                f'{env.task_name}: measured-frame provider is required for physical score/reward')
        self.env = env
        self.index = index
        self.provider = provider
        self.rm = env.reward_manager
        self.rule_profile = resolve_rule_profile(rule_profile)
        layout, manifest, initial = load_episode(env, index, rule_profile=self.rule_profile)
        self.contract = episode_contract(env.task_name, layout, manifest, initial, rule_profile=self.rule_profile)
        self.judge = SixTaskScore(initial, rule_profile=self.rule_profile)
        self.catalog_sent = False
        self.last_time = None
        self.last_targets = set(self.contract['initial_target_objects'])
        self.reward_logged = False
        self.cue_visual_logged = False

    def _emit(self, row):
        self.rm._emit_subtask(self.index, row)

    def step(self):
        now = float(self.rm._subtask_time())
        if self.last_time == now:
            return
        frame = self.provider(self.index)
        if self.env.task_name in ('clear_keyboard_then_close_laptop',
                                  'mirror_pair_layout', 'place_between_references'):
            # Read the current physical step, bypassing the action-step predicate cache.
            frame['robots_home'] = bool(self.rm.func_parser.all_robot_back_to_origin({
                'env_idx': self.index, 'pos_threshold': 0.15, 'rot_threshold': 20}))
        if abs(float(frame['time']) - now) > 1e-9:
            raise ValueError('measured physical frame time differs from reward clock')
        if not self.catalog_sent:
            self._emit({'kind': 'goal_catalog', 'goal_sets': self.contract,
                        'sim_time_s': now})
            self._emit({'kind': 'subtask_catalog', 'id': 'reward_final',
                        'source': 'reward', 'definition': 'measured_task_machine',
                        'conditions': self.contract['reward_conditions'],
                        'event_policy': 'completed_and_lost', 'loss_event': True,
                        'loss_dwell_s': 1.0,
                        'sim_time_s': now})
            for i, stage in enumerate(self.contract['stages'], 1):
                self._emit({'kind': 'subtask_catalog', 'id': f'score_{i:02d}',
                            'source': 'score', 'stage_index': i,
                            'score': self.contract['scores'][i - 1],
                            'conditions': stage.get('score_conditions', []),
                            'event_policy': 'completed_and_lost',
                            'loss_event': True,
                            'loss_dwell_s': 1.0,
                            'sim_time_s': now})
            self.catalog_sent = True
        result = self.judge.step(frame)
        if (self.env.task_name == 'hold_button_until_cue'
                and not self.cue_visual_logged
                and self.judge.machine.cue_time is not None
                and now >= self.judge.machine.cue_time):
            self.env._six_task_physics.visual.set_cue()
            self._emit({'kind': 'visual_cue', 'object': 'button',
                        'color': 'blue', 'sim_time_s': now})
            self.cue_visual_logged = True
        for score in result['new_score_stages']:
            index = self.contract['scores'].index(score) + 1
            if score == 100:
                done = self.last_targets
                following = set()
            elif self.env.task_name == 'clear_keyboard_then_close_laptop':
                done = self.last_targets
                following = {'laptop'}
            elif self.env.task_name == 'hold_button_until_cue':
                done = set()
                following = {'mallet', 'button'}
            elif self.env.task_name == 'mirror_pair_layout':
                done = {result['first_mirror_label']}
                following = {'loose_block', 'loose_short'} - done
            else:
                done = set()
                following = self.last_targets
            self._emit({'kind': 'goal_transition', 'sim_time_s': now,
                        'stage_index': index, 'score': score,
                        'completed_target_objects': sorted(done),
                        'next_target_objects': sorted(following),
                        'terminal': score == 100})
            self.last_targets = following
        for event in result['retention_events']:
            score = event['score']
            subtask = ('reward_final' if score is None else
                       f"score_{self.contract['scores'].index(score) + 1:02d}")
            self._emit({'kind': 'subtask', 'subtask': subtask,
                        'source': 'reward' if score is None else 'score',
                        'event': event['event'], 'sim_time_s': now,
                        'occurrence': event['occurrence'],
                        **({key: event[key] for key in ('onset_time_s', 'loss_duration_s')
                           if key in event}),
                        **({'confirmed_time_s': now} if event['event'] == 'lost' else {})})
        if result['irreversible_failure']:
            self.rm._mark_env_failed(self.index)
        self.last_time = now

    @property
    def reward(self):
        return float(self.judge.reward and self.env.success[self.index])

    @property
    def score(self):
        return self.judge.score


class SixTaskMixin:
    def reset(self, seed=None, options=None):
        # The previous episode adapter must not sample during TaskEnv reset
        # while scene objects are being replaced and physics is settling.
        manager = getattr(self, "reward_manager", None)
        if manager is not None:
            manager.prompt_adapters = []
            manager._subtask_start_tick = None
            manager._subtask_event_sink = None
        provider = getattr(self, "_six_task_physics", None)
        if provider is not None:
            provider.close()
            self._six_task_physics = None
            self._measured_task_frame = None
        return super().reset(seed=seed, options=options)

    def close(self):
        provider = getattr(self, '_six_task_physics', None)
        if provider is not None:
            provider.close()
            self._six_task_physics = None
        return super().close()

    def sim_step(self, render=True):
        result = super().sim_step(render=render)
        # Score from each simulator observation step, including the steps
        # between policy requests. The reward-manager call at chunk end is
        # deduplicated by SixTaskRuntimeAdapter.last_time.
        manager = getattr(self, 'reward_manager', None)
        if manager is not None and manager._subtask_start_tick is not None:
            for adapter in manager.prompt_adapters:
                adapter.step()
        return result

    def run_reward(self, rule_profile=None):
        profile = resolve_rule_profile(rule_profile)
        _, _, initial = load_episode(self, 0, rule_profile=profile)
        if self.task_name in ('find_category_outlier', 'place_between_references',
                              'mirror_pair_layout'):
            from .six_task_provider import RigidTaskFrameProvider
            provider_class = RigidTaskFrameProvider
        else:
            from .six_task_advanced import AdvancedTaskFrameProvider
            provider_class = AdvancedTaskFrameProvider
        self._six_task_physics = provider_class(self, 0, initial)
        self._measured_task_frame = self._six_task_physics
        self.reward_manager.prompt_adapters = [
            SixTaskRuntimeAdapter(self, i, rule_profile=profile) for i in range(self.num_envs)]
        def sample_after_physics_step():
            if self.reward_manager._subtask_start_tick is not None:
                for adapter in self.reward_manager.prompt_adapters:
                    adapter.step()
        self.sim.physical_observation_hook = sample_after_physics_step

    def get_score(self):
        if not self.reward_manager.prompt_adapters:
            raise RuntimeError('run_reward must bind measured rules before get_score')

    def gen_instruction(self, env_idx):
        return [load_episode(self, env_idx)[1]['instruction']]
