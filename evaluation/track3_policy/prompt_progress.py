"""Task progression from measured predicates, independent of simulator imports."""


class PromptProgress:
    def __init__(self, contract):
        self.contract = contract
        self.count = len(contract['stages'])
        self.completed = set()
        self.active = set()
        self.failed = None
        self.previous = None
        self.previous_time = None
        self.lost_since = {}
        self.occurrences = {}
        self.reward_logged = False
        self.max_score = 0

    def targets(self, stage_targets=None):
        groups = stage_targets or [set(s['targets']) for s in self.contract['stages']]
        if self.contract['strict_order']:
            index = len(self.completed)
            pending = set(groups[index]) if index < self.count else set()
            for lost in self.completed - self.active:
                pending.update(groups[lost])
            return pending
        return set().union(*(set(groups[i]) for i in range(self.count) if i not in self.active))

    def update(self, now, satisfied, retained=None, started=(), stage_targets=None, final_ready=False,
               order_events=None):
        """Consume a single fresh measured frame.

        `satisfied` includes release gates. `retained` omits gripper-open gates
        for lost events. `started` contains stage indices whose objects were
        newly handled; adapters provide it where prompts forbid beginning the
        next group early. Cover/uncover uses coverage edges instead.
        """
        if self.previous_time is not None and now <= self.previous_time:
            if now == self.previous_time:
                return []
            raise ValueError('simulation time moved backwards without reset')
        if len(satisfied) != self.count or (retained is not None and len(retained) != self.count):
            raise ValueError('one measured predicate per stage required')
        retained = satisfied if retained is None else retained
        rows = []
        current = {i for i, state in enumerate(satisfied) if state}
        rising = current - (self.previous or set())
        if self.previous is None:
            # Initial uncovered blocks are not uncovering actions. The current
            # stage may already be satisfied; future initial states aren't events.
            rising = current & {len(self.completed)} if self.contract['strict_order'] else current
        if order_events is not None:
            rising = set(order_events)
        before_targets = self.targets(stage_targets)
        expected = len(self.completed)
        if self.contract['strict_order'] and self.failed is None:
            illegal = (rising | set(started)) - self.completed - {expected}
            if illegal:
                self.failed = dict(reason='out_of_order', expected_stage=expected + 1,
                                   observed_stages=[i + 1 for i in sorted(illegal)])
                rows.append(dict(kind='order_violation', sim_time_s=now, **self.failed))
        if self.failed is None:
            new = ({expected} & current) if self.contract['strict_order'] else current - self.completed
            # Strict current-stage completion is allowed to persist across frames,
            # but future completion observed earlier has already latched failure.
            for index in sorted(new):
                self.completed.add(index)
            self.active |= new
            if new:
                self.max_score = max(self.max_score, self.contract['scores'][len(self.completed) - 1])
                rows.append(dict(kind='goal_transition', sim_time_s=now,
                                 stage_index=len(self.completed), score=self.max_score,
                                 completed_target_objects=sorted(set().union(*(
                                     set(self.contract['stages'][i]['targets']) for i in new))),
                                 next_target_objects=sorted(self.targets(stage_targets)),
                                 terminal=not self.targets(stage_targets)))
        for index in sorted(self.completed):
            name = f'score_{index + 1:02d}'
            if index in current and self.failed is None:
                self.lost_since.pop(index, None)
                if self.occurrences.get(index, 0) == 0 or index not in self.active:
                    self.active.add(index)
                    self.occurrences[index] = self.occurrences.get(index, 0) + 1
                    rows.append(dict(kind='subtask', subtask=name, source='score', event='completed',
                                     sim_time_s=now, occurrence=self.occurrences[index]))
            elif index in self.active and not retained[index]:
                onset = self.lost_since.setdefault(index, now)
                if now - onset >= 1.0 - 1e-9:
                    self.active.remove(index)
                    rows.append(dict(kind='subtask', subtask=name, source='score', event='lost',
                                     onset_time_s=onset, confirmed_time_s=now,
                                     occurrence=self.occurrences.get(index, 1)))
                    rows.append(dict(kind='goal_state', sim_time_s=now,
                                     current_target_objects=sorted(self.targets(stage_targets))))
            else:
                self.lost_since.pop(index, None)
        success = self.failed is None and len(self.completed) == self.count and final_ready
        for row in rows:
            if row['kind'] == 'goal_transition':
                row['next_target_objects'] = sorted(self.targets(stage_targets))
                row['terminal'] = not self.targets(stage_targets)
        if before_targets != self.targets(stage_targets) and not any(
                row['kind'] in ('goal_transition', 'goal_state') for row in rows):
            rows.append(dict(kind='goal_state', sim_time_s=now,
                             current_target_objects=sorted(self.targets(stage_targets))))
        if success and not self.reward_logged:
            self.reward_logged = True
            rows.append(dict(kind='subtask', subtask='reward_final', source='reward', event='completed',
                             sim_time_s=now, occurrence=1))
        self.previous, self.previous_time = current, now
        return rows

    def score(self, final_ready):
        final_score = self.contract.get('final_score')
        if final_score is not None:
            return final_score if (self.failed is None and final_ready
                                   and len(self.completed) == self.count) else self.max_score
        if self.max_score != 100 or (self.failed is None and final_ready):
            return self.max_score
        return self.contract['scores'][-2] if self.count > 1 else 0
