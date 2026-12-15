"""Measured score and final reward for the six dataset-defined tasks.

The caller must supply the same evidence fields required by the capture
TaskMachine. Missing contact, support, or fluid evidence raises instead of
awarding a score.
"""
import numpy as np

from .episode_binding import resolve_rule_profile
from .six_task_geometry import axis_error_deg, rotation
from .six_task_rules import TaskMachine


class SixTaskScore:
    def __init__(self, initial, rule_profile=None):
        self.rule_profile = resolve_rule_profile(rule_profile)
        self.machine = TaskMachine(initial, rule_profile=self.rule_profile)
        self.task = initial['task_id']
        self.score = 0
        self.reward = False
        self.first_mirror_label = None
        # Score/reward remain historical achievements.  These fields describe
        # whether their physical predicates still hold in the current frame.
        self.active_stages = set()
        self.stage_lost_since = {}
        self.stage_restore_since = {}
        self.stage_occurrences = {}
        self.reward_active = False
        self.reward_lost_since = None
        self.reward_occurrences = 0

    def _first_mirror_complete(self):
        m = self.machine
        if m.failed is not None:
            return None
        for label in sorted(m.initial['targets']):
            def placed(row):
                center = m.center(label, row)
                target = m.initial['targets'][label]
                if np.linalg.norm(center[:2] - target) > 0.015 + 1e-9:
                    return False
                if not m._released_supported(row, [label]):
                    return False
                if label.startswith('loose_short'):
                    direction = rotation(row['poses'][label][3:]).apply([1, 0, 0])
                    yaw = np.degrees(np.arctan2(direction[1], direction[0]))
                    expected_yaw = m.initial.get('short_yaws', {}).get(label, m.initial.get('short_yaw'))
                    if expected_yaw is None or axis_error_deg(yaw, expected_yaw) > 15 + 1e-9:
                        return False
                return True
            if m._stable([label], 0.5, placed):
                return label
        return None

    def _first_mirror_retained(self, label, frame):
        m = self.machine
        if label is None or m.failed is not None:
            return False
        target = m.initial['targets'][label]
        if np.linalg.norm(m.center(label, frame)[:2] - target) > 0.015 + 1e-9:
            return False
        if not m._released_supported(frame, [label]):
            return False
        if label.startswith('loose_short'):
            direction = rotation(frame['poses'][label][3:]).apply([1, 0, 0])
            yaw = np.degrees(np.arctan2(direction[1], direction[0]))
            expected = m.initial.get('short_yaws', {}).get(label, m.initial.get('short_yaw'))
            if expected is None or axis_error_deg(yaw, expected) > 15 + 1e-9:
                return False
        return True

    def _stage_retained(self, score, frame, outcome):
        m = self.machine
        if score == 100:
            return bool(outcome['success'])
        if m.failed is not None:
            return False
        if self.task == 'clear_keyboard_then_close_laptop':
            return bool(m._on_mat(frame))
        if self.task == 'hold_button_until_cue':
            # Holding until the cue is a temporal milestone. Releasing after
            # the cue is required and must not be called a loss of stage 1.
            return m.cue_time is not None and frame['time'] >= m.cue_time
        if self.task == 'mirror_pair_layout':
            return self._first_mirror_retained(self.first_mirror_label, frame)
        return False

    def _retention_events(self, frame, outcome):
        now = float(frame['time'])
        events = []
        achieved = [value for value in (30, 100) if self.score >= value and
                    (value == 100 or self.task in (
                        'clear_keyboard_then_close_laptop', 'hold_button_until_cue',
                        'mirror_pair_layout'))]
        for score in achieved:
            retained = self._stage_retained(score, frame, outcome)
            if retained:
                self.stage_lost_since.pop(score, None)
                if score not in self.active_stages:
                    if self.stage_occurrences.get(score, 0) and self.task in (
                            'clear_keyboard_then_close_laptop', 'mirror_pair_layout') and score == 30:
                        onset = self.stage_restore_since.setdefault(score, now)
                        if now - onset < 0.5 - 1e-9:
                            continue
                    self.stage_restore_since.pop(score, None)
                    self.active_stages.add(score)
                    occurrence = self.stage_occurrences.get(score, 0) + 1
                    self.stage_occurrences[score] = occurrence
                    events.append(dict(score=score, event='completed', occurrence=occurrence))
            elif score in self.active_stages:
                self.stage_restore_since.pop(score, None)
                onset = self.stage_lost_since.setdefault(score, now)
                if now - onset >= 1.0 - 1e-9:
                    self.active_stages.remove(score)
                    self.stage_lost_since.pop(score, None)
                    events.append(dict(score=score, event='lost',
                                       occurrence=self.stage_occurrences[score],
                                       onset_time_s=onset, loss_duration_s=now - onset))
            else:
                self.stage_restore_since.pop(score, None)
        if self.reward:
            if outcome['success']:
                self.reward_lost_since = None
                if not self.reward_active:
                    self.reward_active = True
                    self.reward_occurrences += 1
                    events.append(dict(score=None, event='completed',
                                       occurrence=self.reward_occurrences))
            elif self.reward_active:
                onset = self.reward_lost_since if self.reward_lost_since is not None else now
                self.reward_lost_since = onset
                if now - onset >= 1.0 - 1e-9:
                    self.reward_active = False
                    self.reward_lost_since = None
                    events.append(dict(score=None, event='lost',
                                       occurrence=self.reward_occurrences,
                                       onset_time_s=onset, loss_duration_s=now - onset))
        return events

    def step(self, frame):
        outcome = self.machine.step(frame)
        m = self.machine
        previous = self.score
        if (self.task == 'clear_keyboard_then_close_laptop'
                and m.cleared_at is not None and m.failed is None):
            self.score = max(self.score, 30)
        elif self.task == 'hold_button_until_cue' and m.cue_time is not None:
            if frame['time'] >= m.cue_time and m.failed is None:
                self.score = max(self.score, 30)
        elif self.task == 'mirror_pair_layout':
            first = self._first_mirror_complete()
            if first is not None:
                self.first_mirror_label = self.first_mirror_label or first
                self.score = max(self.score, 30)
        if outcome['success']:
            self.score = 100
            self.reward = True
        completed = []
        if previous < 30 <= self.score and self.task in (
                'clear_keyboard_then_close_laptop', 'hold_button_until_cue',
                'mirror_pair_layout'):
            completed.append(30)
        if previous < 100 <= self.score:
            completed.append(100)
        return {'score': self.score, 'reward': self.reward,
                'new_score_stages': completed,
                'retention_events': self._retention_events(frame, outcome),
                'irreversible_failure': outcome['irreversible_failure'],
                'first_mirror_label': self.first_mirror_label,
                'source_events': outcome['events']}
