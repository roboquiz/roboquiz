"""No ROS/CAN/hardware: continuity proof and mode-witness regression tests."""
import copy
from types import SimpleNamespace
import unittest

from tools.songling_eval_orchestrator.driver_runtime_handoff import (
    ContinuousHandoffMonitor, HandoffError, healthy_feedback,
)


class Fixture:
    def __init__(self):
        self.now = 100.
        self.monitor = ContinuousHandoffMonitor('can_right', clock=lambda: self.now,
                                                 wall=lambda: self.now + 1000.)
        self.frames()

    def frame(self, identifier, data, **changes):
        values = dict(arbitration_id=identifier, data=bytes(data), dlc=8,
                      timestamp=self.now + 1000., is_extended_id=False,
                      is_remote_frame=False, is_error_frame=False, is_fd=False)
        values.update(changes)
        return SimpleNamespace(**values)

    def frames(self, skip=()):
        for i in range(1, 7):
            if 0x260 + i not in skip:
                self.monitor.observe(self.frame(0x260 + i, [0, 230, 0, 30, 25, 0x40, 0, 0]))
        self.monitor.observe(self.frame(0x2A1, [1, 0, 1, 0, 0, 0, 0, 0]))
        for identifier in (0x2A5, 0x2A6, 0x2A7):
            self.monitor.observe(self.frame(identifier, [0] * 8))
        self.monitor.observe(self.frame(0x2A8, (900).to_bytes(4, 'big', signed=True) + bytes([0, 0, 0x40, 0])))

    def source(self):
        source = self.monitor.snapshot()
        source.update(positionModeRecoveryRequired=False,
                      lastModeResetAt=1050., lastModeResetMonotonic=50.,
                      lastModeResetCanTimestamp=1049.999)
        return source

    def pair(self):
        first = self.source()
        self.now += .15
        self.frames()
        return first, self.source()


class HandoffTests(unittest.TestCase):
    def test_original_witness_copied_without_old_frames_or_gate(self):
        f = Fixture()
        one, two = f.pair()
        before = copy.deepcopy(f.monitor._frames)
        witness = f.monitor.transfer(one, two)
        self.assertEqual(f.monitor._frames, before)
        health = f.monitor.snapshot()
        self.assertFalse(health['positionModeRecoveryRequired'])
        self.assertFalse(health['driverEnableFlag'])
        self.assertEqual(health['lastModeResetCanTimestamp'], 1049.999)
        self.assertEqual(witness['lastModeResetAt'], 1050.)
        with self.assertRaises(HandoffError):
            f.monitor.transfer(one, two)

    def test_source_must_postdate_independent_receiver(self):
        f = Fixture()
        one, two = f.pair()
        one['observedAt'] = f.monitor.first_feedback_at - .01
        with self.assertRaisesRegex(HandoffError, 'predates'):
            f.monitor.transfer(one, two)

    def test_distinct_sources_must_advance_and_match_original_reset(self):
        for mutation in ('same', 'different_reset', 'same_raw'):
            with self.subTest(mutation=mutation):
                f = Fixture()
                one, two = f.pair()
                if mutation == 'same': two = copy.deepcopy(one)
                elif mutation == 'different_reset': two['lastModeResetAt'] += .01
                else: two['armStatus']['canTimestamp'] = one['armStatus']['canTimestamp']
                with self.assertRaises(HandoffError): f.monitor.transfer(one, two)
                self.assertTrue(f.monitor.snapshot()['positionModeRecoveryRequired'])

    def test_missing_identity_mode_fault_or_historical_mit_refused(self):
        cases = [dict(canPort='can_left'), dict(positionModeRecoveryRequired=True),
                 dict(requirePositionModeReset=False), dict(lastModeResetAt=None),
                 dict(lastMITAt=1099.), dict(faults=['motor_2:stall']),
                 dict(allMotorsEnabled=False)]
        for change in cases:
            with self.subTest(change=change):
                f = Fixture(); one, two = f.pair(); two.update(change)
                with self.assertRaises(HandoffError):f.monitor.transfer(one, two)

    def test_stale_old_health_refused(self):
        f = Fixture(); one, two = f.pair()
        one['observedAt'] = 1099.
        with self.assertRaises(HandoffError):f.monitor.transfer(one, two)

    def test_raw_stream_gap_is_sticky_even_after_frames_resume(self):
        f = Fixture(); one, two = f.pair()
        f.now += .51
        f.frames()
        self.assertIn('gap', f.monitor.failure)
        with self.assertRaises(HandoffError):f.monitor.transfer(one, two)
        self.assertTrue(f.monitor.snapshot()['positionModeRecoveryRequired'])

    def test_missing_one_motor_cannot_be_hidden_by_other_traffic(self):
        f = Fixture()
        for _ in range(6):
            f.now += .1; f.frames(skip=(0x262,))
        with self.assertRaises(HandoffError):f.monitor.assert_continuity()
        self.assertIn('gap',f.monitor.failure)

    def test_mit_reset_teach_and_bad_frames_sticky_before_and_after_transfer(self):
        events = [(0x151, [1, 1, 0, 0xAD, 0, 0, 0, 0], {}),
                  (0x150, [2, 0, 0, 0, 0, 0, 0, 0], {}),
                  (0x2A1, [2, 0, 1, 1, 0, 0, 0, 0], {}),
                  (0x2A8, [0] * 8, {'dlc':4}),
                  (0x2A8, [0] * 8, {'is_error_frame':True})]
        for transferred in (False, True):
            for identifier, data, changes in events:
                with self.subTest(transferred=transferred,identifier=identifier,changes=changes):
                    f = Fixture(); one, two = f.pair()
                    if transferred:f.monitor.transfer(one,two)
                    f.monitor.observe(f.frame(identifier, data, **changes))
                    self.assertIsNotNone(f.monitor.failure)
                    self.assertTrue(f.monitor.snapshot()['positionModeRecoveryRequired'])

    def test_duplicate_sdk_frames_do_not_override_newer_observations(self):
        f = Fixture(); one,two=f.pair();f.monitor.transfer(one,two)
        current=copy.deepcopy(f.monitor._frames[0x2A8])
        f.monitor.observe(f.frame(0x2A8, [0]*8, timestamp=f.now+1000.-.01))
        f.monitor.observe(f.frame(0x2A8, [0]*8))
        self.assertEqual(f.monitor._frames[0x2A8],current)
        self.assertIsNone(f.monitor.failure)
        self.assertFalse(f.monitor.snapshot()['positionModeRecoveryRequired'])

    def test_buffered_source_cannot_renew_receive_freshness(self):
        f=Fixture()
        f.monitor.observe(f.frame(0x2A8,[0]*8,timestamp=f.now+999.))
        self.assertIsNotNone(f.monitor.failure)

    def test_sdk_commits_only_after_two_full_cohorts_then_standard_reset_recovers(self):
        f=Fixture();one,two=f.pair();f.monitor.transfer(one,two)
        f.monitor._sdk_installed=True
        self.assertFalse(f.monitor.snapshot()['feedbackReady'])
        for cohort in range(2):
            f.now += .05
            f.frames()
            for identifier, frame in list(f.monitor._frames.items()):
                if identifier in (0x150,0x151): continue
                f.monitor.observe_sdk(f.frame(identifier, frame['data']))
            self.assertEqual(f.monitor._committed,cohort==1)
        self.assertTrue(f.monitor.snapshot()['feedbackReady'])
        f.now += .01
        f.monitor.observe_sdk(f.frame(0x151,[1,1,0,0xAD,0,0,0,0]))
        self.assertTrue(f.monitor.snapshot()['positionModeRecoveryRequired'])
        f.now += .01
        f.monitor.observe_sdk(f.frame(0x150,[2,0,0,0,0,0,0,0]))
        self.assertFalse(f.monitor.snapshot()['positionModeRecoveryRequired'])
        self.assertEqual(f.monitor.snapshot()['lastModeResetAt'],f.now+1000.)

    def test_passive_frames_ignored_after_sdk_commit_and_cannot_mask_disconnect(self):
        f=Fixture();one,two=f.pair();f.monitor.transfer(one,two)
        f.monitor._sdk_installed=True
        for _ in range(2):
            f.now+=.05;f.frames()
            for identifier,frame in list(f.monitor._frames.items()):
                f.monitor.observe_sdk(f.frame(identifier,frame['data']))
        self.assertTrue(f.monitor._committed)
        before=copy.deepcopy(f.monitor._frames)
        f.now+=.6
        for identifier,frame in before.items():
            f.monitor.observe_passive(f.frame(identifier,frame['data']))
        self.assertEqual(before,f.monitor._frames)
        health=f.monitor.snapshot()
        self.assertFalse(health['feedbackReady'])
        self.assertTrue(health['positionModeRecoveryRequired'])

    def test_old_strict_negative_gripper_only_allowed_in_one_mm_envelope(self):
        f=Fixture();health=f.source()
        health['feedbackReady']=False
        health['gripper'].update(raw=-300,metres=-.0003,withinCommandRange=False)
        healthy_feedback(health,'can_right',f.now+1000.)
        health['gripper']['raw']=-1001
        with self.assertRaisesRegex(HandoffError,'gripper'):
            healthy_feedback(health,'can_right',f.now+1000.)


if __name__ == '__main__':
    unittest.main()
