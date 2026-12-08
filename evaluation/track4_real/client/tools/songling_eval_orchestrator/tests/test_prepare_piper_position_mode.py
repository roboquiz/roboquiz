import copy
import importlib
import threading
import time
import unittest
from enum import IntEnum
from types import SimpleNamespace
from unittest.mock import patch

from tools.songling_eval_orchestrator.prepare_piper_position_mode import (
    ENABLE, RESET, PassiveTraffic, Recovery, RecoveryError, SDKActuator,
    assert_idle, driver_health, main, parser,
)


class Fixture:
    def __init__(self):
        self.now, self.actions, self.closed, self.acks = 10., [], [], []
        self.enabled = dict(left=True, right=True)
        self.reset_at, self.ack_at = {}, {}
        self.events, self.created = [], []
        self.bad_reset = False
        self.mutate = lambda status: None
        self.sleep_hook = lambda: None
        self.traffic = SimpleNamespace(check=lambda: None, wait_quiet=self.sleep)
        self.recovery = Recovery(self.status, self.traffic, self.factory, self.ack,
                                 self.log, clock=lambda: self.now, wall=lambda: self.now + 1000.,
                                 sleep=self.sleep, timeout=1.5, stable_sec=.1)

    def log(self, event, **details):
        self.events.append((event, details))

    def sleep(self, duration):
        self.now += duration
        self.sleep_hook()

    def status(self):
        now = self.now + 1000.
        def health(arm):
            sample = {"fresh": True, "canTimestamp": now-.001}
            return {"schemaVersion": 1, "canPort": "can_" + arm, "observedAt": now,
                    "feedbackReady": True, "faults": [], "enableRequestPending": False,
                    "motorFaults": [], "allMotorFeedbackFresh": True,
                    "requirePositionModeReset": True,
                    "positionModeRecoveryRequired": arm not in self.reset_at,
                    "lastModeResetAt": self.reset_at.get(arm),
                    "lastModeResetMonotonic": None if arm not in self.reset_at else self.reset_at[arm]-1000.,
                    "allMotorsEnabled": self.enabled[arm],
                    "driverEnableFlag": arm in self.ack_at and self.now >= self.ack_at[arm] + .1,
                    "motors": [dict(sample, motorId=i, enabled=self.enabled[arm], faults=[],
                                    rawStatus=0x40 if self.enabled[arm] else 0) for i in range(1, 7)],
                    "armStatus": dict(sample, armStatus=0, errorCode=0),
                    "joints": {"pairs": [dict(sample) for _ in range(3)], "radians": [.1, .2, -.2, 0., .3, 0.]},
                    "gripper": dict(sample, metres=.001, faults=[], enabled=True,
                                    withinCommandRange=True, rawStatus=0x40)}
        status = {"current": None, "client": {"running": False},
                  "motion": {"emergencyStopLatched": True, "state": "emergency_stopped",
                             "stopInProgress": False, "inhibited": False,
                             "controller": {"homing": False, "holding": False,
                                            "driverHealth": {arm: {"value": health(arm)} for arm in ("left", "right")}}}}
        self.mutate(status)
        return status

    def factory(self, arm, port):
        self.created.append(arm)
        def reset():
            self.actions.append((arm, "reset"))
            if not self.bad_reset:
                self.enabled[arm] = False
                self.reset_at[arm] = self.now + 1000.
        def enable():
            self.actions.append((arm, "enable"))
            self.enabled[arm] = True
        return SimpleNamespace(reset=reset, enable=enable, close=lambda: self.closed.append(arm))

    def ack(self, port):
        arm = port.removeprefix("can_") if hasattr(str, "removeprefix") else port[4:]
        self.acks.append(arm)
        self.ack_at[arm] = self.now
        return {"success": True, "code": "already_enabled", "commandsSent": False}

    def run(self):
        return self.recovery.run(True, True, True)


class RecoveryTests(unittest.TestCase):
    def test_small_closed_offset_is_validated_without_rewriting_recovery_evidence(self):
        for raw in (-.0003, -.001):
            with self.subTest(raw=raw):
                f = Fixture()
                def negative_gripper(status):
                    grip = status['motion']['controller']['driverHealth']['right']['value']['gripper']
                    grip.update(metres=raw, raw=round(raw * 1e6), withinCommandRange=False,
                                withinFeedbackRange=True, controlMetres=0., zeroCorrectionMetres=-raw)
                f.mutate = negative_gripper
                status = f.status()
                original = copy.deepcopy(status)
                health = driver_health(status, 'right', 'can_right', f.now + 1000.)
                self.assertEqual(health['gripper']['metres'], raw)
                self.assertEqual(health['gripper']['raw'], round(raw * 1e6))
                self.assertEqual(status, original)
                result = f.recovery.run()
                self.assertTrue(result['diagnosticOnly'])
                self.assertTrue(result['recoveryReady'])
                self.assertEqual(f.created + f.actions + f.acks, [])
                for supported, disconnected in ((False, False), (True, False), (False, True)):
                    with self.assertRaisesRegex(RecoveryError, 'BOTH'):
                        f.recovery.run(True, supported, disconnected)
                self.assertEqual(f.created + f.actions + f.acks, [])

    def test_closed_offset_does_not_admit_out_of_range_or_nonfinite_recovery_feedback(self):
        for raw in (-.001001, -.0072, .080001, float('nan'), True):
            with self.subTest(raw=raw):
                f = Fixture()
                def invalid_gripper(status):
                    status['motion']['controller']['driverHealth']['right']['value']['gripper']['metres'] = raw
                f.mutate = invalid_gripper
                with self.assertRaisesRegex(RecoveryError, 'invalid gripper feedback'):
                    f.run()
                self.assertEqual(f.created + f.actions + f.acks, [])

    def test_initial_target_limit_exception_remains_strict_with_negative_gripper(self):
        f = Fixture()
        self.initial_target_fault(f)
        fault_mutator = f.mutate
        def mutate(status):
            fault_mutator(status)
            status['motion']['controller']['driverHealth']['right']['value']['gripper'].update(
                metres=-.0003, withinCommandRange=False)
        f.mutate = mutate
        with self.assertRaises(RecoveryError):
            f.recovery.run(True, True, True, allow_initial_target_limit_fault=True)
        self.assertEqual(f.created + f.actions + f.acks, [])

    @staticmethod
    def initial_target_fault(fixture):
        def mutate(status):
            for arm in ("left", "right"):
                if arm not in fixture.reset_at:
                    health = status["motion"]["controller"]["driverHealth"][arm]["value"]
                    health["faults"] = ["arm_status:4"]
                    health["armStatus"].update(armStatus=4, errorCode=0)
        fixture.mutate = mutate

    def test_default_diagnosis_never_constructs_actuator_or_acks_driver(self):
        f = Fixture()
        result = f.recovery.run()
        self.assertTrue(result["diagnosticOnly"])
        self.assertTrue(result["recoveryReady"])
        self.assertEqual(f.created + f.actions + f.acks, [])
        self.assertFalse(parser().parse_args([]).execute)

    def test_both_confirmations_required_before_even_reading_status(self):
        for supported, disconnected in [(False, False), (True, False), (False, True)]:
            f = Fixture()
            f.recovery.status = lambda: self.fail("must not inspect hardware before checking confirmations")
            with self.assertRaises(RecoveryError):
                f.recovery.run(True, supported, disconnected)
            self.assertEqual(f.actions, [])
        with patch("tools.songling_eval_orchestrator.prepare_piper_position_mode.PassiveTraffic") as traffic:
            with self.assertRaises(SystemExit):
                main(["--execute"])
            traffic.assert_not_called()

    def test_success_is_four_exact_actions_and_leaves_latch_set(self):
        f = Fixture()
        result = f.run()
        self.assertEqual(f.actions, [("left", "reset"), ("right", "reset"), ("left", "enable"), ("right", "enable")])
        self.assertEqual(result["commandsSent"], 4)
        self.assertFalse(result["homePerformed"])
        self.assertTrue(f.status()["motion"]["emergencyStopLatched"])
        self.assertEqual(f.acks, ["left", "right"])
        self.assertEqual(f.closed, ["left", "right"])
        self.assertTrue(all(v["value"]["driverEnableFlag"] for v in f.status()["motion"]["controller"]["driverHealth"].values()))

    def test_busy_unknown_or_unlatched_state_refuses_before_factory(self):
        mutations = [lambda s: s.update(current={"status": "setup_failed"}),
                     lambda s: s["client"].update(running=True),
                     lambda s: s["motion"].update(emergencyStopLatched=False),
                     lambda s: s["motion"].update(stopInProgress=True),
                     lambda s: s["motion"].update(inhibited=True),
                     lambda s: s["motion"]["controller"].update(homing=True),
                     lambda s: s["motion"]["controller"].update(holding=True),
                     lambda s: s["motion"]["controller"].pop("holding")]
        for mutate in mutations:
            f = Fixture(); f.mutate = mutate
            with self.assertRaises(RecoveryError): f.run()
            self.assertEqual(f.created, [])

    def test_retained_terminal_record_allows_idle_check_without_mutating_record(self):
        for state in ("client_failed", "stopped", "scored", "finalized"):
            with self.subTest(state=state):
                status = Fixture().status()
                status["current"] = {"status": state, "recordingStarted": False,
                                     "packagePath": "/retained/failed-rollout", "score": None}
                status["motion"]["state"] = "home_failed"
                original = copy.deepcopy(status)
                assert_idle(status)
                self.assertEqual(status, original)

    def test_retained_record_with_active_or_unknown_recording_or_status_refuses(self):
        for current in (
                {"status": "client_failed", "recordingStarted": True},
                {"status": "client_failed"},
                {"status": "client_failed", "recordingStarted": None},
                {"status": "client_failed", "recordingStarted": 0},
                {"status": "running", "recordingStarted": False},
                {"status": "starting", "recordingStarted": False},
                {"status": "finalizing", "recordingStarted": False},
                {"status": "setup_failed", "recordingStarted": False},
                {"recordingStarted": False}, {}, "missing"):
            with self.subTest(current=current):
                status = Fixture().status()
                status["current"] = current
                with self.assertRaises(RecoveryError):
                    assert_idle(status)
        status = Fixture().status()
        del status["current"]
        with self.assertRaises(RecoveryError):
            assert_idle(status)

    def test_home_failed_with_retained_record_still_requires_every_idle_field(self):
        mutations = [lambda s: s["client"].update(running=True),
                     lambda s: s["client"].pop("running"),
                     lambda s: s["motion"].update(emergencyStopLatched=False),
                     lambda s: s["motion"].pop("emergencyStopLatched"),
                     lambda s: s["motion"].update(stopInProgress=True),
                     lambda s: s["motion"]["controller"].update(homing=True),
                     lambda s: s["motion"]["controller"].update(holding=True),
                     lambda s: s["motion"]["controller"].pop("holding"),
                     lambda s: s["motion"].update(state="homing"),
                     lambda s: s["motion"].update(inhibited=True)]
        for mutation in mutations:
            status = Fixture().status()
            status["current"] = {"status": "client_failed", "recordingStarted": False}
            status["motion"]["state"] = "home_failed"
            mutation(status)
            with self.assertRaises(RecoveryError):
                assert_idle(status)

    def test_retained_failed_record_does_not_bypass_driver_fault_exception(self):
        f = Fixture()
        self.initial_target_fault(f)
        fault_mutator = f.mutate
        def retained_failure(status):
            fault_mutator(status)
            status["current"] = {"status": "client_failed", "recordingStarted": False,
                                 "packagePath": "/retained/failed-rollout"}
            status["motion"]["state"] = "home_failed"
        f.mutate = retained_failure
        with self.assertRaises(RecoveryError):
            f.recovery.run()
        result = f.recovery.run(allow_initial_target_limit_fault=True)
        self.assertTrue(result["diagnosticOnly"])
        self.assertEqual(f.created + f.actions + f.acks, [])
        self.assertEqual(f.status()["current"]["packagePath"], "/retained/failed-rollout")

    def test_legacy_driver_is_diagnostic_unknown_and_execute_refuses_before_reset(self):
        f = Fixture()
        f.mutate = lambda s: s["motion"]["controller"]["driverHealth"]["left"]["value"].pop("lastModeResetMonotonic")
        result = f.recovery.run()
        self.assertFalse(result["recoveryReady"])
        with self.assertRaisesRegex(RecoveryError, "capability"): f.run()
        self.assertEqual(f.created, [])

    def test_reset_without_new_disabled_ack_times_out_without_enable(self):
        f = Fixture(); f.bad_reset = True
        with self.assertRaisesRegex(RecoveryError, "timed out"): f.run()
        self.assertEqual(f.actions, [("left", "reset")])
        self.assertEqual(f.closed, ["left", "right"])

    def test_pre_request_motor_cache_cannot_confirm_reset(self):
        f = Fixture()
        def mutate(s):
            if "left" in f.reset_at:
                s["motion"]["controller"]["driverHealth"]["left"]["value"]["motors"][5]["canTimestamp"] = f.reset_at["left"] - .01
        f.mutate = mutate
        with self.assertRaisesRegex(RecoveryError, "timed out"): f.run()
        self.assertEqual(f.actions, [("left", "reset")])

    def test_negative_gripper_stale_publication_or_fault_refuses_before_actions(self):
        for mutation in [lambda h: h.update(observedAt=0.), lambda h: h["gripper"].update(metres=-.0072),
                         lambda h: h.update(faults=["arm_error:63"]),
                         lambda h: h.update(enableRequestPending=True)]:
            f = Fixture()
            f.mutate = lambda s: mutation(s["motion"]["controller"]["driverHealth"]["left"]["value"])
            with self.assertRaises(RecoveryError): f.run()
            self.assertEqual(f.actions, [])

    def test_foreign_command_during_recovery_aborts_without_automatic_cleanup_commands(self):
        f = Fixture()
        def check():
            if f.actions: raise RecoveryError("foreign frame")
        f.traffic.check = check
        with self.assertRaisesRegex(RecoveryError, "foreign frame"): f.run()
        self.assertEqual(f.actions, [("left", "reset")])

    def test_evaluator_becoming_active_aborts_next_action(self):
        f = Fixture()
        f.mutate = lambda s: s["motion"]["controller"].update(holding=bool(f.actions))
        with self.assertRaisesRegex(RecoveryError, "Evaluator"): f.run()
        self.assertEqual(f.actions, [("left", "reset")])

    def test_unexpected_enable_between_reset_and_enable_is_rejected(self):
        f = Fixture()
        def hook():
            if ("right", "reset") in f.actions: f.enabled["left"] = True
        f.sleep_hook = hook
        with self.assertRaisesRegex(RecoveryError, "changed unexpectedly"): f.run()
        self.assertEqual(f.actions, [("left", "reset"), ("right", "reset")])

    def test_driver_ack_must_be_command_free(self):
        f = Fixture()
        f.recovery.acknowledge = lambda port: {"success": True, "code": "already_enabled", "commandsSent": True}
        with self.assertRaisesRegex(RecoveryError, "command-free"): f.run()
        self.assertEqual(len(f.actions), 4)

    def test_initial_target_limit_fault_is_opt_in_and_diagnosis_stays_read_only(self):
        f = Fixture(); self.initial_target_fault(f)
        with self.assertRaises(RecoveryError):
            f.run()
        self.assertEqual(f.created + f.actions + f.acks, [])
        result = f.recovery.run(allow_initial_target_limit_fault=True)
        self.assertTrue(result["diagnosticOnly"])
        self.assertEqual(result["initialTargetLimitFaultArms"], ["left", "right"])
        self.assertEqual(f.created + f.actions + f.acks, [])
        self.assertFalse(parser().parse_args([]).allow_initial_target_limit_fault)
        self.assertTrue(parser().parse_args(["--allow-initial-target-limit-fault"]).allow_initial_target_limit_fault)

    def test_explicit_initial_target_limit_recovery_keeps_four_frame_sequence_and_journal(self):
        f = Fixture(); self.initial_target_fault(f)
        result = f.recovery.run(True, True, True, allow_initial_target_limit_fault=True)
        self.assertEqual(f.actions, [("left", "reset"), ("right", "reset"), ("left", "enable"), ("right", "enable")])
        self.assertEqual(result["commandsSent"], 4)
        self.assertEqual(result["initialTargetLimitFaultArms"], ["left", "right"])
        self.assertFalse(result["homePerformed"])
        accepted = [event for name, event in f.events if name == "initial_target_limit_fault_accepted"]
        self.assertEqual([event["arm"] for event in accepted], ["left", "right"])
        self.assertTrue(all(event["health"]["faults"] == ["arm_status:4"] for event in accepted))
        self.assertTrue(next(event for name, event in f.events if name == "begin")["allowInitialTargetLimitFault"])
        self.assertTrue(f.status()["motion"]["emergencyStopLatched"])

    def test_initial_fault_exception_rejects_other_faults_missing_state_and_inconsistent_raw_status(self):
        mutations = [
            lambda h: h.update(faults=["arm_status:5"]),
            lambda h: h.update(faults=["arm_status:4", "arm_error:63"]),
            lambda h: h.update(faults=["arm_status:4", "arm_status:4"]),
            lambda h: h["armStatus"].update(armStatus=5),
            lambda h: h["armStatus"].pop("armStatus"),
            lambda h: h["armStatus"].update(errorCode=1),
            lambda h: h["armStatus"].update(errorCode=False),
            lambda h: h["armStatus"].pop("errorCode"),
            lambda h: h.pop("armStatus"),
            lambda h: h.update(motorFaults=["motor_1:driver_error"]),
            lambda h: h.pop("motorFaults"),
            lambda h: h.update(allMotorFeedbackFresh=False),
            lambda h: h.update(allMotorsEnabled=False),
            lambda h: h["motors"][0].update(faults=["overcurrent"]),
            lambda h: h["motors"][0].pop("faults"),
            lambda h: h["motors"][0].update(rawStatus=0x60),
            lambda h: h["motors"][0].pop("rawStatus"),
            lambda h: h["motors"][0].update(enabled=False),
            lambda h: h["gripper"].update(faults=["sensor_error"]),
            lambda h: h["gripper"].pop("faults"),
            lambda h: h["gripper"].update(rawStatus=0x50),
            lambda h: h["gripper"].pop("rawStatus"),
            lambda h: h["gripper"].update(enabled=False),
            lambda h: h["gripper"].update(withinCommandRange=False),
            lambda h: h["gripper"].update(metres=-.0072),
            lambda h: h.update(feedbackReady=False),
        ]
        for index, mutate in enumerate(mutations):
            with self.subTest(index=index):
                f = Fixture(); self.initial_target_fault(f)
                base_mutation = f.mutate
                def bad_status(status):
                    base_mutation(status)
                    mutate(status["motion"]["controller"]["driverHealth"]["left"]["value"])
                f.mutate = bad_status
                with self.assertRaises(RecoveryError):
                    f.recovery.run(True, True, True, allow_initial_target_limit_fault=True)
                self.assertEqual(f.created + f.actions + f.acks, [])

    def test_target_limit_fault_after_reset_never_receives_exception(self):
        f = Fixture(); self.initial_target_fault(f)
        original = f.mutate
        def mutate(status):
            original(status)
            if "left" in f.reset_at:
                health = status["motion"]["controller"]["driverHealth"]["left"]["value"]
                health["faults"] = ["arm_status:4"]
                health["armStatus"].update(armStatus=4, errorCode=0)
        f.mutate = mutate
        with self.assertRaisesRegex(RecoveryError, "timed out"):
            f.recovery.run(True, True, True, allow_initial_target_limit_fault=True)
        self.assertEqual(f.actions, [("left", "reset")])
        self.assertEqual(f.acks, [])
        self.assertEqual(f.closed, ["left", "right"])

    def test_fault_not_present_initially_cannot_be_allowed_later(self):
        f = Fixture()
        def mutate(status):
            if f.now > 10.1:
                health = status["motion"]["controller"]["driverHealth"]["left"]["value"]
                health["faults"] = ["arm_status:4"]
                health["armStatus"].update(armStatus=4, errorCode=0)
        f.mutate = mutate
        with self.assertRaises(RecoveryError):
            f.recovery.run(True, True, True, allow_initial_target_limit_fault=True)
        self.assertEqual(f.actions + f.acks, [])

    def test_after_request_health_cannot_opt_into_initial_fault_exception(self):
        f = Fixture(); self.initial_target_fault(f)
        status = f.status()
        for kwargs in ({"after": 1009.0}, {"after": 1009.0, "require_reset": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(RecoveryError):
                driver_health(status, "left", "can_left", 1010.0,
                              allow_initial_target_limit_fault=True, **kwargs)

    def test_soft_fault_option_does_not_replace_physical_confirmations(self):
        f = Fixture(); self.initial_target_fault(f)
        for supported, disconnected in ((False, True), (True, False), (False, False)):
            with self.assertRaises(RecoveryError):
                f.recovery.run(True, supported, disconnected, allow_initial_target_limit_fault=True)
        self.assertEqual(f.created + f.actions + f.acks, [])


class TrafficTests(unittest.TestCase):
    def monitor(self):
        monitor = object.__new__(PassiveTraffic)
        monitor.log = lambda *a, **k: None
        monitor.lock = threading.Lock()
        monitor.expected, monitor.error = {}, None
        return monitor

    def frame(self, frame, is_rx=False):
        return SimpleNamespace(arbitration_id=frame[0], data=frame[1], dlc=8,
                               is_error_frame=False, is_extended_id=False, is_remote_frame=False, is_rx=is_rx)

    def test_only_expected_local_frame_is_allowed_once(self):
        m = self.monitor(); m.expect("can_left", RESET)
        m.observe("can_left", self.frame(RESET)); m.check()
        m.observe("can_left", self.frame(RESET))
        with self.assertRaises(RecoveryError): m.check()

    def test_remote_lookalike_or_mit_control_is_rejected(self):
        for frame, is_rx in [(RESET, True), ((0x151, bytes.fromhex("010164ad00000000")), False)]:
            m = self.monitor(); m.expect("can_left", RESET)
            m.observe("can_left", self.frame(frame, is_rx))
            with self.assertRaises(RecoveryError): m.check()

    def test_remote_enable_ack_is_feedback_but_local_or_malformed_476_is_rejected(self):
        ack = (0x476, bytes.fromhex("7100000000000000"))
        m = self.monitor()
        m.observe("can_left", self.frame(ack, is_rx=True))
        m.check()
        for frame, changes in [
                (ack, {"is_rx": False}), (ack, {"dlc": 7}),
                (ack, {"is_remote_frame": True}), (ack, {"is_extended_id": True}),
                (ack, {"is_fd": True}),
                ((0x476, bytes.fromhex("7101000000000000")), {}),
                ((0x476, bytes.fromhex("7500000000000000")), {})]:
            m = self.monitor()
            msg = self.frame(frame, is_rx=True)
            for name, value in changes.items(): setattr(msg, name, value)
            m.observe("can_left", msg)
            with self.assertRaises(RecoveryError): m.check()


class SDKAdapterTests(unittest.TestCase):
    def test_real_sdk_encoding_with_fake_transport_only_reset_enable_and_no_close_command(self):
        """Import actual deployed SDK, while all socket/CAN construction is blocked."""
        try:
            import can
            sdk_module = importlib.import_module("piper_sdk.interface.piper_interface")
        except ImportError:
            self.skipTest("Deployed Piper SDK not installed in this test interpreter")
        frames, opened, expected = [], [], []
        class Status(IntEnum):
            SEND_MESSAGE_SUCCESS = 1
        class FakeBus:
            def send(self, msg, timeout=None):
                frames.append((msg.arbitration_id, bytes(msg.data), timeout))
        class FakeTransport:
            CAN_STATUS = Status
            def __init__(self, *args):
                self.bus = FakeBus(); self.closed = False; opened.append(self)
            def Init(self): return 1
            def Close(self): self.closed = True
            # Deliberately legacy TWO-argument method: adapter must support it.
            def SendCanMessage(self, can_id, data):
                self.bus.send(can.Message(arbitration_id=can_id, data=data, is_extended_id=False))
                return Status.SEND_MESSAGE_SUCCESS
        traffic = SimpleNamespace(expect=lambda port, frame: expected.append(frame))
        with patch.object(sdk_module, "C_STD_CAN", FakeTransport), \
                patch.dict(sdk_module.C_PiperInterface._instances, {}, clear=True), \
                patch("socket.socket", side_effect=AssertionError("physical socket forbidden")), \
                patch.object(can, "Bus", side_effect=AssertionError("CAN bus forbidden")), \
                patch.object(can.interface, "Bus", side_effect=AssertionError("CAN bus forbidden")):
            actuator = SDKActuator("left", "offline_test_left", traffic, lambda *a, **k: None)
            self.assertEqual(frames, [])  # No SDK PiperInit queries or thread sends.
            actuator.reset(); actuator.enable(); actuator.close()
            self.assertEqual([(cid, data) for cid, data, timeout in frames], [RESET, ENABLE])
            self.assertEqual([timeout for cid, data, timeout in frames], [.2, .2])
            self.assertEqual(expected, [RESET, ENABLE])
            self.assertTrue(opened[0].closed)
            with self.assertRaisesRegex(RecoveryError, "unauthorized"):
                opened[0].SendCanMessage(0x151, bytes.fromhex("0101640000000000"))
            self.assertEqual(len(frames), 2)


if __name__ == "__main__":
    unittest.main()
