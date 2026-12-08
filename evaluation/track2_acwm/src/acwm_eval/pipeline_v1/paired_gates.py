"""Small reference gates; no reader/scorer substitution."""
import math
def b3_gate(*,successes,same_initial,repeat_actions_equal,small,large,noise):
    reasons=[]
    if len(successes)!=3 or any(x is not True for x in successes):reasons.append("REFERENCE_BRANCH_TERMINAL_NOT_SUCCESS")
    if same_initial is not True:reasons.append("INITIAL_STATE_NOT_QUALIFIED")
    if repeat_actions_equal is not True:reasons.append("REPEAT_ACTION_MISMATCH")
    if any(x is None or not math.isfinite(x) for x in [small,large,noise]):reasons.append("REFERENCE_RESPONSE_MISSING")
    elif not (0<small<large and small>noise):reasons.append("GT_ORDER_OR_NOISE_GATE_FAILED")
    return {"status":"PASS" if not reasons else "INELIGIBLE_INPUT","reasons":reasons,"new_prediction_allowed":not reasons}
def c3_physical_gate(*,contacts_enabled,observed_ticks,expected_ticks,positive_contact_control,
                     robot_target_force,robot_other_force,target_translation,target_rotation):
    reasons=[]
    if contacts_enabled is not True or observed_ticks!=expected_ticks:reasons.append("CONTACT_STREAM_MISSING")
    if positive_contact_control is not True:reasons.append("CONTACT_POSITIVE_CONTROL_MISSING")
    values=[robot_target_force,robot_other_force,target_translation,target_rotation]
    if any(x is None or not math.isfinite(x) for x in values):reasons.append("PHYSICAL_MEASUREMENT_MISSING")
    else:
        if robot_target_force>1e-6:reasons.append("ROBOT_TARGET_CONTACT")
        if robot_other_force>1e-3:reasons.append("OTHER_ROBOT_CONTACT")
        if target_translation>.001:reasons.append("TARGET_TRANSLATION")
        if target_rotation>math.pi/180:reasons.append("TARGET_ROTATION")
    return {"status":"PHYSICAL_REFERENCE_READY" if not reasons else "INELIGIBLE_INPUT","reasons":reasons,
            "new_prediction_allowed":False,"remaining":"unchanged official reference reader gate and action/time binding"}
