"""Offline numerical evidence fixtures; no simulation or model result is claimed."""
import pytest

from pyrualean_forecast.compiler import compile_prefix
from pyrualean_forecast.contracts import Snapshot
from .test_native_optional import make


def evidence(tmp_path, *, advance=True, measured_dx=0.):
    env,tool=make(tmp_path,extended=True,enabled=True)
    plan=compile_prefix(Snapshot.capture(env,{}),[
        dict(method='set_gripper',kwargs=dict(arm='right',gripper=1)),
        dict(method='hold_last_target',kwargs=dict(until_s=5.12))],5.12,
        {a:[0.]*6 for a in ('left','right')})
    tool._active_plan=plan;tool.active_prediction=dict(anchor_step=0)
    for i,row in enumerate(plan.joint_targets[:plan.covered_controls]):
        tool._tool_controls.append(dict(left_arm_joint_state=row[:6].tolist(),left_ee_joint_state=[float(row[6])],
            right_arm_joint_state=row[7:13].tolist(),right_ee_joint_state=[float(row[13])]))
        observed=plan.ee20[i].copy();observed[0]+=measured_dx
        tool._tool_control_outcomes.append(dict(client_before=i if advance else 0,
            client_after=i+1 if advance else 0,advanced_once=advance,
            observed_ee20=observed.tolist() if advance else None))
    calls=[dict(stateful=True,tool='grip',kwargs=dict(arm='right',gripper=1))]
    return tool,calls


def test_cached_nonadvancing_attempts_are_not_executed_conditions(tmp_path):
    tool,calls=evidence(tmp_path,advance=False);row=tool._execution_binding(calls,0)
    assert row['legacy_v1']['full_requested_condition_executed']
    assert row['attempted_length_sufficient'] and not row['advanced_length_sufficient']
    assert row['actual_advanced_controls']==0 and row['nonadvanced_or_cached_attempts']==128
    assert not row['full_requested_command_condition_matched']


def test_enough_controls_with_wrong_anchor_or_targets_never_qualify(tmp_path):
    tool,calls=evidence(tmp_path)
    assert not tool._execution_binding(calls,1)['full_requested_command_condition_matched']
    tool._tool_controls[10]['right_arm_joint_state'][0]+=.01
    row=tool._execution_binding(calls,0)
    assert row['advanced_length_sufficient'] and row['plan_call_matches']
    assert row['first_target_difference_control']==11
    assert row['matching_command_prefix_controls']==10 and row['issued_condition_diverged']
    assert not row['full_requested_command_condition_matched']
    assert row['feedback_boundary'] is not None


def test_matching_commands_report_measured_tracking_separately(tmp_path):
    tool,calls=evidence(tmp_path,measured_dx=.03);row=tool._execution_binding(calls,0)
    assert row['full_requested_command_condition_matched']
    assert row['measured_EE_tracking']['left']['maximum_position_l2_m']==pytest.approx(.03)
    assert row['measured_EE_tracking']['left']['RMS_position_l2_m']==pytest.approx(.03)
    assert row['object_outcome_match'] is None
