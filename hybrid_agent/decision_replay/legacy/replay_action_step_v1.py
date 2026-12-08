"""Shared action success and conditional reply rules for decision replay."""

import hashlib
import json
import math
from pathlib import Path

PROTOCOL = "action_step_v1_two_plus_one"
FRAMES_PER_CONTROL = 10


def third_reply_allowed(round_index, *, valid_new_prediction, attempted, terminal):
    return round_index == 2 and valid_new_prediction is True and attempted is False and not terminal


def rotated_z(vector, pose):
    x, y, z = vector
    w, a, b, c = pose[3:7]
    norm = math.sqrt(w * w + a * a + b * b + c * c)
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError("Invalid measured orientation")
    w, a, b, c = (q / norm for q in (w, a, b, c))
    return pose[2] + 2 * (a * c - b * w) * x + 2 * (b * c + a * w) * y + (1 - 2 * (a * a + b * b)) * z


def lift_readback(goal, frame):
    """Check the correct object at one measured physics tick."""
    if goal["kind"] != "grasp_and_lift":
        raise ValueError("No scorer for this frozen action")
    target = goal["target"]
    pose = frame["poses"][target]
    if len(pose) != 7 or not all(math.isfinite(x) for x in pose):
        raise ValueError("Invalid measured object pose")
    derived = frame["derived"]
    hand = derived["held_by"][target]
    support = derived["supported"][target]
    rise = rotated_z(goal["center_local"], pose) - goal["initial_center_z_m"]
    clearance = min(rotated_z(vertex, pose) for vertex in goal["bbox_vertices"]) - goal["table_z_m"]
    result = {
        "success": hand in ("left", "right")
        and support is None
        and rise >= goal["minimum_rise_m"] - 1e-9
        and clearance > 0,
        "held_by": hand,
        "supported": support,
        "rise_m": rise,
        "table_clearance_m": clearance,
    }
    water = goal.get("water_cup")
    if water:
        # The native water-mug target measures the body's vertical translation.
        height = pose[2] - water["initial_body_z_m"]
        tilt = float(derived["cup_tilt_deg"])
        liquid = derived["liquid"]
        if liquid.get("total_count") != water["expected_particle_count"] or not math.isfinite(tilt):
            raise ValueError("Incomplete native water-cup evidence")
        liquid_passed = liquid.get("passed") is True
        legal = tilt <= water["maximum_tilt_deg"] + 1e-9 and liquid_passed
        result.update(
            success=hand in ("left", "right")
            and support is None
            and clearance > 0
            and legal
            and goal["minimum_rise_m"] - 1e-9 <= height <= water["maximum_rise_m"] + 1e-9,
            rise_m=height,
            cup_tilt_deg=tilt,
            liquid_passed=liquid_passed,
            violates_carry_constraints=not legal,
        )
    return result


def first_lift(goal, frames):
    """Return the first completed control containing a successful physics tick."""
    lift_started = False
    water = goal.get("water_cup")
    for index, frame in enumerate(frames):
        result = lift_readback(goal, frame)
        if water:
            lift_started |= result["rise_m"] >= water["carry_constraints_start_m"] - 1e-9
            if lift_started and result["violates_carry_constraints"]:
                return None
        if result["success"]:
            return dict(result, physics_row=index + 1, control=index // FRAMES_PER_CONTROL + 1, time=frame["time"])
    return None


def advance_button_cycle(goal, progress, frame, index):
    """Score the first physically completed press and release after the anchor."""
    derived = frame["derived"]
    poses = frame["poses"]
    buttons = goal["anchor_poses"]
    ratios = derived["button_ratios"]
    released = derived["released"]
    if set(ratios) != set(buttons) or not all(math.isfinite(ratios[k]) for k in buttons):
        raise ValueError("Incomplete measured button evidence")
    pressed = progress.setdefault("pressed", [])
    for key in buttons:
        if ratios[key] <= goal["press_ratio"] and key not in pressed:
            pressed.append(key)
    progress["contact"] = progress.get("contact", False) or any(released[k] is False for k in buttons)
    if not pressed:
        return None
    target = goal["target"]
    displacement = math.dist(poses[target][:3], buttons[target][:3])
    left, right = poses[target][3:], buttons[target][3:]
    norm = math.sqrt(sum(x * x for x in left) * sum(x * x for x in right))
    if norm <= 0 or not math.isfinite(norm):
        raise ValueError("Invalid measured button orientation")
    angle = math.degrees(2 * math.acos(min(1.0, abs(sum(a * b for a, b in zip(left, right))) / norm)))
    progress["max_displacement_m"] = max(progress.get("max_displacement_m", 0.0), displacement)
    progress["max_tilt_deg"] = max(progress.get("max_tilt_deg", 0.0), angle)
    if not all(ratios[k] >= goal["release_ratio"] and released[k] is True for k in pressed):
        return None
    success = (
        pressed == [target]
        and progress["max_displacement_m"] <= goal["base_motion_limit_m"] + 1e-9
        and progress["max_tilt_deg"] <= goal["base_tilt_limit_deg"] + 1e-9
    )
    return dict(
        success=success,
        pressed_buttons=list(pressed),
        release_ratio=ratios[target],
        max_base_displacement_m=progress["max_displacement_m"],
        max_base_tilt_deg=progress["max_tilt_deg"],
        physics_row=index + 1,
        control=index // FRAMES_PER_CONTROL + 1,
        time=frame["time"],
    )


def first_button_cycle(goal, frames):
    progress = {}
    for i, frame in enumerate(frames):
        terminal = advance_button_cycle(goal, progress, frame, i)
        if terminal:
            return terminal
    return None


def advance_lid_close(goal, progress, frame, index):
    derived = frame["derived"]
    angle = float(derived["laptop_angle_deg"])
    if not math.isfinite(angle):
        raise ValueError("Missing measured hinge angle")
    progress["attempted"] = (
        progress.get("attempted", False)
        or derived["lid_released"] is False
        or abs(angle - goal["anchor_lid_angle_deg"]) > 1e-6
    )
    displacement = math.dist(frame["poses"][goal["target"]][:3], goal["base_reference_pose"][:3])
    allowed = displacement <= goal["base_motion_limit_m"] + 1e-9 and (
        goal["anchor_clearance_qualified"] or goal["source_open_angle_deg"] - angle <= 10 + 1e-9
    )
    if allowed and angle > goal["closed_angle_deg"] + 1e-9:
        return None
    return dict(
        success=allowed,
        hinge_angle_deg=angle,
        base_displacement_m=displacement,
        physics_row=index + 1,
        control=index // FRAMES_PER_CONTROL + 1,
        time=frame["time"],
    )


def first_lid_close(goal, frames):
    progress = {}
    for i, frame in enumerate(frames):
        terminal = advance_lid_close(goal, progress, frame, i)
        if terminal:
            return terminal
    return None


def first_action_success(goal, frames):
    if goal["kind"] == "grasp_and_lift":
        return first_lift(goal, frames)
    scorer = {"button_press_release": first_button_cycle, "close_laptop_lid": first_lid_close}[goal["kind"]]
    terminal = scorer(goal, frames)
    return terminal if terminal and terminal["success"] else None


def real_call_prefix(ledger, controls):
    """Select native calls with controls inside this executed prefix."""
    if controls < 0:
        raise ValueError("Negative measured control count")
    calls = []
    cursor = 0
    for call in ledger:
        steps = call.get("env_steps") or 0
        if not isinstance(steps, int) or steps < 0:
            raise ValueError("Invalid native call control count")
        if steps and cursor < controls:
            calls.append(
                dict(
                    call,
                    control_before=cursor,
                    control_after=min(cursor + steps, controls),
                    completed_within_prefix=cursor + steps <= controls,
                )
            )
        cursor += steps
    if cursor < controls:
        raise ValueError("Native ledger does not cover measured controls")
    return calls


def target_pose(goal, frames, control):
    if goal is None or control <= 0:
        return None
    row = frames[control * FRAMES_PER_CONTROL - 1]
    return row.get("poses", {}).get(goal["target"])


def cup_contains_point(goal, pose, point):
    """Test the native fingertip position against the oriented mug envelope."""
    if goal.get("target_asset", "").split("/")[1:2] not in (["mug"], ["cup"], ["bowl"]):
        return False
    w, a, b, c = pose[3:]
    n = math.sqrt(w * w + a * a + b * b + c * c)
    if n <= 0 or not math.isfinite(n):
        raise ValueError("Invalid mug orientation")
    w, a, b, c = (x / n for x in (w, a, b, c))
    x, y, z = (point[i] - pose[i] for i in range(3))
    coordinates = (
        (1 - 2 * (b * b + c * c)) * x + 2 * (a * b + w * c) * y + 2 * (a * c - w * b) * z,
        2 * (a * b - w * c) * x + (1 - 2 * (a * a + c * c)) * y + 2 * (b * c + w * a) * z,
        2 * (a * c + w * b) * x + 2 * (b * c - w * a) * y + (1 - 2 * (a * a + b * b)) * z,
    )
    return all(min(values) <= value <= max(values) for value, values in zip(coordinates, zip(*goal["bbox_vertices"])))


def expanded_grasp(goal, frames, previous, call):
    if (
        goal is None
        or previous is None
        or previous["tool"] != "move_pose"
        or previous["kwargs"].get("gripper") != 1
        or call["tool"] != "grip"
        or call["kwargs"].get("gripper") != -1
        or not previous["ok"]
        or not call["completed_within_prefix"]
    ):
        return False
    point = previous.get("summary", {}).get("final_xyz")
    pose = target_pose(goal, frames, previous["control_after"])
    return point is not None and pose is not None and cup_contains_point(goal, pose, point)


def clearly_above_target(goal, frames, call):
    point = call.get("summary", {}).get("final_xyz")
    pose = target_pose(goal, frames, call["control_after"])
    return (
        call["kwargs"].get("path") == "line"
        and call["ok"]
        and call["completed_within_prefix"]
        and point is not None
        and pose is not None
        and point[2] > max(rotated_z(vertex, pose) for vertex in goal["bbox_vertices"])
    )


def lift_attempted(frames, calls, goal=None):
    """Recognize a clamp or an expansion after inserting closed fingers."""
    if any(hand in ("left", "right") for frame in frames for hand in frame["derived"]["held_by"].values()):
        return True
    previous = {}
    ambiguous = False
    for call in calls:
        tool, args = call["tool"], call["kwargs"]
        arm = args.get("arm", "right")
        gripper = args.get("gripper", 0)
        if tool == "grip":
            if gripper == 1 or expanded_grasp(goal, frames, previous.get(arm), call):
                return True
            ambiguous |= gripper != -1
        elif tool == "move_pose":
            ambiguous |= gripper > 0 and not clearly_above_target(goal, frames, call)
            previous[arm] = call
        else:
            ambiguous = True
    return None if ambiguous else False


def failed_lift_completion(goal, frames, calls):
    """Identify a finished grasp-and-rise attempt even when the object did not rise."""
    last_move = {}
    engaged = set()
    for call in calls:
        args = call["kwargs"]
        arm = args.get("arm", "right")
        begin, end = call["control_before"], call["control_after"]
        held = {
            hand
            for frame in frames[begin * FRAMES_PER_CONTROL : end * FRAMES_PER_CONTROL]
            for hand in frame["derived"]["held_by"].values()
            if hand in ("left", "right")
        }
        previous = last_move.get(arm)
        if (call["tool"] == "grip" and args.get("gripper") == 1) or expanded_grasp(goal, frames, previous, call):
            engaged.add(arm)
        if call["tool"] == "move_pose":
            destination = args.get("xyz")
            if destination is not None:
                z = float(destination[2])
                prior_xyz = (
                    previous.get("summary", {}).get("final_xyz", previous["kwargs"].get("xyz")) if previous else None
                )
                prior = prior_xyz[2] if prior_xyz else None
                if (
                    call["completed_within_prefix"]
                    and call["ok"]
                    and prior is not None
                    and (arm in engaged or arm in held)
                    and z - prior >= goal.get("failed_attempt_tool_rise_m", goal["minimum_rise_m"]) - 1e-9
                ):
                    return end
                last_move[arm] = call
        engaged.update(held)
    return None


def valid_prediction_in_reply(out, before, after, anchor_step, images):
    """Bind a newly generated forecast to its actually serialized reply images."""
    delivered = {name: hashlib.sha256(data).hexdigest() for name, data in images}
    for index in range(before + 1, after + 1):
        path = Path(out) / "new_forecasts" / f"forecast_{index:03d}" / "result.json"
        if not path.exists():
            continue
        data = path.read_bytes()
        forecast = json.loads(data)
        if not (
            forecast["available"]
            and forecast["error"] is None
            and forecast["no_actions_issued"]
            and forecast["anchor_step"] == anchor_step
            and forecast["covered_s"] > 0
        ):
            continue
        names = forecast["images"]
        hashes = forecast["panel_sha256"]
        if not names or len(names) != len(hashes):
            raise ValueError("Missing forecast image identities")
        if all(delivered.get(name + ".png") == sha for name, sha in zip(names, hashes)):
            plan = json.loads((path.parent / "plan.json").read_text())
            if any(plan[key] != forecast[key] for key in ("plan_id", "snapshot_hash")):
                raise ValueError("New forecast plan/anchor differs")
            return dict(
                path=str(path),
                sha256=hashlib.sha256(data).hexdigest(),
                anchor_step=anchor_step,
                images=dict(zip(names, hashes)),
            )
        if any(name + ".png" in delivered for name in names):
            raise ValueError("Forecast delivery pixels could not be bound")
    return None
