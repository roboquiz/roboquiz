"""Score a released rigid object at the first measured resting control."""

from functools import lru_cache
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .replay_legacy_lift_v1 import contact_engine
else:
    from replay_legacy_lift_v1 import contact_engine

KIND = "release_into_native_box"
BASKET_KIND = "release_into_classification_basket"
SORTING_BASKET_KIND = "release_into_sorting_basket"
TOOLBOX_KIND = "release_into_toolbox"
MUG_KIND = "release_mug_on_peg"
TOWER_KIND = "release_onto_tower_support"
COVER_KIND = "release_cover_cup"
BOWL_KIND = "release_nested_bowl"
PUSH_T_KIND = "slide_t_block"
DIGIT_PAD_KIND = "release_digit_onto_pad"
BASKET_KINDS = {BASKET_KIND, SORTING_BASKET_KIND}
STATIC_CONTAINER_KINDS = BASKET_KINDS | {TOOLBOX_KIND, MUG_KIND, DIGIT_PAD_KIND}
ARMS = ("left_arm", "right_arm")


def verified_bytes(path, digest):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Frozen placement input changed: {path}")
    return data


@lru_cache(maxsize=32)
def _definition(path, digest):
    return json.loads(verified_bytes(path, digest))


@lru_cache(maxsize=4)
def _cavity(path, digest):
    code = verified_bytes(path, digest)
    spec = importlib.util.spec_from_file_location("frozen_pack_native_cavity", path)
    module = importlib.util.module_from_spec(spec)
    exec(compile(code, path, "exec"), module.__dict__)
    return module


def geometry_binding(spec, target):
    return dict(
        geometry=spec["geometry"],
        hull=spec["roles"][target]["collision_vertices_local_m"],
        cavity=spec["native_box_cavity"],
        native_linear_stability=spec["success"]["linear_stable_m_s"],
        native_angular_stability=spec["success"]["angular_stable_rad_s"],
    )


def definition(goal):
    item = goal["source_bound_definition"]
    return _definition(item["path"], item["sha256"])


def anchor_pose_equivalent(actual, expected):
    """Compare xyz and wxyz while accepting both signs of one rotation."""
    actual, expected = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    if actual.shape != (7,) or expected.shape != (7,) or not (
            np.isfinite(actual).all() and np.isfinite(expected).all()):
        return False, None
    if not np.allclose(actual[:3], expected[:3], rtol=0, atol=1e-6):
        return False, None
    for sign in (1, -1):
        if np.allclose(actual[3:], sign * expected[3:], rtol=0, atol=1e-6):
            return True, sign
    return False, None


def capture(goal, arrays):
    if goal["kind"] in (TOWER_KIND, COVER_KIND, BOWL_KIND, PUSH_T_KIND):
        def rigid(name):
            return {key: np.asarray(arrays[f"object/{name}/{key}"], dtype=float).tolist()
                    for key in ("pose", "linear_velocity", "angular_velocity")}

        return {"target": rigid(goal["sim_name"]),
                **{item["label"]: rigid(item["sim_name"]) for item in goal["supports"]}}
    result = {}
    if goal["kind"] in STATIC_CONTAINER_KINDS:
        name = goal["sim_name"]
        return {"target": {field: np.asarray(arrays[f"object/{name}/{field}"], dtype=float).tolist()
                           for field in ("pose", "linear_velocity", "angular_velocity")},
                "box": {"pose": goal["source_box_anchor_pose"] if goal["kind"] not in BASKET_KINDS
                                    else goal["source_basket_anchor_pose"]}}
    for part, name, fields in (
        ("target", goal["sim_name"], ("pose", "linear_velocity", "angular_velocity")),
        ("box", goal["box_sim_name"], ("pose",)),
    ):
        result[part] = {field: np.asarray(arrays[f"object/{name}/{field}"], dtype=float).tolist() for field in fields}
    return result


def observe_at_control(observer, tick, step):
    """Sample native forces at an executed control boundary without taking an observation."""
    if observer.last_tick.get(0) != tick:
        manager = observer.env.robot_manager
        previous = manager.control_manager.prev_control[0]
        commands = {}
        for robot in observer.robots.values():
            key = manager.process_name(robot.gripper_name)
            if key in previous:
                raw = float(previous[key]["position"][0])
                lo, hi = map(float, robot.gripper_scale)
                amount = (raw - lo) / (hi - lo)
                commands[key] = [amount if robot.gripper_move["sign"] == 1 else 1.0 - amount]
        observer.sample({0: {"action": commands}})
    metric = observer.cached[0]
    if metric["action_step"] != step or observer.last_tick[0] != tick:
        raise ValueError("Native aperture and contact sample was not acquired at the control boundary")
    return metric


def pair_contact(goal, metric, key):
    item = goal["contact_engine"]
    engine = contact_engine(item["path"], item["sha256"])
    result = {}
    for arm in ARMS:
        pair = engine.contact_evidence(metric["contacts"][arm][key], goal["contact_config"])
        if not pair or pair["kind"] != "rigid_contact_force":
            raise ValueError(f"Pair-filtered contact evidence missing for {arm}")
        opening = metric["arms"][arm]["gripper_open_fraction"]
        if opening is None or not math.isfinite(opening):
            raise ValueError(f"Missing measured aperture for {arm}")
        result[arm] = dict(grasp=pair["grasp"], lost=pair["lost"], opening=opening)
    return result


def initial_progress(goal):
    return {"last_handle": goal.get("anchor_handle_xyz"),
            "held_opening": {arm: row["opening"] for arm, row in goal["anchor_contact"].items() if row["grasp"]},
            "attempted": False, "opening_started": False}


def advance(goal, progress, metric, physics, control):
    """Only measured apertures, forces, rigid motion and native cavity enter the score."""
    if goal["kind"] == PUSH_T_KIND:
        return advance_t_slide(goal, progress, metric, physics["target"], control)
    past = progress["held_opening"]
    contact = pair_contact(goal, metric, goal["metric_object_id"])
    delta = goal["contact_config"]["opening_delta"]
    opening = [arm for arm in past if contact[arm]["opening"] >= past[arm] + delta]
    withdrawal = goal.get("withdrawal")
    if withdrawal:
        arm = goal["release_arm"] + "_arm"
        hand = np.asarray(metric["arms"][arm]["ee_pose"][:3], dtype=float)
        if arm in opening and "release_hand_xyz" not in progress:
            progress["release_hand_xyz"] = hand.tolist()
    progress["opening_started"] |= bool(opening)
    progress["attempted"] |= progress["opening_started"]
    target = physics["target"]
    if goal["original_action_calls"][0]["method"] == "move_to" and any(row["grasp"] for row in contact.values()):
        displaced = np.linalg.norm(np.asarray(target["pose"][:3]) - goal["source_anchor_pose"][:3])
        progress["attempted"] |= bool(displaced > 1e-6)
    for arm, row in contact.items():
        if row["grasp"]:
            past[arm] = min(past.get(arm, row["opening"]), row["opening"])
    handle_delta = None
    if goal["kind"] == MUG_KIND:
        handle = mug_frames(target["pose"], goal["handle_frames"])[0][0]
        handle_delta = float(np.linalg.norm(handle - progress["last_handle"]))
        progress["last_handle"] = handle
    if not progress["opening_started"] or not all(row["lost"] for row in contact.values()):
        return None
    linear = float(np.linalg.norm(target["linear_velocity"]))
    angular = float(np.linalg.norm(target["angular_velocity"]))
    if not (math.isfinite(linear) and math.isfinite(angular)):
        raise ValueError("Non-finite measured rigid-body velocity")
    if goal["kind"] == TOWER_KIND:
        if withdrawal:
            origin = progress.get("release_hand_xyz")
            if origin is None:
                return None
            retreat = float(np.linalg.norm(hand - origin))
            if retreat < withdrawal["minimum_m"]:
                return None
            terminal = tower_terminal(goal, physics, linear, angular, control)
            return dict(terminal, withdrawal_m=retreat) if terminal is not None else None
        return tower_terminal(goal, physics, linear, angular, control)
    if goal["kind"] == COVER_KIND:
        return cover_terminal(goal, physics, linear, angular, control)
    if goal["kind"] == BOWL_KIND:
        return bowl_terminal(goal, physics, linear, angular, control)
    box = physics["box"]
    if goal["kind"] in BASKET_KINDS:
        return basket_terminal(goal, target["pose"], linear, angular, control)
    if goal["kind"] == DIGIT_PAD_KIND:
        return digit_pad_terminal(goal, target, linear, angular, control)
    if goal["kind"] == TOOLBOX_KIND:
        return toolbox_terminal(goal, target["pose"], box["pose"], linear, angular, control)
    if goal["kind"] == MUG_KIND:
        return mug_terminal(goal, target["pose"], box["pose"], linear, angular, handle_delta, control)
    spec = definition(goal)
    if linear > spec["success"]["linear_stable_m_s"]:
        return None
    if goal["angular_stability"] == "original_threshold" and angular > spec["success"]["angular_stable_rad_s"]:
        return None
    body, container = [np.asarray(x["pose"], dtype=float) for x in (target, box)]
    if not all(p.shape == (7,) and np.isfinite(p).all() for p in (body, container)):
        raise ValueError("Non-finite measured pose")
    body_r, box_r = [Rotation.from_quat(x[[4, 5, 6, 3]]) for x in (body, container)]
    hull = np.asarray(spec["roles"][goal["target"]]["collision_vertices_local_m"])
    points = box_r.inv().apply(body_r.apply(hull) + body[:3] - container[:3])
    bottom = float(points[:, 2].min())
    geometry = spec["geometry"]
    cavity = spec["native_box_cavity"]
    # Above the rim a released object may still be falling, including at an apex.
    if bottom > geometry["box_rim_z_m"] + cavity["combined_float32_frame_allowance_m"]:
        return None
    source = goal["native_cavity_code"]
    inside = _cavity(source["path"], source["sha256"]).contains(points, cavity, geometry)
    return dict(success=bool(inside), control=control, physics_tick=10 * control,
                time=10 * control * goal["physics_dt_s"], linear_m_s=linear, angular_rad_s=angular,
                bottom_box_local_m=bottom, top_box_local_m=float(points[:, 2].max()),
                both_grippers_detached=True)



def tower_body(pose, vertices):
    from shapely.geometry import MultiPoint

    pose = np.asarray(pose, dtype=float)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError("Non-finite tower body pose")
    rotation = Rotation.from_quat(pose[[4, 5, 6, 3]])
    xyz = rotation.apply(vertices) + pose[:3]
    return MultiPoint(xyz[:, :2]).convex_hull, float(xyz[:, 2].min()), float(xyz[:, 2].max()), rotation


def cover_measurement(goal, physics):
    cup = physics["target"]
    footprint, bottom, top, rotation = tower_body(cup["pose"], goal["bbox_vertices"])
    measurement = dict(cup_bottom_m=bottom, upright=bool(rotation.apply([0, 0, -1])[2]
                       >= math.cos(math.radians(goal["native_upright_deg"]))))
    if goal["supports"]:
        block, = goal["supports"]
        pose = physics[block["label"]]["pose"]
        block_footprint, block_bottom, block_top, _ = tower_body(pose, block["bbox_vertices"])
        measurement.update(covered=bool(footprint.contains(block_footprint) and block_top < top
                                        and block_bottom > bottom - 0.03),
                           block_motion_m=float(np.linalg.norm(np.asarray(pose[:3]) - block["anchor_pose"][:3])))
    return measurement


def cover_terminal(goal, physics, linear, angular, control):
    if linear > goal["linear_stable_m_s"]:
        return None
    physical = cover_measurement(goal, physics)
    gap = physical["cup_bottom_m"] - goal["table_surface_m"]
    if gap > goal["falling_clearance_m"]:
        return None
    table_contact = abs(gap) <= goal["support_gap_m"]
    if goal["destination"] == "cover":
        position_ok = physical["covered"] and physical["block_motion_m"] <= goal["native_block_motion_m"]
    else:
        xy = np.asarray(physics["target"]["pose"][:2])
        distance = float(np.linalg.norm(xy - goal["home_xy"]))
        physical["home_distance_m"] = distance
        position_ok = distance <= goal["home_radius_m"] and not physical.get("covered", False)
    return dict(success=bool(table_contact and position_ok and physical["upright"]), control=control,
                physics_tick=10 * control, time=10 * control * goal["physics_dt_s"], table_gap_m=gap,
                linear_m_s=linear, angular_rad_s=angular, both_grippers_detached=True, **physical)


def t_slide_pose(goal, pose):
    center = np.asarray(pose[:3], dtype=float)
    pad = np.asarray(goal["pad_pose"], dtype=float)
    _, bottom, _, rotation = tower_body(pose, goal["bbox_vertices"])
    orientation = Rotation.from_quat(pad[[4, 5, 6, 3]])
    angle = math.degrees((orientation.inv() * rotation).magnitude())
    return dict(xy_error_m=float(np.linalg.norm(center[:2] - pad[:2])), rotation_error_deg=angle,
                bottom_m=bottom, z_rise_m=float(center[2] - goal["native_initial_z_m"]))


def advance_t_slide(goal, progress, metric, target, control):
    pose = target["pose"]
    value = t_slide_pose(goal, pose)
    force = []
    for arm in ARMS:
        contact = metric["contacts"][arm][goal["metric_object_id"]]
        if contact.get("status") != "available" or contact.get("evidence_type") != "rigid_contact_force":
            raise ValueError("Missing pair-filtered T-block force")
        norms = np.asarray(contact["finger_force_norms_n"], dtype=float)
        if norms.shape != (2,) or not np.isfinite(norms).all():
            raise ValueError("Invalid T-block force")
        force.extend(norms)
    # A closed gripper can push with its palm, which is outside the finger-force filter.
    # Rigid displacement at a native control boundary still records a physical attempt.
    anchor = np.asarray(goal["source_anchor_pose"][:3], dtype=float)
    displacement = float(np.linalg.norm(np.asarray(pose[:3], dtype=float) - anchor))
    progress["attempted"] |= bool(max(force) >= goal["contact_config"]["push_contact_n"]
                                  or displacement >= goal["contact_config"]["push_displacement_m"])
    if not progress["attempted"]:
        return None
    lifted = value["z_rise_m"] > goal["native_max_rise_m"]
    linear = float(np.linalg.norm(target["linear_velocity"]))
    angular = float(np.linalg.norm(target["angular_velocity"]))
    if not (math.isfinite(linear) and math.isfinite(angular)):
        raise ValueError("Non-finite T-block motion")
    aligned = (value["xy_error_m"] < goal["native_xy_m"] and value["rotation_error_deg"] < goal["native_rotation_deg"]
               and abs(value["bottom_m"] - goal["table_surface_m"]) <= goal["support_gap_m"])
    if lifted or (aligned and linear <= goal["linear_stable_m_s"]):
        return dict(success=not lifted, control=control, physics_tick=10 * control,
                    time=10 * control * goal["physics_dt_s"], native_lift=lifted,
                    linear_m_s=linear, angular_rad_s=angular, **value)
    return None


def bowl_alignment(goal, physics):
    support, = goal["supports"]
    upper = np.asarray(physics["target"]["pose"][:3], dtype=float)
    lower = np.asarray(physics[support["label"]]["pose"][:3], dtype=float)
    xy = float(np.linalg.norm(upper[:2] - lower[:2]))
    z = float(upper[2] - lower[2])
    return xy, z, xy <= goal["native_xy_m"] and z >= goal["native_min_z_m"]


def bowl_terminal(goal, physics, linear, angular, control):
    target = physics["target"]
    support, = goal["supports"]
    lower = physics[support["label"]]
    if max(linear, np.linalg.norm(lower["linear_velocity"])) > goal["linear_stable_m_s"]:
        return None
    footprint, bottom, _, rotation = tower_body(target["pose"], goal["bbox_vertices"])
    support_footprint, _, rim, support_rotation = tower_body(lower["pose"], support["bbox_vertices"])
    overlap = footprint.intersects(support_footprint)
    ceiling = rim if overlap else goal["table_surface_m"]
    if bottom > ceiling + goal["falling_clearance_m"]:
        return None
    xy, z, aligned = bowl_alignment(goal, physics)
    immersed = bottom < rim
    upright = all(rot.apply([0, 0, 1])[2] >= math.cos(math.radians(goal["native_upright_deg"]))
                  for rot in (rotation, support_rotation))
    return dict(success=bool(aligned and immersed and upright), control=control,
                physics_tick=10 * control, time=10 * control * goal["physics_dt_s"],
                native_aligned=aligned, target_bottom_m=bottom, support_rim_m=rim,
                xy_m=xy, z_m=z, upright=bool(upright), linear_m_s=linear, angular_rad_s=angular,
                both_grippers_detached=True)


def digit_pad_alignment(goal, pose):
    """Read the native per-digit position and axis checks for the intended pad."""
    rotation = Rotation.from_quat(np.asarray(pose, dtype=float)[[4, 5, 6, 3]])
    xy = float(np.linalg.norm(np.subtract(pose[:2], goal["source_box_anchor_pose"][:2])))
    cosine = math.cos(math.radians(goal["native_axis_deg"]))
    axes = [bool(rotation.apply(axis)[index] > cosine)
            for index, axis in enumerate(((1, 0, 0), (0, 1, 0)))]
    return xy, bool(xy < goal["native_xy_m"]), axes


def digit_pad_terminal(goal, target, linear, angular, control):
    if linear > goal["linear_stable_m_s"]:
        return None
    pose = target["pose"]
    shape, bottom, _, _ = tower_body(pose, goal["bbox_vertices"])
    pad, _, pad_top, _ = tower_body(goal["source_box_anchor_pose"], goal["pad_vertices"])
    gap = bottom - pad_top
    if gap > goal["falling_clearance_m"]:
        return None
    xy, centered, axes = digit_pad_alignment(goal, pose)
    supported = abs(gap) <= goal["support_gap_m"] and shape.intersection(pad).area > 1e-6
    return dict(success=bool(centered and all(axes) and supported), control=control,
                physics_tick=10 * control, time=10 * control * goal["physics_dt_s"],
                both_grippers_detached=True, linear_m_s=linear, angular_rad_s=angular,
                pad_xy_error_m=xy, pad_height_gap_m=gap, native_axis_alignment=axes,
                overlaps_pad=bool(shape.intersects(pad)), supported_at_pad_height=bool(supported))


def tower_terminal(goal, physics, linear, angular, control):
    from shapely.geometry import Point

    if linear > goal["linear_stable_m_s"]:
        return None
    target = physics["target"]
    shape, bottom, _, rotation = tower_body(target["pose"], goal["bbox_vertices"])
    up = rotation.apply(goal["native_up_axis"])[2]
    center = Point(*target["pose"][:2])
    support_rows = []
    contact_patches = []
    neighbor = next((item for item in goal["supports"] if item.get("role") == "neighbor"), None)
    for item in goal["supports"]:
        if item is neighbor:
            continue
        body = physics[item["label"]]
        footprint, _, top, _ = tower_body(body["pose"], item["bbox_vertices"])
        if float(np.linalg.norm(body["linear_velocity"])) > goal["linear_stable_m_s"]:
            return None
        gap = bottom - top
        if gap > goal["falling_clearance_m"]:
            return None
        patch = footprint.intersection(shape)
        contact_patches.append(patch)
        support_rows.append(dict(label=item["label"], height_gap_m=gap, overlap_area_m2=float(patch.area),
                                 native_root_rise_m=target["pose"][2] - body["pose"][2]))
    from shapely.ops import unary_union

    load = unary_union(contact_patches).convex_hull
    stable_center = bool(load.covers(center))
    on_supports = all(abs(x["height_gap_m"]) <= goal["support_gap_m"]
                      and x["overlap_area_m2"] > 1e-6 for x in support_rows)
    destination = {}
    if "table_site" in goal:
        from shapely.geometry import box

        site = goal["table_site"]
        gap = bottom - site["surface_m"]
        if gap > goal["falling_clearance_m"]:
            return None
        distance = center.distance(Point(*site["xy"]))
        stable_center = bool(box(*site["table_bounds_xy"]).covers(shape))
        on_supports = abs(gap) <= goal["support_gap_m"] and distance <= site["radius_m"]
        destination = dict(table_gap_m=gap, distance_from_site_m=float(distance))
        if "axis_yaw_deg" in site:
            direction = rotation.apply([1., 0., 0.])
            yaw = math.degrees(math.atan2(direction[1], direction[0]))
            error = abs((yaw - site["axis_yaw_deg"] + 90.) % 180. - 90.)
            on_supports = on_supports and error <= site["axis_tolerance_deg"] + 1e-9
            destination["target_axis_yaw_error_deg"] = error
    if neighbor is not None:
        body = physics[neighbor["label"]]
        adjacent, adjacent_bottom, _, _ = tower_body(body["pose"], neighbor["bbox_vertices"])
        board, = (item for item in goal["supports"] if item is not neighbor)
        board_body = physics[board["label"]]
        board_shape, _, board_top, _ = tower_body(board_body["pose"], board["bbox_vertices"])
        if float(np.linalg.norm(body["linear_velocity"])) > goal["linear_stable_m_s"]:
            return None
        shares_board = (abs(adjacent_bottom - board_top) <= goal["support_gap_m"]
                        and board_shape.covers(Point(*body["pose"][:2])))
        transverse_overlap = min(shape.bounds[3], adjacent.bounds[3]) - max(shape.bounds[1], adjacent.bounds[1])
        overlap = float(adjacent.intersection(shape).area)
        signed_separation = float(target["pose"][0] - body["pose"][0]) * neighbor["side_x"]
        beside = bool(shares_board and signed_separation > 0 and transverse_overlap > 0 and overlap <= 1e-6)
        on_supports = on_supports and beside
        destination = dict(neighbor=neighbor["label"], neighbor_on_board=shares_board, beside=beside,
                           neighbor_separation_m=signed_separation, neighbor_overlap_m2=overlap)
    upright = up >= math.cos(math.radians(goal["native_upright_deg"]))
    success = bool(on_supports and stable_center and (upright or not goal.get("requires_upright", True)))
    return dict(success=success, control=control, physics_tick=10*control,
                time=10*control*goal["physics_dt_s"], both_grippers_detached=True,
                linear_m_s=linear, angular_rad_s=angular, support_rows=support_rows,
                center_over_support=stable_center, upright_cosine=float(up), **destination)


def mug_frames(pose, frames):
    pose = np.asarray(pose, dtype=float)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError("Non-finite mug or rack pose")
    body = Rotation.from_quat(pose[[4, 5, 6, 3]])
    frames = np.asarray(frames, dtype=float)
    return body.apply(frames[:, :3]) + pose[:3], body * Rotation.from_quat(frames[:, [4, 5, 6, 3]])


def mug_terminal(goal, target_pose, rack_pose, linear, angular, handle_delta, control):
    if linear > goal["linear_stable_m_s"] or handle_delta >= goal["native_handle_motion_m"]:
        return None
    handles, rotations = mug_frames(target_pose, goal["handle_frames"])
    points, orientations = mug_frames(rack_pose, [goal["peg_frame"]])
    peg, orientation = points[0], orientations[0]
    if np.min(handles[:, 2]) > peg[2] + goal["native_peg_distance_m"]:
        return None
    dis = np.linalg.norm(handles - peg, axis=1)
    z_align = rotations.apply([0, 0, 1]) @ orientation.apply([0, 0, 1])
    x_align = np.abs(rotations.apply([1, 0, 0]) @ orientation.apply([1, 0, 0]))
    min_align = math.cos(math.radians(goal["native_alignment_deg"]))
    rise = target_pose[2] - goal["native_initial_mug_z"]
    reached = bool(np.any((dis < goal["native_peg_distance_m"]) & (z_align >= min_align)
                         & (x_align >= min_align) & (handles[:, 2] > goal["native_handle_height_m"])))
    return dict(success=reached and rise > goal["native_mug_rise_m"], control=control, physics_tick=10 * control,
                time=10 * control * goal["physics_dt_s"], both_grippers_detached=True, peg=goal["peg_name"],
                linear_m_s=linear, angular_rad_s=angular, handle_displacement_m=handle_delta,
                peg_distance_m=float(dis.min()), handle_z_m=float(handles[0, 2]), rise_m=rise,
                best_handle_z_alignment=float(z_align.max()), best_handle_x_alignment=float(x_align.max()))


def toolbox_measurement(goal, target_pose, box_pose):
    from shapely.geometry import MultiPoint

    def geometry(pose, body):
        pose = np.asarray(pose, dtype=float)
        if pose.shape != (7,) or not np.isfinite(pose).all():
            raise ValueError("Non-finite toolbox or target pose")
        rotation = Rotation.from_quat(pose[[4, 5, 6, 3]])
        xyz = rotation.apply(body["vertices"]) + pose[:3]
        point = np.asarray(body["point"], dtype=float)
        orientation = rotation * Rotation.from_quat(point[[4, 5, 6, 3]])
        return (MultiPoint(xyz[:, :2]).convex_hull.buffer(0), float(xyz[:, 2].min()),
                float(xyz[:, 2].max()), rotation.apply(point[:3]) + pose[:3], orientation)

    tool, bottom, top, center, tool_orientation = geometry(target_pose, goal["tool_geometry"])
    tray, floor, rim, slot, slot_orientation = geometry(box_pose, goal["slot_geometry"])
    contains = tray.contains(tool) and top < rim and bottom > floor - goal["native_bottom_slack_m"]
    tray_up = Rotation.from_quat(np.asarray(box_pose)[[4, 5, 6, 3]]).apply([0, 0, 1])
    tool_up = tool_orientation.apply(slot_orientation.inv().apply(tray_up))
    tilt = float(np.degrees(np.arccos(np.clip(abs(np.dot(tool_up, tray_up)), 0, 1))))
    return dict(covered=bool(contains), tool_bottom_m=bottom, tool_top_m=top, tray_floor_m=floor,
                tray_rim_m=rim, slot_distance_m=float(np.linalg.norm(center - slot)), tray_plane_tilt_deg=tilt,
                slot_alignment_deg=float(np.degrees((slot_orientation.inv() * tool_orientation).magnitude())))


def toolbox_terminal(goal, target_pose, box_pose, linear, angular, control):
    if linear > goal["linear_stable_m_s"]:
        return None
    measurement = toolbox_measurement(goal, target_pose, box_pose)
    if measurement["tool_bottom_m"] > measurement["tray_rim_m"]:
        return None
    success = measurement["covered"] and (
        not goal["requires_flat"] or measurement["tray_plane_tilt_deg"] < goal["native_slot_alignment_deg"]
    )
    return dict(success=success, control=control, physics_tick=10 * control,
                time=10 * control * goal["physics_dt_s"], linear_m_s=linear, angular_rad_s=angular,
                both_grippers_detached=True, **measurement)


def basket_terminal(goal, pose, linear, angular, control):
    # Use the same already-qualified 0.01 m/s resting-control boundary as
    # rigid pack release. Sorting membership uses the original is_A_in_B;
    # an additional below-rim check establishes that the released body landed.
    if linear > goal["linear_stable_m_s"]:
        return None
    from scipy.spatial import ConvexHull

    target = np.asarray(pose, dtype=float)
    basket = np.asarray(goal["source_basket_anchor_pose"], dtype=float)
    if target.shape != (7,) or not np.isfinite(target).all():
        raise ValueError("Non-finite released object pose")
    rotation = Rotation.from_quat(basket[[4, 5, 6, 3]])
    corners = rotation.apply(goal["basket_vertices"]) + basket[:3]
    z_min, z_max = corners[:, 2].min(), corners[:, 2].max()
    if goal["kind"] == SORTING_BASKET_KIND:
        if target[2] > z_max:
            return None
    elif target[2] - z_max >= goal["native_rim_threshold_m"]:
        return None
    equations = ConvexHull(corners[:, :2]).equations
    inside = bool(np.all(equations[:, :2] @ target[:2] + equations[:, 2] < 0) and z_min < target[2])
    return dict(success=inside, control=control, physics_tick=10 * control,
                time=10 * control * goal["physics_dt_s"], linear_m_s=linear, angular_rad_s=angular,
                basket=goal["basket"], target_origin=target[:3].tolist(),
                native_bbox_z_min_m=float(z_min), native_bbox_z_max_m=float(z_max), both_grippers_detached=True)


def readback(goal, metrics, physics_rows, controls):
    with Path(metrics).open() as stream:
        header = json.loads(next(stream))
        records = [json.loads(line) for line in stream]
    target = goal["metric_object_id"]
    assert header["kind"] == "metadata" and header["config"] == goal["contact_config"]
    assert header["physics_dt_s"] == goal["physics_dt_s"]
    info = header["candidates"][target]
    assert (info["layout_label"], info["sim_name"], info["record_type"]) == (
        goal["target"], goal["sim_name"], "Rigid",
    )
    assert target not in header["contact_errors"], "Unresolved rigid force filter"
    anchor = goal["anchor_client_step"]
    steps = [r for r in records if anchor < r.get("action_step", -1) <= anchor + controls]
    assert [r["action_step"] for r in steps] == list(range(anchor + 1, anchor + controls + 1))
    assert len(physics_rows) == controls
    if steps:
        assert [r["physics_step"] - steps[0]["physics_step"] for r in steps] == list(range(0, controls * 10, 10))
    progress = initial_progress(goal)
    for i, (metric, physics) in enumerate(zip(steps, physics_rows, strict=True), 1):
        terminal = advance(goal, progress, metric, physics, i)
        if terminal is not None:
            return terminal, progress["attempted"]
    return None, progress["attempted"]


def cold_readback(goal, metrics, array_path, controls):
    with np.load(array_path, allow_pickle=False) as arrays:
        fields = capture(goal, arrays)
    states = [
        {role: {key: values if goal["kind"] in STATIC_CONTAINER_KINDS and role == "box" else values[i]
                for key, values in state.items()} for role, state in fields.items()}
        for i in range(1, controls + 1)
    ]
    return readback(goal, metrics, states, controls)

