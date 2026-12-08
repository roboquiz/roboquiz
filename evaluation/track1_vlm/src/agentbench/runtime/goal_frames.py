"""Robot-only goal-frame geometry; no scene objects, depth or task truth."""

from __future__ import annotations

import hashlib
from pathlib import Path
import struct
import xml.etree.ElementTree as ET

import numpy as np


def pose_matrix(position, quaternion_wxyz):
    from scipy.spatial.transform import Rotation

    p, q = np.asarray(position, float), np.asarray(quaternion_wxyz, float)
    if p.shape != (3,) or q.shape != (4,) or not np.isfinite(np.r_[p, q]).all():
        raise ValueError("Expected finite xyz and wxyz")
    norm = float(np.linalg.norm(q))
    if norm == 0 or abs(norm - 1) > 1e-3:
        raise ValueError("Expected near-unit nonzero quaternion (norm error <= 0.001)")
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat((q / norm)[[1, 2, 3, 0]]).as_matrix()
    result[:3, 3] = p
    return result


def matrix_pose(matrix):
    from scipy.spatial.transform import Rotation

    matrix = np.asarray(matrix, float)
    q = Rotation.from_matrix(matrix[:3, :3]).as_quat()[[3, 0, 1, 2]]
    return [*matrix[:3, 3].tolist(), *q.tolist()]


def nominal_tcp_calibration(urdf):
    """Prove X5's opposed-finger distal-bound midpoint from public URDF/STLs.

    This is a *nominal geometry convention*, not an exact physical contact point.
    Its orientation equals link6. Symmetric +/-Y reference finger motion cancels
    at the midpoint. Actual fingers need not remain symmetric: this fixed nominal
    frame does not follow physical contact deflection or change as a grasp closes.
    Unknown or transformed geometry fails closed instead of guessing gripper_bias.
    """
    path = Path(urdf)
    source = path.read_bytes()
    root = ET.fromstring(source)
    tips, evidence = [], []
    for name, sign in (("joint7", 1), ("joint8", -1)):
        joint = root.find(f"joint[@name='{name}']")
        if (
            joint is None
            or joint.get("type") != "prismatic"
            or joint.find("parent").get("link") != "link6"
            or not np.allclose(
                np.fromstring(joint.find("axis").get("xyz"), sep=" "),
                [0, sign, 0],
            )
        ):
            raise ValueError("Unverified opposed X5 finger attachment")
        origin = joint.find("origin")
        offset = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
        if not np.allclose(np.fromstring(origin.get("rpy", "0 0 0"), sep=" "), 0):
            raise ValueError("Rotated finger origin is not supported")
        link = root.find(f"link[@name='{joint.find('child').get('link')}']")
        collisions = link.findall("collision")
        if len(collisions) != 1:
            raise ValueError("Expected one inspectable finger collision mesh")
        collision = collisions[0]
        origin = collision.find("origin")
        if origin is not None and any(
            not np.allclose(np.fromstring(origin.get(key, "0 0 0"), sep=" "), 0)
            for key in ("xyz", "rpy")
        ):
            raise ValueError("Transformed finger collision is not supported")
        mesh = collision.find("geometry/mesh")
        if mesh is None or mesh.get("scale", "1 1 1") != "1 1 1":
            raise ValueError("Expected unscaled finger STL")
        mesh_path = path.parent / mesh.get("filename")
        content = mesh_path.read_bytes()
        if len(content) < 84 or len(content) > 32 * 1024 * 1024:
            raise ValueError("Invalid or excessive finger STL")
        count = struct.unpack_from("<I", content, 80)[0]
        if not count or len(content) != 84 + 50 * count:
            raise ValueError("Expected nonempty binary STL")
        dtype = np.dtype(
            [("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attr", "<u2")]
        )
        vertices = np.frombuffer(content, offset=84, count=count, dtype=dtype)[
            "vertices"
        ].reshape(-1, 3)
        if not np.isfinite(vertices).all():
            raise ValueError("Nonfinite finger mesh")
        low, high = vertices.min(0), vertices.max(0)
        if np.argmax(high - low) != 0 or high[0] <= abs(low[0]):
            raise ValueError("Cannot prove distal +X finger extension")
        tip = (low + high) / 2
        tip[0] = high[0]
        tips.append(offset + tip)
        evidence.append(
            dict(
                joint=name,
                mesh_sha256=hashlib.sha256(content).hexdigest(),
                mesh_bounds_min=low.tolist(),
                mesh_bounds_max=high.tolist(),
                joint_origin=offset.tolist(),
                distal_bound_center=(offset + tip).tolist(),
            )
        )
    return dict(
        definition="urdf_opposed_finger_distal_collision_bounds_midpoint",
        exact_physical_contact_point=False,
        position_in_link6=np.mean(tips, axis=0).tolist(),
        quaternion_wxyz_in_link6=[1.0, 0.0, 0.0, 0.0],
        symmetric_reference_configuration=True,
        actual_finger_symmetry_required=False,
        reference_finger_joint_positions_m=[0.0, 0.0],
        urdf_sha256=hashlib.sha256(source).hexdigest(),
        evidence=evidence,
    )


def static_table_world(base_pose, *, plane_z_m, dimensions_m):
    """Map a declared horizontal environment-frame table into the arm base frame."""
    if plane_z_m is None:
        return None
    dims = np.asarray(dimensions_m, float)
    if (
        dims.shape != (3,)
        or not np.isfinite(dims).all()
        or np.any(dims <= 0)
        or not np.isfinite(plane_z_m)
    ):
        raise ValueError("Invalid declared static table")
    base = pose_matrix(base_pose[:3], base_pose[3:])
    table = np.eye(4)
    table[:3, 3] = [0, 0, float(plane_z_m) - dims[2] / 2]
    return {
        "cuboid": {
            "declared_static_table": {
                "dims": dims.tolist(),
                "pose": matrix_pose(np.linalg.inv(base) @ table),
            }
        }
    }


def prove_finger_collision_independence(urdf, kinematics, finger_joint_names):
    """Prove that all declared collision geometry precedes the finger joints.

    Locking a joint affects descendants only. Unknown/automatic geometry or extra
    links cannot establish independence, so callers must refresh its locked state.
    This is NOT a claim that the fingers themselves have collision coverage.
    """
    spheres = kinematics.get("collision_spheres")
    links = kinematics.get("collision_link_names")
    mesh_links = kinematics.get("mesh_link_names")
    if (
        not isinstance(spheres, dict)
        or not isinstance(links, list)
        or not links
        or not isinstance(mesh_links, list)
        or kinematics.get("extra_links")
    ):
        return dict(proved=False, reason="collision_geometry_not_fully_explicit")
    all_links = sorted(set(links) | set(mesh_links) | set(spheres))
    root = ET.parse(urdf).getroot()
    joint_by_child = {
        joint.find("child").get("link"): joint for joint in root.findall("joint")
    }
    known_links = {link.get("name") for link in root.findall("link")}
    finger_names = set(finger_joint_names)
    for link in all_links:
        if link not in known_links:
            return dict(proved=False, reason="unknown_collision_link", link=link)
        seen = set()
        current = link
        while current in joint_by_child:
            if current in seen:
                return dict(proved=False, reason="cyclic_robot_description")
            seen.add(current)
            joint = joint_by_child[current]
            if joint.get("name") in finger_names:
                return dict(
                    proved=False, reason="finger_dependent_collision_link", link=link
                )
            current = joint.find("parent").get("link")
    return dict(
        proved=True,
        reason="all_declared_collision_links_precede_locked_finger_joints",
        inspected_collision_links=all_links,
        finger_links_covered=False,
    )


def partition_native_joint_locks(urdf, kinematics, requested_locks):
    """Separate in-tree locks from cuRobo2's implicit extra-cspace locks.

    cuRobo2 first builds only chains needed by tool/collision links. Asking its
    explicit lock routine for a joint outside those chains raises KeyError.
    Inactive cspace joints instead become lock_jointstate from their configured
    default position in KinematicsLoader.initialize_tensors. Keep that full
    cspace until the SDK reindexes it to the active kinematic tree itself.
    """
    root = ET.parse(urdf).getroot()
    by_child = {
        joint.find("child").get("link"): joint for joint in root.findall("joint")
    }
    targets = list(kinematics.get("tool_frames") or []) + list(
        kinematics.get("collision_link_names") or []
    )
    if not targets or kinematics.get("extra_links"):
        raise ValueError("Unverified native kinematic-chain selection")
    tree_joints = set()
    for target in targets:
        seen = set()
        while target in by_child:
            if target in seen:
                raise ValueError("Cyclic robot kinematic chain")
            seen.add(target)
            joint = by_child[target]
            tree_joints.add(joint.get("name"))
            target = joint.find("parent").get("link")
    explicit, inactive = {}, {}
    cspace = kinematics["cspace"]
    names = list(cspace["joint_names"])
    defaults = list(cspace["default_joint_position"])
    if len(names) != len(defaults) or len(set(names)) != len(names):
        raise ValueError("Malformed native full-cspace defaults")
    for name, value in requested_locks.items():
        if name not in names or not np.isfinite(value):
            raise ValueError("Locked joint missing from native full cspace")
        if name in tree_joints:
            explicit[name] = float(value)
        else:
            inactive[name] = float(value)
            defaults[names.index(name)] = float(value)
    cspace["default_joint_position"] = defaults
    kinematics["lock_joints"] = explicit or None
    return dict(
        explicit_tree_locks=explicit,
        inactive_cspace_locks=inactive,
        retained_full_cspace_joint_names=names,
    )


def fixed_mount_table_contacts(urdf, kinematics, base_pose, *, plane_z_m, dimensions_m):
    """Identify invariant base-link sphere/table pairs at the fixed installation.

    Only the configured URDF root base link qualifies. No moving arm link is
    exempted. The caller must apply these pair exclusions to *world-table*
    queries only, preserving all original robot self-collision geometry.
    """
    if plane_z_m is None:
        return []
    root = ET.parse(urdf).getroot()
    base = kinematics["base_link"]
    if root.find(f"link[@name='{base}']") is None:
        raise ValueError("Cannot verify the mounted robot base link")
    if any(j.find("child").get("link") == base for j in root.findall("joint")):
        raise ValueError("Configured robot base has an upstream joint")
    transform = pose_matrix(base_pose[:3], base_pose[3:])
    dims = np.asarray(dimensions_m, float)
    contacts = []
    for index, sphere in enumerate(
        kinematics.get("collision_spheres", {}).get(base, [])
    ):
        center = (transform @ np.r_[sphere["center"], 1])[:3]
        radius = float(sphere["radius"])
        overlap_z = (
            center[2] - radius < plane_z_m and center[2] + radius > plane_z_m - dims[2]
        )
        overlap_xy = np.all(np.abs(center[:2]) - radius < dims[:2] / 2)
        if overlap_z and overlap_xy:
            contacts.append(
                dict(
                    link=base,
                    sphere_index=index,
                    center_world=center.tolist(),
                    radius=radius,
                    penetration_m=float(plane_z_m - (center[2] - radius)),
                    proof="URDF_root_link_without_upstream_joint; fixed_base_pose_bound_to_planner_cache",
                    exemption_scope="this_fixed_sphere_to_declared_static_table_only",
                    robot_self_collision_geometry_changed=False,
                )
            )
    return contacts
