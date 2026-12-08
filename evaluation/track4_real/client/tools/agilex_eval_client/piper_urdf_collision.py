"""Lightweight Piper URDF collision envelopes.

This intentionally uses conservative bounding spheres around URDF collision meshes.
It provides a dependency-free pre-execution guard when full MoveIt/FCL is not
available. A sphere hit is a rejection, never a proof that a path is safe.
"""
from __future__ import annotations

import math
import re
import struct
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.spatial.transform import Rotation


def _origin(element):
    if element is None:
        return np.eye(4)
    xyz = [float(v) for v in element.get("xyz", "0 0 0").split()]
    rpy = [float(v) for v in element.get("rpy", "0 0 0").split()]
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    transform[:3, 3] = xyz
    return transform


def _axis_rotation(axis, angle):
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_rotvec(np.asarray(axis, dtype=float) * angle).as_matrix()
    return transform


def _mesh_radius(path: Path) -> float:
    data = path.read_bytes()
    vertices = []
    if len(data) >= 84:
        count = struct.unpack_from("<I", data, 80)[0]
        if 84 + 50 * count == len(data):
            for offset in range(84, len(data), 50):
                for base in (offset + 12, offset + 24, offset + 36):
                    vertices.append(struct.unpack_from("<3f", data, base))
    if not vertices:
        values = re.findall(rb"[-+0-9.eE]+", data)
        try:
            numbers = [float(v) for v in values]
            vertices = list(zip(numbers[0::3], numbers[1::3], numbers[2::3]))
        except (TypeError, ValueError):
            vertices = []
    if not vertices:
        raise ValueError("collision mesh has no readable vertices: " + str(path))
    return float(max(np.linalg.norm(np.asarray(vertex, dtype=float)) for vertex in vertices))


class PiperUrdfCollisionModel:
    def __init__(self, urdf_path):
        self.urdf_path = Path(urdf_path).resolve()
        root = ET.parse(str(self.urdf_path)).getroot()
        self._joints = {}
        self._children = {}
        self._spheres = {}
        package_root = self.urdf_path.parents[2]
        for link in root.findall("link"):
            name = link.get("name")
            collision = link.find("collision")
            if not name or collision is None:
                continue
            mesh = collision.find("geometry/mesh")
            if mesh is None or not mesh.get("filename"):
                continue
            filename = mesh.get("filename")
            marker = "agx_arm_urdf/"
            path = package_root / filename.split(marker, 1)[1] if marker in filename else self.urdf_path.parent / filename
            if path.exists():
                self._spheres[name] = (_origin(collision.find("origin")), _mesh_radius(path))
        for joint in root.findall("joint"):
            parent = joint.find("parent")
            child = joint.find("child")
            if parent is None or child is None:
                continue
            axis = joint.find("axis")
            self._joints[child.get("link")] = (
                parent.get("link"), _origin(joint.find("origin")),
                [float(v) for v in (axis.get("xyz", "0 0 1") if axis is not None else "0 0 1").split()],
            )
            self._children.setdefault(parent.get("link"), []).append(child.get("link"))
        self._root = "base_link"

    def link_spheres(self, joints) -> List[Tuple[np.ndarray, float]]:
        values = list(map(float, joints))
        transforms = {self._root: np.eye(4)}
        queue = [self._root]
        while queue:
            parent = queue.pop(0)
            for child in self._children.get(parent, []):
                parent_name, origin, axis = self._joints[child]
                index = int(child.replace("link", "")) - 1 if child.startswith("link") else 0
                transforms[child] = transforms[parent] @ origin @ _axis_rotation(axis, values[index])
                queue.append(child)
        result = []
        for link, (collision_origin, radius) in self._spheres.items():
            transform = transforms.get(link)
            if transform is None:
                continue
            center = (transform @ collision_origin @ np.array([0., 0., 0., 1.]))[:3]
            result.append((center, radius))
        return result

    @property
    def sphere_count(self):
        return len(self._spheres)
