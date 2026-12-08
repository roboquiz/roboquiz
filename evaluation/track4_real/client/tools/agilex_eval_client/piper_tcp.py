"""Piper flange/link6 to the calibrated gripper TCP convention.

The existing layout projector defines the TCP proxy as the gripper center
offset from the reported Piper end pose.  Keep this transform in one module so
observations, targets, IK and receipts use the same convention.
"""
from __future__ import annotations

import numpy as np

from .eef_trajectory import canonicalize_eef20, rot6d_to_matrix

TCP_OFFSETS_M = {
    "left": np.asarray([0.001, 0.0, 0.140], dtype=np.float64),
    "right": np.asarray([0.001, 0.0, 0.135], dtype=np.float64),
}


def _matrix_to_rot6d(rotation: np.ndarray) -> np.ndarray:
    return np.concatenate((rotation[:, 0], rotation[:, 1]))


def flange_arm_to_tcp(values, side: str) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    rotation = rot6d_to_matrix(values[3:9])
    result = values.copy()
    result[:3] = values[:3] + rotation @ TCP_OFFSETS_M[side]
    return result


def tcp_arm_to_flange(values, side: str) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    rotation = rot6d_to_matrix(values[3:9])
    result = values.copy()
    result[:3] = values[:3] - rotation @ TCP_OFFSETS_M[side]
    return result


def flange_eef20_to_tcp(value) -> list[float]:
    source = canonicalize_eef20(value)
    result = np.concatenate((flange_arm_to_tcp(source[:10], "left"),
                             flange_arm_to_tcp(source[10:], "right")))
    return result.tolist()


def tcp_eef20_to_flange(value) -> list[float]:
    source = canonicalize_eef20(value)
    result = np.concatenate((tcp_arm_to_flange(source[:10], "left"),
                             tcp_arm_to_flange(source[10:], "right")))
    return result.tolist()
