"""Offline metrics that can be derived from a Songling real-robot package.

The simulation handoff contains event and reference-trace metrics that are not
present in the real-robot evidence.  This module therefore computes only the
metrics supported by measured EE pose topics.  Model actions and interpolated
commands are kept as provenance and are never treated as measured EE motion.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


RULE_REVISION = "real_robot_v1"
POSE_TOPICS = {
    "left": "/puppet/end_pose_left",
    "right": "/puppet/end_pose_right",
}


def _metric(
    value: Optional[float],
    unit: str,
    *,
    available: int = 0,
    numerator: Optional[float] = None,
    denominator: Optional[float] = None,
    na_reason: Optional[str] = None,
    source_file: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "value": None if value is None else float(value),
        "unit": unit,
        "available_episode_count": int(available),
        "numerator": numerator,
        "denominator": denominator,
        "na_reason": na_reason,
        "source_file": source_file,
        "rule_revision": RULE_REVISION,
    }


def _finite_samples(samples: Iterable[Tuple[float, Sequence[float]]]) -> List[Tuple[float, np.ndarray]]:
    result: List[Tuple[float, np.ndarray]] = []
    for timestamp, position in samples:
        try:
            timestamp = float(timestamp)
            point = np.asarray(position, dtype=np.float64).reshape(3)
        except (TypeError, ValueError):
            continue
        if math.isfinite(timestamp) and np.all(np.isfinite(point)):
            result.append((timestamp, point))
    result.sort(key=lambda item: item[0])
    return result


def _sparc(samples: List[Tuple[float, np.ndarray]]) -> Tuple[Optional[float], Optional[str]]:
    if len(samples) < 5:
        return None, "fewer_than_4_velocity_samples"
    times = np.asarray([item[0] for item in samples], dtype=np.float64)
    positions = np.stack([item[1] for item in samples])
    dts = np.diff(times)
    if np.any(dts <= 0):
        return None, "non_monotonic_timestamps"
    if np.any(dts > 0.10):
        return None, "time_gap_gt_0.10s"
    velocities = np.linalg.norm(np.diff(positions, axis=0), axis=1) / dts
    if len(velocities) < 4 or not np.any(velocities > 0):
        return None, "zero_velocity_spectrum"
    sample_dt = float(np.median(dts))
    frequencies = np.fft.rfftfreq(len(velocities), d=sample_dt)
    spectrum = np.abs(np.fft.rfft(velocities))
    peak = float(np.max(spectrum))
    if not math.isfinite(peak) or peak <= 0:
        return None, "zero_velocity_spectrum"
    spectrum = spectrum / peak
    nyquist = 0.5 / sample_dt
    limit = min(10.0, nyquist)
    candidates = np.flatnonzero(
        (frequencies > 0)
        & (frequencies <= limit + 1e-12)
        & (spectrum >= 0.05)
    )
    if not len(candidates):
        return None, "no_spectral_cutoff"
    cutoff_index = int(candidates[-1])
    cutoff = float(frequencies[cutoff_index])
    selected_f = frequencies[: cutoff_index + 1]
    selected_s = spectrum[: cutoff_index + 1]
    if len(selected_f) < 2 or cutoff <= 0:
        return None, "no_spectral_cutoff"
    score = -float(np.sum(np.sqrt((np.diff(selected_f) / cutoff) ** 2 + np.diff(selected_s) ** 2)))
    return score, None


def compute_arm_kinematics(
    samples: Iterable[Tuple[float, Sequence[float]]],
    *,
    source_file: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute path, displacement, sampling quality and SPARC for one arm.

    Timestamps are ROS publish/header time in seconds.  A gap over 100 ms is
    excluded from path integration and makes SPARC unavailable, preserving the
    handoff's missing-evidence semantics.
    """
    finite = _finite_samples(samples)
    base = {
        "observation_count": len(finite),
        "time_source": "ros_publish_time_ns",
        "source_file": source_file,
        "rule_revision": RULE_REVISION,
    }
    if len(finite) < 2:
        return {
            **base,
            "duration_s": None,
            "median_dt_s": None,
            "max_dt_s": None,
            "gap_count": 0,
            "path_length_m": _metric(None, "m", na_reason="fewer_than_2_pose_samples", source_file=source_file),
            "end_displacement_m": _metric(None, "m", na_reason="fewer_than_2_pose_samples", source_file=source_file),
            "sparc": _metric(None, "dimensionless", na_reason="fewer_than_4_velocity_samples", source_file=source_file),
        }
    times = np.asarray([item[0] for item in finite], dtype=np.float64)
    positions = np.stack([item[1] for item in finite])
    dts = np.diff(times)
    distances = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    valid = (dts > 0) & (dts <= 0.10)
    gap_count = int(np.count_nonzero(~valid))
    path = float(np.sum(distances[valid])) if np.any(valid) else None
    path_reason = None if path is not None else "no_valid_pose_intervals"
    displacement = float(np.linalg.norm(positions[-1] - positions[0]))
    sparc, sparc_reason = _sparc(finite)
    return {
        **base,
        "duration_s": float(times[-1] - times[0]),
        "median_dt_s": float(np.median(dts)),
        "max_dt_s": float(np.max(dts)),
        "gap_count": gap_count,
        "valid_interval_count": int(np.count_nonzero(valid)),
        "path_length_m": _metric(
            path,
            "m",
            available=1 if path is not None else 0,
            numerator=path,
            denominator=1 if path is not None else 0,
            na_reason=path_reason,
            source_file=source_file,
        ),
        "end_displacement_m": _metric(
            displacement,
            "m",
            available=1,
            numerator=displacement,
            denominator=1,
            source_file=source_file,
        ),
        "sparc": _metric(
            sparc,
            "dimensionless",
            available=1 if sparc is not None else 0,
            numerator=sparc,
            denominator=1 if sparc is not None else 0,
            na_reason=sparc_reason,
            source_file=source_file,
        ),
    }


def _mean_metric(metrics: Sequence[Dict[str, Any]], unit: str, source_file: Optional[str]) -> Dict[str, Any]:
    values = [float(item["value"]) for item in metrics if item.get("value") is not None]
    if not values:
        return _metric(None, unit, available=0, numerator=0, denominator=0,
                       na_reason="no_valid_arm_values", source_file=source_file)
    return _metric(float(np.mean(values)), unit, available=len(values),
                   numerator=len(values), denominator=len(values), source_file=source_file)


def compute_episode_kinematics(
    arm_samples: Dict[str, Iterable[Tuple[float, Sequence[float]]]],
    *,
    source_file: Optional[str] = None,
) -> Dict[str, Any]:
    arms = {
        side: compute_arm_kinematics(samples, source_file=source_file)
        for side, samples in arm_samples.items()
        if side in ("left", "right")
    }
    path_values = [arms[side]["path_length_m"]["value"] for side in ("left", "right")
                   if side in arms and arms[side]["path_length_m"]["value"] is not None]
    displacement_values = [arms[side]["end_displacement_m"]["value"] for side in ("left", "right")
                           if side in arms and arms[side]["end_displacement_m"]["value"] is not None]
    sparc_values = [arms[side]["sparc"]["value"] for side in ("left", "right")
                    if side in arms and arms[side]["sparc"]["value"] is not None]
    durations = [arms[side]["duration_s"] for side in ("left", "right")
                 if side in arms and arms[side]["duration_s"] is not None]
    both = {
        "path_length_sum_m": _metric(
            float(np.sum(path_values)) if len(path_values) == 2 else None,
            "m",
            available=1 if len(path_values) == 2 else 0,
            numerator=float(np.sum(path_values)) if len(path_values) == 2 else 0,
            denominator=1 if len(path_values) == 2 else 0,
            na_reason=None if len(path_values) == 2 else "missing_left_or_right_path",
            source_file=source_file,
        ),
        "end_displacement_mean_m": _mean_metric(
            [{"value": value} for value in displacement_values], "m", source_file
        ),
        "sparc_mean": _mean_metric(
            [{"value": value} for value in sparc_values], "dimensionless", source_file
        ),
    }
    return {
        "source_file": source_file,
        "time_source": "ros_publish_time_ns",
        "arms": arms,
        "both_arms": both,
        "duration_s": float(max(durations)) if durations else None,
        "duration_metric": _metric(
            float(max(durations)) if durations else None,
            "s",
            available=1 if durations else 0,
            numerator=float(max(durations)) if durations else 0,
            denominator=1 if durations else 0,
            na_reason=None if durations else "missing_pose_samples",
            source_file=source_file,
        ),
    }


def _message_timestamp(message: Any) -> Optional[float]:
    stamp = getattr(message.ros_msg, "header", None)
    stamp = getattr(stamp, "stamp", None)
    if stamp is not None:
        try:
            value = float(stamp.to_sec())
            if math.isfinite(value) and value > 0:
                return value
        except (AttributeError, TypeError, ValueError):
            pass
    value = getattr(message, "publish_time_ns", None)
    try:
        value = float(value) / 1e9
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def _message_position(message: Any) -> Optional[Tuple[float, float, float]]:
    value = message.ros_msg
    pose = getattr(value, "pose", value)
    pose = getattr(pose, "pose", pose)
    position = getattr(pose, "position", None)
    if position is None:
        return None
    try:
        result = (float(position.x), float(position.y), float(position.z))
    except (AttributeError, TypeError, ValueError):
        return None
    return result if all(math.isfinite(item) for item in result) else None


def _read_mcap(path: Path) -> Dict[str, List[Tuple[float, Tuple[float, float, float]]]]:
    from mcap_ros1.reader import read_ros1_messages

    result: Dict[str, List[Tuple[float, Tuple[float, float, float]]]] = {"left": [], "right": []}
    topic_to_side = {topic: side for side, topic in POSE_TOPICS.items()}
    # Pass an explicitly managed handle so a decoder exception cannot leave
    # mcap_ros1's internally opened file alive during package finalization.
    with path.open("rb") as handle:
        for message in read_ros1_messages(handle, topics=list(topic_to_side)):
            side = topic_to_side.get(message.topic)
            if side is None:
                continue
            timestamp = _message_timestamp(message)
            position = _message_position(message)
            if timestamp is not None and position is not None:
                result[side].append((timestamp, position))
    return result


def _unsupported_metrics(source_file: Optional[str]) -> Dict[str, Any]:
    return {
        name: _metric(None, unit, na_reason=reason, source_file=source_file)
        for name, unit, reason in (
            ("first_target_selection", "ratio", "real_robot_target_selection_events_missing"),
            ("all_target_selection", "ratio", "real_robot_target_selection_events_missing"),
            ("grasp_stability", "ratio", "real_robot_grasp_events_missing"),
            ("drop_rate", "ratio", "real_robot_drop_events_missing"),
            ("stage_transition_accuracy", "ratio", "real_robot_goal_transition_events_missing"),
            ("local_success_once", "ratio", "real_robot_subtask_events_missing"),
            ("local_success_at_end", "ratio", "real_robot_subtask_events_missing"),
            ("drop_after_success", "ratio", "real_robot_subtask_events_missing"),
            ("goal_retention", "ratio", "real_robot_subtask_events_missing"),
            ("time_to_success", "s", "real_robot_completion_event_missing"),
        )
    }


def compute_real_metrics(package_dir: Path) -> Dict[str, Any]:
    """Compute evidence-backed metrics for one real-robot package.

    Missing MCAPs or unavailable event schemas produce a valid metrics file with
    explicit NA reasons instead of turning missing evidence into zeroes.
    """
    package_dir = Path(package_dir)
    mcap_paths = sorted((package_dir / "raw").rglob("*.mcap")) if (package_dir / "raw").is_dir() else []
    episodes: List[Dict[str, Any]] = []
    errors: List[str] = []
    for path in mcap_paths:
        source_file = str(path.relative_to(package_dir))
        try:
            samples = _read_mcap(path)
            episodes.append(compute_episode_kinematics(samples, source_file=source_file))
        except Exception as exc:  # preserve package finalization even if a decoder is unavailable
            errors.append(f"{source_file}: {exc}")
    source = ",".join(str(path.relative_to(package_dir)) for path in mcap_paths) or None
    path_values = [episode["both_arms"]["path_length_sum_m"]["value"] for episode in episodes
                   if episode["both_arms"]["path_length_sum_m"]["value"] is not None]
    displacement_values = [episode["both_arms"]["end_displacement_mean_m"]["value"] for episode in episodes
                           if episode["both_arms"]["end_displacement_mean_m"]["value"] is not None]
    sparc_values = [episode["both_arms"]["sparc_mean"]["value"] for episode in episodes
                    if episode["both_arms"]["sparc_mean"]["value"] is not None]
    reason = "missing_pose_mcap" if not mcap_paths else ("mcap_decode_failed" if not episodes else None)
    aggregate = {
        "path_length_m": _metric(
            float(np.mean(path_values)) if path_values else None,
            "m",
            available=len(path_values), numerator=len(path_values), denominator=len(path_values),
            na_reason=reason or (None if path_values else "no_valid_episode_path"), source_file=source,
        ),
        "end_displacement_mean_m": _metric(
            float(np.mean(displacement_values)) if displacement_values else None,
            "m",
            available=len(displacement_values), numerator=len(displacement_values), denominator=len(displacement_values),
            na_reason=reason or (None if displacement_values else "no_valid_episode_displacement"), source_file=source,
        ),
        "sparc_mean": _metric(
            float(np.mean(sparc_values)) if sparc_values else None,
            "dimensionless",
            available=len(sparc_values), numerator=len(sparc_values), denominator=len(sparc_values),
            na_reason=reason or (None if sparc_values else "no_valid_episode_sparc"), source_file=source,
        ),
    }
    unsupported = _unsupported_metrics(source)
    metrics = {**aggregate, **unsupported}
    return {
        "schema_version": 1,
        "rule_revision": RULE_REVISION,
        "time_source": "ros_publish_time_ns",
        "source_files": [str(path.relative_to(package_dir)) for path in mcap_paths],
        "episodes": episodes,
        "aggregate": aggregate,
        "metrics": metrics,
        "evidence": {
            "mcap_count": len(mcap_paths),
            "pose_topics": POSE_TOPICS,
            "model_actions_are_not_measured_ee": True,
            "errors": errors,
        },
    }


__all__ = [
    "RULE_REVISION",
    "compute_arm_kinematics",
    "compute_episode_kinematics",
    "compute_real_metrics",
]
