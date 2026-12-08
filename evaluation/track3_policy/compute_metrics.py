"""Offline metrics using explicit per-episode feasible and ordered target sets."""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

if __package__:
    from .goal_metrics import selection_metrics, stage_transition_metrics
    from .goal_sets import merge_goal_catalog
    from .efficiency import efficiency_metrics, DEFAULT_REFERENCE_ROOT
else:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from Metrics.goal_metrics import selection_metrics, stage_transition_metrics
    from Metrics.goal_sets import merge_goal_catalog
    from Metrics.efficiency import efficiency_metrics, DEFAULT_REFERENCE_ROOT


MAX_CONTIGUOUS_GAP_S = 0.10
SPARC_CUTOFF_HZ = 10.0
SPARC_AMPLITUDE_THRESHOLD = 0.05
JERK_SMOOTHING_SAMPLES = 5


class PhaseTimer:
    def __init__(self):
        self.started_ns = time.perf_counter_ns()
        self.phases_ns = {}

    @contextmanager
    def phase(self, name):
        started = time.perf_counter_ns()
        try:
            yield
        finally:
            self.phases_ns[name] = self.phases_ns.get(name, 0) + time.perf_counter_ns() - started

    def report(self):
        now = time.perf_counter_ns()
        return {
            "clock": "time.perf_counter_ns monotonic",
            "phases_ms": {name: value / 1e6 for name, value in self.phases_ns.items()},
            "total_ms_before_timing_write": (now - self.started_ns) / 1e6,
        }


def read_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {path}:{line_number}: {exc}") from exc
    return rows


def finite_vector(value, size):
    return (isinstance(value, list) and len(value) == size and
            all(isinstance(x, (int, float)) and math.isfinite(x) for x in value))


def safe_ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def mean_or_none(values):
    values = [x for x in values if isinstance(x, (int, float)) and math.isfinite(x)]
    return statistics.fmean(values) if values else None


def metadata(rows):
    return next((row for row in rows if row.get("kind") == "metadata"), {})


def action_rows(rows):
    return [row for row in rows if row.get("kind") == "action"]


def state_rows(rows):
    return [row for row in rows if "sim_time_s" in row and isinstance(row.get("arms"), dict)]


def candidate_aliases(meta):
    """Return every public/simulator alias -> layout label mapping."""
    labels = {}
    aliases_by_event_object = {}
    for key, item in meta.get("candidates", {}).items():
        if not isinstance(item, dict):
            continue
        label = item.get("layout_label", item.get("label"))
        aliases = {key}
        for field in ("object_id", "inst_name", "sim_name"):
            if item.get(field):
                aliases.add(item[field])
        for alias in aliases:
            labels[alias] = label
            aliases_by_event_object[alias] = aliases
    return labels, aliases_by_event_object


def resolve_label(event, labels):
    for key in (event.get("object"), event.get("sim_name")):
        if key in labels:
            return labels[key]
    return None


def event_time(row):
    """Return the best available simulation timestamp for an event row."""
    for key in ("confirmed_time_s", "sim_time_s", "onset_time_s"):
        value = row.get(key)
        if isinstance(value, (int, float)) and math.isfinite(value):
            return float(value)
    return None


def operation_key(row):
    return row.get("arm"), row.get("operation_id")


def build_operations(actions):
    operations = {}
    for row in actions:
        if row.get("kind") != "action":
            continue
        key = operation_key(row)
        if row.get("action") == "grasp" and row.get("event") == "occurred":
            operations[key] = {
                "arm": row.get("arm"), "operation_id": row.get("operation_id"),
                "object": row.get("object"), "sim_name": row.get("sim_name"),
                "grasp_time_s": row.get("confirmed_time_s"), "terminal_action": None,
                "terminal_time_s": None,
            }
        elif row.get("action") in ("release", "drop") and row.get("event") == "occurred":
            if key in operations:
                operations[key]["terminal_action"] = row["action"]
                operations[key]["terminal_time_s"] = row.get("confirmed_time_s")
    return list(operations.values())


def grasp_stability_metrics(actions):
    operations = build_operations(actions)
    established = len(operations)
    released = sum(op["terminal_action"] == "release" for op in operations)
    dropped = sum(op["terminal_action"] == "drop" for op in operations)
    censored = established - released - dropped
    durations = [op["terminal_time_s"] - op["grasp_time_s"] for op in operations
                 if isinstance(op.get("terminal_time_s"), (int, float)) and
                 isinstance(op.get("grasp_time_s"), (int, float))]
    invalid = sum(row.get("action") == "grasp_invalid" and row.get("event") == "occurred"
                  for row in actions)
    undetermined = sum(row.get("kind") == "quality" and row.get("reason") == "grasp_undetermined"
                       for row in actions)
    return {
        "definition": "established grasp / (established grasp + grasp_invalid); grasp_undetermined is excluded",
        "established_grasps": established,
        "release_count": released,
        "drop_count": dropped,
        "censored_hold_count": censored,
        "grasp_invalid_count": invalid,
        "grasp_undetermined_count": undetermined,
        "stability": safe_ratio(established, established + invalid),
        "hold_duration_mean_s": mean_or_none(durations),
        "hold_duration_median_s": statistics.median(durations) if durations else None,
        "operations": operations,
    }


def transport_metrics(actions, states=None, meta=None):
    """Observed release/drop outcomes of all established grasps, no distance gate."""
    operations = build_operations(actions)
    released = sum(op["terminal_action"] == "release" for op in operations)
    dropped = sum(op["terminal_action"] == "drop" for op in operations)
    return {
        "definition": "normal release / (normal release + drop) over established grasps; no displacement requirement",
        "transport_attempt_count": len(operations),
        "stable_transport_count": released,
        "unstable_transport_count": dropped,
        "censored_transport_count": len(operations) - released - dropped,
        "stability": safe_ratio(released, released + dropped),
        "operations": operations,
    }


def smooth_columns(values, window=JERK_SMOOTHING_SAMPLES):
    if len(values) < window or window <= 1:
        return values.copy()
    pad = window // 2
    padded = np.pad(values, ((pad, pad), (0, 0)), mode="edge")
    kernel = np.ones(window, dtype=float) / window
    return np.stack([np.convolve(padded[:, i], kernel, mode="valid") for i in range(values.shape[1])], axis=1)


def sparc(speed, sample_hz):
    if len(speed) < 4 or not math.isfinite(sample_hz) or sample_hz <= 0:
        return None
    spectrum = np.abs(np.fft.rfft(np.asarray(speed, dtype=float)))
    peak = float(np.max(spectrum)) if len(spectrum) else 0.0
    if peak <= 1e-12:
        return None
    spectrum /= peak
    frequencies = np.fft.rfftfreq(len(speed), d=1.0 / sample_hz)
    allowed = np.flatnonzero((frequencies <= min(SPARC_CUTOFF_HZ, sample_hz / 2)) &
                             (spectrum >= SPARC_AMPLITUDE_THRESHOLD))
    if len(allowed) == 0:
        return None
    last = max(1, int(allowed[-1]))
    f = frequencies[:last + 1]
    m = spectrum[:last + 1]
    cutoff = float(f[-1])
    if cutoff <= 0:
        return None
    return -float(np.sum(np.sqrt(np.diff(f / cutoff) ** 2 + np.diff(m) ** 2)))


def quaternion_angle(a, b):
    qa = np.asarray(a, dtype=float)
    qb = np.asarray(b, dtype=float)
    na, nb = np.linalg.norm(qa), np.linalg.norm(qb)
    if na <= 1e-12 or nb <= 1e-12:
        return None
    dot = min(1.0, abs(float(np.dot(qa / na, qb / nb))))
    return 2.0 * math.acos(dot)


def arm_kinematics(samples):
    if len(samples) < 2:
        return {"available": False, "reason": "fewer than two valid EE pose samples",
                "sample_count": len(samples)}
    times = np.asarray([row[0] for row in samples], dtype=float)
    positions = np.asarray([row[1][:3] for row in samples], dtype=float)
    quaternions = [row[1][3:] for row in samples]
    intervals = np.diff(times)
    deltas = np.diff(positions, axis=0)
    valid = (intervals > 0) & (intervals <= MAX_CONTIGUOUS_GAP_S + 1e-9)
    speeds = np.linalg.norm(deltas[valid], axis=1) / intervals[valid]
    angular_speeds = []
    for index, ok in enumerate(valid):
        angle = quaternion_angle(quaternions[index], quaternions[index + 1])
        if ok and angle is not None:
            angular_speeds.append(angle / intervals[index])
    path_length = float(np.sum(np.linalg.norm(deltas[valid], axis=1)))
    net = float(np.linalg.norm(positions[-1] - positions[0]))
    result = {
        "available": True,
        "sample_count": len(samples),
        "duration_s": float(times[-1] - times[0]),
        "path_length_m": path_length,
        "end_displacement_m": net,
        "linear_speed_peak_m_s": float(np.max(speeds)) if len(speeds) else None,
        "angular_speed_peak_rad_s": max(angular_speeds) if angular_speeds else None,
        "sparc": None,
        "jerk_rms_m_s3": None,
        "jerk_peak_m_s3": None,
        "contiguous_interval_fraction": safe_ratio(int(np.sum(valid)), len(valid)),
    }
    # SPARC assumes an approximately uniform series; normal logs are 25 Hz.
    positive_dt = intervals[intervals > 0]
    if len(speeds) >= 4 and len(positive_dt) and np.all(valid):
        result["sparc"] = sparc(speeds, 1.0 / float(np.median(positive_dt)))
    # Jerk is a third position derivative after a five-sample moving average.
    if len(samples) >= 7 and np.all(intervals > 0) and np.max(intervals) <= MAX_CONTIGUOUS_GAP_S + 1e-9:
        filtered = smooth_columns(positions)
        velocity = np.gradient(filtered, times, axis=0, edge_order=2)
        acceleration = np.gradient(velocity, times, axis=0, edge_order=2)
        jerk = np.gradient(acceleration, times, axis=0, edge_order=2)
        norms = np.linalg.norm(jerk, axis=1)
        margin = JERK_SMOOTHING_SAMPLES // 2 + 1
        interior = norms[margin:-margin] if len(norms) > 2 * margin else norms
        result["jerk_rms_m_s3"] = float(np.sqrt(np.mean(interior ** 2)))
        result["jerk_peak_m_s3"] = float(np.max(interior))
    return result


def kinematic_metrics(states):
    arm_names = sorted({name for row in states for name in row.get("arms", {})})
    result = {}
    for arm in arm_names:
        samples = []
        for row in states:
            t = row.get("sim_time_s")
            pose = row.get("arms", {}).get(arm, {}).get("ee_pose")
            if isinstance(t, (int, float)) and finite_vector(pose, 7):
                samples.append((float(t), pose))
        result[arm] = arm_kinematics(samples)
    available = [value for value in result.values() if value.get("available")]
    return {
        "definitions": {
            "sparc": "spectral arc length of derived EE linear speed; 10 Hz max and 0.05 normalized amplitude cutoff",
            "jerk": "RMS/peak norm of the third derivative of EE position after a five-sample moving average",
            "path_length": "sum of adjacent EE translation distances across gaps <=0.10 s",
            "end_displacement": "Euclidean distance between first and last EE positions",
        },
        "arms": result,
        "both_arms": {
            "path_length_sum_m": sum(x["path_length_m"] for x in available),
            "end_displacement_mean_m": mean_or_none([x["end_displacement_m"] for x in available]),
            "linear_speed_peak_m_s": max((x["linear_speed_peak_m_s"] for x in available
                                           if x["linear_speed_peak_m_s"] is not None), default=None),
            "angular_speed_peak_rad_s": max((x["angular_speed_peak_rad_s"] for x in available
                                              if x["angular_speed_peak_rad_s"] is not None), default=None),
            "sparc_mean": mean_or_none([x["sparc"] for x in available]),
            "jerk_rms_mean_m_s3": mean_or_none([x["jerk_rms_m_s3"] for x in available]),
            "jerk_peak_m_s3": max((x["jerk_peak_m_s3"] for x in available
                                    if x["jerk_peak_m_s3"] is not None), default=None),
        },
    }


def discover_pairs(metrics_dir):
    metrics_dir = Path(metrics_dir)
    state_files = sorted(list(metrics_dir.glob("*.states.jsonl")) + list(metrics_dir.glob("*.state.jsonl")))
    pairs = []
    for state in state_files:
        stem = state.name[:-len(".states.jsonl")] if state.name.endswith(".states.jsonl") else state.name[:-len(".state.jsonl")]
        action = metrics_dir / f"{stem}.actions.jsonl"
        if action.exists():
            pairs.append((state, action, stem))
    return pairs


def find_result(metrics_dir, explicit=None):
    if explicit:
        return Path(explicit)
    current = Path(metrics_dir)
    for parent in (current, *current.parents):
        candidate = parent / "_result.json"
        if candidate.exists():
            return candidate
    return None


def official_result(path):
    if path is None or not path.exists():
        return {"available": False, "reason": "_result.json not found"}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "available": True,
        "source": str(path),
        "success_rate": data.get("success_rate"),
        "score": data.get("score"),
        "eval_time": data.get("eval_time"),
        "details": data.get("details"),
    }


def official_episode_success(task_result, stem, seed, episode_count):
    """Use the native per-environment result when classifying terminal transitions."""
    if not task_result.get("available"):
        return None
    details = task_result.get("details") or {}
    match = re.match(r"env(\d+)_seed", stem)
    if match:
        detail = details.get(str(int(match.group(1))))
        if isinstance(detail, dict) and isinstance(detail.get("success"), bool):
            return detail["success"]
    if seed is not None:
        matching = [detail for detail in details.values()
                    if isinstance(detail, dict) and detail.get("layout_id") == seed]
        if len(matching) == 1 and isinstance(matching[0].get("success"), bool):
            return matching[0]["success"]
    if episode_count == 1 and task_result.get("success_rate") in (0, 1):
        return bool(task_result["success_rate"])
    return None


def aggregate(episodes, task_result):
    selections = [e["selection"] for e in episodes]
    evaluable_first = [x["first_selection_correct"] for x in selections
                       if x["first_selection_correct"] is not None]
    seq_den = sum(x["evaluable_selection_count"] for x in selections)
    seq_num = sum(x["sequential_correct_count"] for x in selections)
    grasps = [e["grasp_stability"] for e in episodes]
    established = sum(x["established_grasps"] for x in grasps)
    invalid = sum(x["grasp_invalid_count"] for x in grasps)
    undetermined = sum(x["grasp_undetermined_count"] for x in grasps)
    releases = sum(x["release_count"] for x in grasps)
    drops = sum(x["drop_count"] for x in grasps)
    transports = [e["transport_stability"] for e in episodes]
    stable = sum(x["stable_transport_count"] for x in transports)
    unstable = sum(x["unstable_transport_count"] for x in transports)
    arm_metrics = [arm for e in episodes for arm in e["kinematics"]["arms"].values()
                   if arm.get("available")]
    transitions = [e["stage_transition"] for e in episodes]
    reasonable_transitions = sum(x["reasonable_transition_count"] for x in transitions)
    repeated_targets = sum(x["repeated_target_count"] for x in transitions)
    stagnations = sum(x["stagnation_count"] for x in transitions)
    transition_denominator = sum(x["denominator"] for x in transitions)
    return {
        "episode_log_count": len(episodes),
        "path_efficiency_mean": mean_or_none([e.get('efficiency', {}).get('path_efficiency') for e in episodes]),
        "time_efficiency_mean": mean_or_none([e.get('efficiency', {}).get('time_efficiency') for e in episodes]),
        "efficiency_evaluable_episode_count": sum(e.get('efficiency', {}).get('available', False) for e in episodes),
        "first_selection_accuracy": safe_ratio(sum(x is True for x in evaluable_first), len(evaluable_first)),
        "first_selection_evaluable_episodes": len(evaluable_first),
        "all_selection_accuracy": safe_ratio(seq_num, seq_den),
        "sequential_correct_count": seq_num,
        "sequential_evaluable_count": seq_den,
        "stage_transition_accuracy": safe_ratio(reasonable_transitions, transition_denominator),
        "reasonable_transition_count": reasonable_transitions,
        "repeated_target_count": repeated_targets,
        "wrong_target_count": sum(x["wrong_target_count"] for x in transitions),
        "stagnation_count": stagnations,
        "stage_transition_denominator": transition_denominator,
        "stage_transition_unevaluable_completion_count": sum(
            x["unevaluable_completion_count"] for x in transitions),
        "stage_transition_other_or_unknown_target_count": sum(
            x["other_or_unknown_target_count"] for x in transitions),
        "grasp_stability": safe_ratio(established, established + invalid),
        "established_grasp_count": established,
        "grasp_invalid_count": invalid,
        "grasp_undetermined_count": undetermined,
        "release_count": releases,
        "drop_count": drops,
        "censored_hold_count": sum(x["censored_hold_count"] for x in grasps),
        "transport_stability": safe_ratio(stable, stable + unstable),
        "stable_transport_count": stable,
        "unstable_transport_count": unstable,
        "censored_transport_count": sum(x["censored_transport_count"] for x in transports),
        "path_length_sum_m": sum(x["path_length_m"] for x in arm_metrics),
        "end_displacement_mean_m": mean_or_none([x["end_displacement_m"] for x in arm_metrics]),
        "linear_speed_peak_m_s": max((x["linear_speed_peak_m_s"] for x in arm_metrics
                                       if x["linear_speed_peak_m_s"] is not None), default=None),
        "angular_speed_peak_rad_s": max((x["angular_speed_peak_rad_s"] for x in arm_metrics
                                          if x["angular_speed_peak_rad_s"] is not None), default=None),
        "sparc_mean": mean_or_none([x["sparc"] for x in arm_metrics]),
        "jerk_rms_mean_m_s3": mean_or_none([x["jerk_rms_m_s3"] for x in arm_metrics]),
        "jerk_peak_m_s3": max((x["jerk_peak_m_s3"] for x in arm_metrics
                                if x["jerk_peak_m_s3"] is not None), default=None),
        "task_success_rate": task_result.get("success_rate") if task_result.get("available") else None,
        "task_score": task_result.get("score") if task_result.get("available") else None,
    }


def compute(metrics_dir, output=None, result_path=None, targets_path=None, reference_root=DEFAULT_REFERENCE_ROOT):
    timer = PhaseTimer()
    metrics_dir = Path(metrics_dir)
    output = Path(output) if output else metrics_dir / "metrics_summary.json"
    timing_output = output.with_name("metrics_computation_timing.json")
    targets_path = Path(targets_path) if targets_path else Path(__file__).with_name("target_objects.json")
    with timer.phase("discovery"):
        pairs = discover_pairs(metrics_dir)
        if not pairs:
            raise FileNotFoundError(f"no matching state/actions JSONL pair in {metrics_dir}")
        targets = json.loads(targets_path.read_text(encoding="utf-8"))
    with timer.phase("read_official_result"):
        task_result = official_result(find_result(metrics_dir, result_path))
    episodes = []
    for state_path, action_path, stem in pairs:
        with timer.phase("read_state_logs"):
            states_all = read_jsonl(state_path)
        with timer.phase("read_action_logs"):
            actions_all = read_jsonl(action_path)
        meta = merge_goal_catalog(actions_all, metadata(actions_all) or metadata(states_all))
        states = state_rows(states_all)
        actions = action_rows(actions_all) + [row for row in actions_all if row.get("kind") == "quality"]
        with timer.phase("selection_metrics"):
            selection = selection_metrics(actions_all, meta, targets)
        with timer.phase("stage_transition_metrics"):
            episode_success = official_episode_success(task_result, stem, meta.get("seed"), len(pairs))
            stage_transition = stage_transition_metrics(actions_all, meta, targets,
                                                        official_success=episode_success)
        with timer.phase("grasp_stability_metrics"):
            grasp_stability = grasp_stability_metrics(actions)
        with timer.phase("transport_stability_metrics"):
            transport_stability = transport_metrics(actions, states, meta)
        with timer.phase("kinematic_metrics"):
            kinematics = kinematic_metrics(states)
        with timer.phase("efficiency_metrics"):
            efficiency = efficiency_metrics(states, actions_all, meta, episode_success, reference_root)
        episodes.append({
            "log_stem": stem,
            "task": meta.get("task"),
            "seed": meta.get("seed"),
            "observation_hz": meta.get("observation_hz"),
            "state_sample_count": len(states),
            "selection": selection,
            "stage_transition": stage_transition,
            "grasp_stability": grasp_stability,
            "transport_stability": transport_stability,
            "kinematics": kinematics,
            "efficiency": efficiency,
        })
    with timer.phase("aggregate_metrics"):
        aggregate_metrics = aggregate(episodes, task_result)
        document = {
            "schema_version": 5,
            "source_metrics_dir": str(metrics_dir),
            "scope": {
                "selection": "episode feasible targets for all choices; first ordered target set for first choice",
                "stage_transition": "explicit goal transitions and next ordered target sets; missing catalogs are unevaluable",
                "transport": "normal release / (normal release + drop); all established grasps, no displacement threshold; unfinished holds excluded",
                "kinematics": "EE translation/orientation sampled by native observation logs",
                "task_outcome": "official RoboDojo _result.json only",
            },
            "aggregate": aggregate_metrics,
            "official_task_result": task_result,
            "episodes": episodes,
        }
    with timer.phase("summary_serialization"):
        encoded = json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False)
    with timer.phase("summary_write"):
        output.write_text(encoded + "\n", encoding="utf-8")
    timing = timer.report()
    timing.update({
        "schema_version": 1,
        "summary_file": output.name,
        "episode_log_count": len(episodes),
        "state_sample_count": sum(x["state_sample_count"] for x in episodes),
        "note": "phase totals measure offline metric computation and file I/O; they are not simulation runtime",
    })
    timing_output.write_text(json.dumps(timing, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output, timing_output, document, timing


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics_dir", type=Path, help="directory containing matching state/actions JSONL files")
    parser.add_argument("--output", type=Path, help="default: <metrics_dir>/metrics_summary.json")
    parser.add_argument("--result", type=Path, help="explicit RoboDojo _result.json")
    parser.add_argument("--targets", type=Path, help="explicit target_objects.json")
    parser.add_argument("--reference-root", type=Path, default=DEFAULT_REFERENCE_ROOT,
                        help="reference dataset root, or exact task/category dataset root")
    args = parser.parse_args(argv)
    output, timing, document, times = compute(args.metrics_dir, args.output, args.result, args.targets, args.reference_root)
    print(f"[Metrics] metric summary: {output}")
    print(f"[Metrics] computation timing: {timing}")
    print(json.dumps(document["aggregate"], ensure_ascii=False, indent=2, allow_nan=False))
    print(f"[Metrics] offline computation total: {times['total_ms_before_timing_write']:.3f} ms")


if __name__ == "__main__":
    main()
