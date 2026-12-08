"""Single-control legacy rigid lifts from native Track3 forces and pose."""

from functools import lru_cache
import hashlib
import importlib.util
import json
import math
from pathlib import Path

if __package__:
    from .replay_action_step_v1 import rotated_z
else:
    from replay_action_step_v1 import rotated_z


@lru_cache(maxsize=4)
def contact_engine(path, sha256):
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == sha256
    spec = importlib.util.spec_from_file_location("frozen_contact_engine", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def readback(goal, pairs, pose, config, control, physics_tick, sim_time_s):
    engine = contact_engine(goal["contact_engine"]["path"], goal["contact_engine"]["sha256"])
    contact = {arm: engine.contact_evidence(pair, config) for arm, pair in pairs.items()}
    assert set(contact) == {"left", "right"} and all(
        x and x["kind"] == "rigid_contact_force" for x in contact.values()
    ), "No valid pair-filtered rigid force evidence for the target"
    held = [arm for arm, evidence in contact.items() if evidence["grasp"]]
    if not held:
        return None, None
    assert pose is not None and len(pose) == 7 and all(math.isfinite(v) for v in pose)
    lowest = min(rotated_z(vertex, pose) for vertex in goal["bbox_vertices"])
    rise = rotated_z(goal["center_local"], pose) - goal["initial_center_z_m"]
    clearance = lowest - goal["anchor_lowest_z_m"]
    terminal = None
    if rise >= goal["minimum_rise_m"] - 1e-9 and clearance > goal["pose_tolerance_m"]:
        terminal = dict(
            success=True,
            held_by=held[0],
            rise_m=rise,
            bottom_rise_m=clearance,
            control=control,
            physics_tick=physics_tick,
            time=sim_time_s,
        )
    return held[0], terminal


def first_from_metrics(goal, trace, controls):
    with Path(trace).open() as stream:
        metadata = json.loads(next(stream))
        rows = [json.loads(line) for line in stream]
    if rows and rows[-1].get("kind") == "episode_end":
        rows.pop()
    assert all("action_step" in row for row in rows), "Unexpected record in native force trace"
    config = metadata["config"]
    assert metadata["kind"] == "metadata" and config == goal["contact_config"]
    candidates = [
        key
        for key, value in metadata["candidates"].items()
        if value["layout_label"] == goal["target"]
        and value["sim_name"] == goal["sim_name"]
        and value["record_type"] == "Rigid"
    ]
    assert len(candidates) == 1 and candidates[0] not in metadata["contact_errors"], "Unresolved target force filter"
    key = candidates[0]
    clock = goal["anchor_client_step"]
    rows = [row for row in rows if clock <= row["action_step"] <= clock + controls]
    assert [row["action_step"] for row in rows] == list(range(clock, clock + controls + 1)), (
        "Incomplete native observation clock"
    )
    origin = rows[0]["physics_step"]
    assert [row["physics_step"] - origin for row in rows] == list(range(0, (controls + 1) * 10, 10)), (
        "Native force and pose samples do not span the measured controls"
    )
    first = None
    for i, row in enumerate(rows[1:], 1):
        pose = row["objects"].get(key, {}).get("pose")
        pairs = {arm: row["contacts"][arm + "_arm"][key] for arm in ("left", "right")}
        _, terminal = readback(
            goal,
            pairs,
            pose,
            config,
            i,
            row["physics_step"] - origin,
            (row["physics_step"] - origin) * metadata["physics_dt_s"],
        )
        if first is None:
            first = terminal
    return first
