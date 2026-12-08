"""Runtime contract of the 600 shared RoboExam evaluation scenes (family ``roboexam``).

Every RoboExam track loads an evaluation episode the same way: ``simulator/``'s seed manager places the episode's
``layout.json``, and the task reads the sibling ``scene_manifest.json`` / ``task_initial_state.json`` through
``Metrics.episode_binding.load_episode``. Track 1 runs its cases on that simulator unchanged and, inside the same
single reset, restores the recording's measured frame 0 (object poses, robot joints), so the model's first
observation is the recorded start. Success and process scores are the simulator task's own
(``reward_manager.get_score``).

There is no per-case source lock: the simulator is the checkout's ``simulator/`` (``datapaths.simulator_root``).
Source verification covers the case input bytes, the frame-0 slices and the simulator's task source; the
receipt records the simulator task/config digests so a result names the simulator it ran on.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
from pathlib import Path

from .runtime import (
    ID24RuntimeError, NEW7, QUALIFICATION_CHECKS, REUSED17, SCHEMA, _digest, _file_ref, _stream_sha,
)

FAMILY = "roboexam"
ADAPTER = "roboexam_layout_reset_with_measured_frame_zero"
CONVEYOR = "match_and_pick_from_conveyor"
# Simulator files whose bytes decide a case's reset and score, besides the task module itself.
SIMULATOR_FILES = (
    "env/scene_manager/scene_manager.py", "env/scene_manager/layout_manager.py",
    "env/reward_manager/reward_manager.py", "env/reward_manager/func_parser.py",
    "env/seed_manager/seed_manager.py", "src/eval_client/eval_env.py",
)


def is_roboexam(record) -> bool:
    return isinstance(record, dict) and (record.get("runtime") or {}).get("family") == FAMILY


def simulator_root() -> Path:
    from ..datapaths import simulator_root as root

    return root()


def required_input_names(task):
    names = ["runtime_resolved_config.json"]
    if task != CONVEYOR:
        names += ["layout.json", "scene_manifest.json"]
    return names


def resolve_binding(record: dict) -> dict:
    """The case's runtime contract (no file is opened)."""
    task, case_id = record.get("task_name"), record.get("case_id")
    if task not in NEW7 | REUSED17:
        raise ID24RuntimeError("unsupported_id24_task")
    runtime = record.get("runtime") or {}
    if runtime.get("family") != FAMILY:
        raise ID24RuntimeError("roboexam_runtime_family_required")
    directory = record.get("payload_directory") or record.get("source_directory")
    if not isinstance(case_id, str) or not case_id or not directory:
        raise ID24RuntimeError("runtime_case_identity_required")
    if runtime.get("episode_directory") != str(directory):
        raise ID24RuntimeError("roboexam_episode_directory_mismatch")
    files = [_file_ref(row, directory) for row in record.get("files", [])]
    if len({row["path"] for row in files}) != len(files):
        raise ID24RuntimeError("runtime_file_reference_duplicate")
    required = required_input_names(task)
    names = {Path(row["path"]).name for row in files if Path(row["path"]).parent == Path(directory)}
    checks = list(QUALIFICATION_CHECKS) + ["simulator_layout_restored", "measured_frame_zero_restored"]
    ood = case_id.startswith("unibench-ood24-v1/")
    value = dict(
        schema=SCHEMA, case_id=case_id, task_name=task, family=FAMILY, adapter=ADAPTER,
        payload_directory=str(directory), native_task_name=task, input_files=files,
        initial_state_slices=deepcopy(record.get("initial_state_slices", [])),
        instruction=deepcopy(record.get("instruction")),
        required_input_names=required, missing_input_names=[n for n in required if n not in names],
        required_qualification_checks=checks, source_provenance=deepcopy(runtime), execution_lock=None,
        ood24_condition=deepcopy((record.get("ood24") or {}).get("condition")) if ood else None,
        admission="requires_source_verification", score_source="reward_manager.get_score",
        score_identity="roboexam_simulator", expert_actions_allowed=False,
        future_trajectory_read_allowed=False, reset_count=1,
    )
    value["binding_sha256"] = _digest(value)
    return value


def _sha(path) -> str:
    with Path(path).open("rb") as stream:
        return _stream_sha(stream)


def simulator_sources(task, root=None) -> dict:
    """sha256 of the simulator files that decide this task's reset and score (relative path -> digest)."""
    root = Path(root or simulator_root())
    names = [f"task/RoboDojo/tasks/{task}.py", f"task/RoboDojo/config/{task}.yml", *SIMULATOR_FILES]
    digests = {}
    for name in names:
        path = root / name
        if not path.is_file():
            raise ID24RuntimeError("roboexam_simulator_source_missing: " + str(path))
        digests[name] = _sha(path)
    return digests


def verify_sources(binding: dict) -> dict:
    """Verify the case inputs and frame-0 slices; bind the simulator sources the case will run on."""
    from .runtime import runtime_implementation_sha256

    if binding.get("schema") != SCHEMA or binding.get("family") != FAMILY:
        raise ID24RuntimeError("runtime_binding_schema_invalid")
    content = {k: v for k, v in binding.items() if k != "binding_sha256"}
    if _digest(content) != binding.get("binding_sha256"):
        raise ID24RuntimeError("runtime_binding_changed")
    if binding.get("missing_input_names"):
        raise ID24RuntimeError("runtime_initial_state_inputs_missing: " + ", ".join(binding["missing_input_names"]))
    for ref in binding["input_files"]:
        path = Path(ref["path"])
        if not path.is_file():
            raise ID24RuntimeError("runtime_bound_file_missing: " + str(path))
        if _sha(path) != ref["sha256"]:
            raise ID24RuntimeError("runtime_bound_file_changed: " + str(path))
    slices = binding.get("initial_state_slices", [])
    static = {"bbox", "native_vertex_indexing/authored_to_physics",
              "native_vertex_indexing/physics_to_authored_representative"}
    for item in slices:
        if item.get("method") != "hdf5_initial_slice_v1":
            raise ID24RuntimeError("runtime_initial_slice_method_invalid")
        for dataset in item["datasets"]:
            if dataset.get("selection") == "0:1":
                continue
            if dataset.get("selection") != "all" or (
                    dataset.get("source_shape") != [] and dataset.get("dataset") not in static):
                raise ID24RuntimeError("runtime_future_trajectory_slice_forbidden")
    if slices:
        from .manifest import verify_initial_slices

        verify_initial_slices(slices)
    root = simulator_root().resolve()
    sources = simulator_sources(binding["native_task_name"], root)
    return dict(
        schema="agentbench.id24.runtime-sources.v1", status="sources_verified",
        case_id=binding["case_id"], binding_sha256=binding["binding_sha256"],
        verified_files=len(binding["input_files"]), native_root=str(root), pipeline_root=None,
        simulator_sources=sources, simulator_sources_sha256=_digest(sources),
        implementation_sha256=runtime_implementation_sha256(),
    )


def _input(binding, name):
    """The episode directory's own ``name`` (runtime layers may carry more files of that name)."""
    directory = Path(binding["payload_directory"])
    rows = [row for row in binding["input_files"] if Path(row["path"]) == directory / name]
    if len(rows) != 1:
        raise ID24RuntimeError("roboexam_input_not_unique: " + name)
    path = Path(rows[0]["path"])
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != rows[0]["sha256"]:
        raise ID24RuntimeError("runtime_bound_file_changed: " + str(path))
    import json

    return path, json.loads(payload)


def launch_description(record: dict, binding: dict) -> dict:
    """The simulator, its config and the layout the seed manager will place (no simulation)."""
    task = record["task_name"]
    if task == CONVEYOR:
        # The conveyor episodes carry no layout.json: their objects are spawned on the belt by the recorder's
        # dynamic-scene program, which simulator/'s plain conveyor task does not have.
        raise ID24RuntimeError("roboexam_conveyor_restore_not_connected")
    directory = Path(binding["payload_directory"])
    layout_path, layout = _input(binding, "layout.json")
    _, scene_manifest = _input(binding, "scene_manifest.json")
    _, runtime = _input(binding, "runtime_resolved_config.json")
    manifest_task = scene_manifest.get("task_name", scene_manifest.get("task_id"))
    if manifest_task not in (None, task):
        raise ID24RuntimeError("roboexam_scene_manifest_task_mismatch")
    if any(layout.get(kind) for kind in ("Fluid",)) and task not in {"pour_liquid_into_cup", "hold_water_mug"}:
        raise ID24RuntimeError("roboexam_unexpected_fluid_layout")
    return dict(
        schema="agentbench.id24.roboexam-launch.v1", task_name=task, case_id=record["case_id"],
        native_root=str(simulator_root().resolve()), episode_directory=str(directory),
        source_layout_path=str(layout_path), source_runtime=runtime, physical_layout=deepcopy(layout),
        instruction=record["instruction"]["text"], scene_seed=record.get("scene_seed"),
        layout_id=record["layout_id"],
    )
