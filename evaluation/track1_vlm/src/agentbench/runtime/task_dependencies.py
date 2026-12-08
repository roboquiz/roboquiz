"""Bind scene-authored NPC assets without enabling a student policy.

Only imitation's exact native auxiliary-demo request is redirected. This module
never opens an episode HDF5, reads candidate expert actions, or rewrites a layout.
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
import hashlib
import json
from pathlib import Path

from ..storage import file_sha


class TaskDependencyError(ValueError):
    """Required native task asset is unavailable or bound to another scene."""


def _hashed_json(path: Path, expected_sha256: str) -> dict:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise TaskDependencyError(f"Dependency manifest checksum mismatch: {path.name}")
    result = json.loads(raw)
    if not isinstance(result, dict):
        raise TaskDependencyError("Dependency manifest must be an object")
    return result


def _official_eval_trajectory(values) -> dict:
    """RoboDojo eval scenes load their own demonstration natively; only check it."""
    directory = Path(values["directory"]).resolve(strict=True)
    assets = directory.parents[3]
    path = (
        assets
        / "Traj/RoboDojo/imitate_sorting_sequence"
        / str(values["eval_seed"])
        / f"{values['native_seed']}.pkl"
    )
    if not path.is_file():
        raise TaskDependencyError("Official eval demonstration is unavailable")
    return {
        "schema": "agentbench.native-task-dependencies.v1",
        "task_name": values["task_name"],
        "installed": False,
        "model_input_allowed": False,
        "selection_method": "native_official_eval_trajectory",
        "source_episode_id": values["source_episode_id"],
        "catalog_layout_id": values["layout_id"],
        "native_eval_seed": values["eval_seed"],
        "native_layout_id": values["native_seed"],
        "trajectory_path": str(path),
        "trajectory_sha256": file_sha(path),
        "student_actions_read": False,
        "scene_seed_or_layout_identity_modified": False,
    }


def resolve_task_dependencies(case) -> dict:
    """Return evaluator-only provenance from the selected catalog Case.directory.

    This performs no monkeypatch and never consults directory names or a seed
    guess. Callers may use it for a read-only dependency preflight.
    """
    values = asdict(case) if is_dataclass(case) else dict(case)
    task = values["task_name"]
    if values.get("source") == "robodojo_eval" and task == "imitate_sorting_sequence":
        return _official_eval_trajectory(values)
    if task != "imitate_sorting_sequence":
        return {
            "schema": "agentbench.native-task-dependencies.v1",
            "task_name": task,
            "installed": False,
            "model_input_allowed": False,
            "reason": "no_process_local_auxiliary_binding_required",
        }
    directory = Path(values["directory"]).resolve(strict=True)
    episode = _hashed_json(
        directory / "episode_manifest.json", values["manifest_sha256"]
    )
    if (
        episode.get("task_name") != task
        or episode.get("episode_id") != values["source_episode_id"]
        or episode.get("layout_sha256") != values["layout_sha256"]
        or episode.get("scene_seed") != values["scene_seed"]
    ):
        raise TaskDependencyError("Selected episode identity differs from catalog Case")
    layout_sha256 = file_sha(directory / "layout.json")
    if layout_sha256 != values["layout_sha256"]:
        raise TaskDependencyError("Selected layout checksum differs from catalog Case")
    artifact = episode["artifacts"]["scene_manifest"]
    scene_path = directory / "scene_manifest.json"
    scene = _hashed_json(scene_path, artifact["sha256"])
    if (
        scene.get("task_name") != task
        or scene.get("layout_sha256") != layout_sha256
        or scene.get("scene_seed") != values["scene_seed"]
    ):
        raise TaskDependencyError("Scene dependency metadata belongs to another layout")
    auxiliary = scene.get("auxiliary_demonstration")
    if not isinstance(auxiliary, dict):
        raise TaskDependencyError("Scene does not declare an auxiliary demonstration")
    for key in ("eval_seed_directory", "eval_layout_id"):
        value = auxiliary.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise TaskDependencyError("Auxiliary native asset identity is invalid")
    original_id = scene.get("official_layout", {}).get("index")
    if original_id != auxiliary["eval_layout_id"]:
        raise TaskDependencyError("Auxiliary trajectory and native layout IDs disagree")
    variation = scene.get("variation")
    if variation and variation.get("demonstration_objects_unchanged") is not True:
        raise TaskDependencyError("Variation does not preserve the demonstration scene")
    auxiliary_path = Path(auxiliary["path"])
    if not auxiliary_path.is_absolute() or not auxiliary_path.is_file():
        raise TaskDependencyError("Bound auxiliary demonstration file is unavailable")
    auxiliary_path = auxiliary_path.resolve(strict=True)
    if (
        auxiliary_path.suffix != ".pkl"
        or file_sha(auxiliary_path) != auxiliary["sha256"]
    ):
        raise TaskDependencyError("Bound auxiliary demonstration checksum mismatch")
    catalog_id = values["layout_id"]
    if (
        isinstance(catalog_id, bool)
        or not isinstance(catalog_id, int)
        or catalog_id < 0
    ):
        raise TaskDependencyError("Catalog layout ID is invalid")
    return {
        "schema": "agentbench.native-task-dependencies.v1",
        "task_name": task,
        "installed": False,
        "model_input_allowed": False,
        "source_episode_id": values["source_episode_id"],
        "catalog_layout_id": catalog_id,
        "runtime_scene_seed": values["scene_seed"],
        "source_layout_sha256": layout_sha256,
        "episode_manifest_sha256": values["manifest_sha256"],
        "scene_manifest_path": str(scene_path),
        "scene_manifest_sha256": artifact["sha256"],
        "native_auxiliary_eval_seed_directory": auxiliary["eval_seed_directory"],
        "native_auxiliary_eval_layout_id": auxiliary["eval_layout_id"],
        "auxiliary_path": str(auxiliary_path),
        "auxiliary_sha256": auxiliary["sha256"],
        "selection_method": "scene_manifest.auxiliary_demonstration",
        "student_actions_read": False,
        "episode_hdf5_read": False,
        "native_support_parser_and_queue_unchanged": True,
        "scene_seed_or_layout_identity_modified": False,
    }


def install_task_dependencies(task_module, case) -> dict:
    """Install an exact, process-local redirect in the imitation task module.

    Native ``load_support_arm_traj`` still parses support-arm joint states and
    applies its original ordering/queue/reward rules. All other pickle requests
    retain their original path and behavior; there is no global fallback.
    """
    receipt = resolve_task_dependencies(case)
    if (
        receipt["task_name"] != "imitate_sorting_sequence"
        or receipt.get("selection_method") == "native_official_eval_trajectory"
    ):
        return receipt
    if (
        getattr(task_module, "__name__", None)
        != ("task.RoboDojo.tasks.imitate_sorting_sequence")
        or getattr(task_module, "BENCHMARK", None) != "RoboDojo"
    ):
        raise TaskDependencyError(
            "Auxiliary redirect requires the native imitation module"
        )
    loader = getattr(task_module, "load_pkl", None)
    if not callable(loader):
        raise TaskDependencyError("Native imitation pickle loader is unavailable")
    previous = getattr(loader, "_agentbench_dependency_receipt", None)
    if previous is not None:
        if all(previous.get(k) == v for k, v in receipt.items() if k != "installed"):
            return dict(previous)
        raise TaskDependencyError("Task process is already bound to another episode")
    asset_root = Path(task_module.ASSETS_PATH).resolve(strict=True)
    requested = (
        asset_root
        / "Traj/RoboDojo/imitate_sorting_sequence"
        / str(receipt["native_auxiliary_eval_seed_directory"])
        / f"{receipt['catalog_layout_id']}.pkl"
    ).resolve()
    auxiliary = Path(receipt["auxiliary_path"])
    receipt = dict(
        receipt,
        installed=True,
        requested_native_path=str(requested),
        redirect_scope="imitation_module_exact_auxiliary_path_only",
    )

    def bound_load_pkl(path, *args, **kwargs):
        if Path(path).resolve() != requested:
            return loader(path, *args, **kwargs)
        if file_sha(auxiliary) != receipt["auxiliary_sha256"]:
            raise TaskDependencyError("Auxiliary demonstration changed after preflight")
        return loader(str(auxiliary), *args, **kwargs)

    bound_load_pkl._agentbench_dependency_receipt = dict(receipt)
    task_module.load_pkl = bound_load_pkl
    return receipt
