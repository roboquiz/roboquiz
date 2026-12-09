"""ID24 source admission and optional strict physical-audit contracts.

Normal launches verify frozen source/input bytes before live single-reset
initialization. A separate physical qualification remains an explicit audit
option. This module imports no simulator or scene-owner capture controller.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path


SCHEMA = "agentbench.id24.runtime-binding.v1"
NEW7 = frozenset({
    "clear_keyboard_then_close_laptop", "find_category_outlier",
    "hold_button_until_cue", "hold_water_mug", "mirror_pair_layout",
    "place_between_references", "set_button_colors",
})
REUSED17 = frozenset({
    "arrange_largest_number", "build_tower", "classify_objects_by_language",
    "cover_blocks", "fold_clothes", "hang_mugs", "imitate_sorting_sequence",
    "insert_key", "match_and_pick_from_conveyor", "pack_mixed_objects_into_box_v1",
    "play_stacking_toy", "pour_liquid_into_cup", "press_by_number", "push_T",
    "solve_equation", "stack_bowls", "store_tools_in_toolbox",
})
SPECIAL = {
    "fold_clothes": ("cloth", "source_bound_cloth_reset", [
        "cloth_native_reset_state.npz", "canonical_particle_state.npz",
        "initialization_handoff.json",
    ]),
    "imitate_sorting_sequence": ("demonstration", "native_auxiliary_demo_reset", []),
    "pour_liquid_into_cup": ("fluid", "source_bound_fluid_reset", [
        "canonical_fluid_start.json", "particle_affine_frame_binding.json",
    ]),
    "match_and_pick_from_conveyor": ("conveyor", "conveyor_state_backend", [
        "view.json", "delivery_case.json", "runtime_nonusd_inputs.json",
        "runtime_asset_bindings.json",
    ]),
    "pack_mixed_objects_into_box_v1": ("pack_small", "native_pack_small_reset", []),
}
QUALIFICATION_CHECKS = (
    "single_reset", "initial_state_matches", "robot_state_matches",
    "instruction_matches", "observation_contract_matches",
    "native_score_updates_online", "native_terminal_updates_online",
    "time_limit_bound", "policy_action_interface", "no_expert_actions",
    "no_future_trajectory_read", "private_truth_not_in_model_inputs",
    "dependency_closure_verified",
)


class ID24RuntimeError(ValueError):
    """An ID24 runtime has insufficient or mismatched execution evidence."""


def _digest(value):
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    ).encode()).hexdigest()


def runtime_implementation_sha256() -> str:
    """Portable hash of evaluator-side reset, capture and control machinery."""
    from ..compat import project_root

    from ..datapaths import contract

    root = project_root()
    paths = list((root / "src/agentbench/runtime").glob("*.py"))
    paths += [root / name for name in (
        "src/agentbench/id24/runtime.py", "src/agentbench/id24/instructions.py",
        "src/agentbench/id24/roboquiz.py",
        "src/agentbench/id24/execution_locks.py", "src/agentbench/sim/session.py",
        "src/agentbench/id24/asset_geometry.py",
        "src/agentbench/id24/qualification.py", "src/agentbench/id24/runtime_qualification.py",
        "src/agentbench/data/id24.instruction-normalization.v1.json",
        "vendor/gpt_as_policy/hybrid_rollout/robodojo/robodojo_server/session.py",
        "scripts/sim_runtime.sh",
    )]
    refs = {}
    for path in sorted(paths):
        with path.open("rb") as stream:
            refs[path.relative_to(root).as_posix()] = _stream_sha(stream)
    geometry = contract("id24.asset-geometry.v1.json")
    if geometry.is_file():
        with geometry.open("rb") as stream:
            refs["contracts/" + geometry.name] = _stream_sha(stream)
    return _digest(refs)


# Lock entries that describe the lock author's Python environment rather than case sources.
ENVIRONMENT_ROLES = frozenset({"simulator_python", "environment_metadata"})


def _file_ref(row, directory):
    if not isinstance(row, dict) or not isinstance(row.get("path"), str):
        raise ID24RuntimeError("runtime_file_reference_invalid")
    path = Path(row["path"])
    if not path.is_absolute():
        path = Path(directory) / path
    digest = row.get("sha256")
    if not isinstance(digest, str) or len(digest) != 64 or any(
        x not in "0123456789abcdef" for x in digest
    ):
        raise ID24RuntimeError("runtime_file_sha256_required")
    return {"path": str(path), "sha256": digest, "role": row.get("role")}


def resolve_runtime(case_record: dict) -> dict:
    """Resolve a frozen case to its honest runtime contract, without execution.

    Paths are not opened here, so the same inventory is usable on a laptop and
    on the simulator host. ``admit_verified_sources`` verifies source/input
    bytes for normal launches; ``verify_runtime`` additionally checks an
    explicitly supplied case-specific physical qualification.
    """
    if (case_record.get("runtime") or {}).get("family") == "roboquiz":
        from .roboquiz import resolve_binding

        return resolve_binding(case_record)
    task = case_record.get("task_name")
    if task not in NEW7 | REUSED17:
        raise ID24RuntimeError("unsupported_id24_task")
    case_id = case_record.get("case_id")
    directory = case_record.get("payload_directory") or case_record.get("source_directory")
    if not isinstance(case_id, str) or not case_id or not directory:
        raise ID24RuntimeError("runtime_case_identity_required")
    files = [_file_ref(row, directory) for row in case_record.get("files", [])]
    if len({row["path"] for row in files}) != len(files):
        raise ID24RuntimeError("runtime_file_reference_duplicate")
    family, adapter, additional = SPECIAL.get(task, (
        "native_rigid", "native_case_reset", [],
    ))
    required = ["episode_manifest.json", "runtime_resolved_config.json"]
    if task != "match_and_pick_from_conveyor":
        required.append("layout.json")
    required += additional
    checks = list(QUALIFICATION_CHECKS)
    if task in NEW7:
        family, adapter = "new7", "new7_measured_trial"
        required += ["task_initial_state.json", "bound_initial_state.json"]
        checks += ["measured_contact_provider", "settled_baseline_bound"]
    if task in {"fold_clothes", "pour_liquid_into_cup", "hold_water_mug"}:
        checks += ["particle_state_matches", "particle_coordinate_frame_bound"]
    if task == "imitate_sorting_sequence":
        checks += ["teacher_demo_bound", "teacher_history_visible"]
    if task == "match_and_pick_from_conveyor":
        checks += ["dynamic_spawn_clock_bound", "first_object_history_visible"]
    if task in {"cover_blocks", "play_stacking_toy", "press_by_number", "solve_equation"}:
        checks += ["case_program_bound"]
    if task in {"set_button_colors", "hold_button_until_cue"}:
        checks += ["button_visual_publication_bound"]
    if task == "hold_button_until_cue":
        checks += ["cue_clock_bound"]
    if task in {"hold_water_mug", "clear_keyboard_then_close_laptop"}:
        checks += ["complete_live_rule_window_bound"]
    runtime = case_record.get("runtime") or {}
    lock = runtime.get("execution_lock")
    if lock is not None and not isinstance(lock, dict):
        raise ID24RuntimeError("runtime_execution_lock_invalid")
    ood = str(case_id).startswith("unibench-ood24-v1/")
    if ood and family == "conveyor":
        # Delivered match OOD visual/behavior cases have no episode/delivery
        # manifests; neither is read by the conveyor lifecycle. Their bound
        # AgentBench view.json names the case's own layout and scene manifest.
        required = [n for n in required if n not in {"episode_manifest.json", "delivery_case.json"}
                    or any(Path(row["path"]).name == n for row in files)]
    missing = [name for name in required if not any(
        Path(row["path"]).name == name for row in files
    )]
    value = dict(
        schema=SCHEMA, case_id=case_id, task_name=task,
        family=family, adapter=adapter, payload_directory=str(directory),
        native_task_name=task, input_files=files,
        initial_state_slices=deepcopy(case_record.get("initial_state_slices", [])),
        instruction=deepcopy(case_record.get("instruction")),
        required_input_names=required, missing_input_names=missing,
        required_qualification_checks=checks,
        source_provenance=runtime, execution_lock=lock,
        ood24_condition=deepcopy((case_record.get("ood24") or {}).get("condition")) if ood else None,
        admission="requires_source_verification",
        score_source="env.get_score" if task in NEW7 else "native_reward_manager",
        score_identity=("source_bound_usd_affine" if task == "pour_liquid_into_cup"
                        else "scene_owner_native"),
        expert_actions_allowed=False, future_trajectory_read_allowed=False,
        reset_count=1,
    )
    if family == "fluid":
        value["initialization_contract"] = "owner_canonical_seed_zero_velocity_one_commit"
    value["binding_sha256"] = _digest(value)
    return value


def conveyor_view_dependencies(binding: dict) -> list[dict]:
    """Follow only the two input references pinned by the frozen conveyor view.

    The source owner stores layout/scene-manifest hashes inside view.json, not
    in the Python source lock. Verify that parent before using either child.
    This reads static initialization inputs, never recorded action rows.
    """
    if binding.get("task_name") != "match_and_pick_from_conveyor":
        return []
    views = [row for row in binding.get("input_files", [])
             if Path(row["path"]).name == "view.json"]
    if len(views) != 1:
        raise ID24RuntimeError("conveyor_view_input_not_unique")
    view = _file_ref(views[0], binding.get("payload_directory", ""))
    path = Path(view["path"])
    if not path.is_file():
        raise ID24RuntimeError("conveyor_view_bound_input_changed")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != view["sha256"]:
        raise ID24RuntimeError("conveyor_view_bound_input_changed")
    document = json.loads(payload)
    refs = []
    for name in ("layout", "scene_manifest"):
        row = document.get(name)
        if (not isinstance(row, dict) or not isinstance(row.get("path"), str)
                or not Path(row["path"]).is_absolute()
                or Path(row["path"]).name != name + ".json"):
            raise ID24RuntimeError("conveyor_view_dependency_reference_invalid: " + name)
        ref = _file_ref(row, path.parent)
        ref["role"] = "conveyor_view_" + name
        ref["source_view"] = view
        refs.append(ref)
    return refs


def verify_runtime_sources(binding: dict) -> dict:
    """Verify the closed source/input lock before zero-model qualification.

    ``execution_lock`` must be made from the scene's production source binding,
    never from whatever revision happens to be checked out when a model runs.
    ``source_files`` lists both native and pipeline Python/config dependencies.
    The simulator interpreter and its environment files recorded in a lock describe the machine the lock was
    made on; they are the user's installation (``sim_python`` of the machine file) and are not verified.
    """
    if binding.get("family") == "roboquiz":
        from .roboquiz import verify_sources

        return verify_sources(binding)
    if binding.get("schema") != SCHEMA:
        raise ID24RuntimeError("runtime_binding_schema_invalid")
    content = {k: v for k, v in binding.items() if k != "binding_sha256"}
    if _digest(content) != binding.get("binding_sha256"):
        raise ID24RuntimeError("runtime_binding_changed")
    if binding.get("missing_input_names"):
        raise ID24RuntimeError("runtime_initial_state_inputs_missing: " + ", ".join(
            binding["missing_input_names"]))
    lock = binding.get("execution_lock")
    if not lock or lock.get("schema") != "agentbench.id24.execution-lock.v1":
        raise ID24RuntimeError("runtime_source_lock_missing")
    if lock.get("task_name") != binding["task_name"]:
        raise ID24RuntimeError("runtime_source_lock_task_mismatch")
    native_root, pipeline_root = lock.get("native_root"), lock.get("pipeline_root")
    if not native_root or not pipeline_root or not lock.get("source_files"):
        raise ID24RuntimeError("runtime_source_dependencies_unbound")
    from ..runtime.id24_source_overlay import validate_pipeline_overlays

    overlays = validate_pipeline_overlays(binding, verify_files=True)
    refs = list(binding["input_files"])
    conveyor_inputs = conveyor_view_dependencies(binding)
    refs.extend(conveyor_inputs)
    source_refs = [_file_ref(row, pipeline_root) for row in lock["source_files"]
                   if row.get("role") not in ENVIRONMENT_ROLES]
    refs.extend(source_refs)
    required_source = Path(native_root) / "task/RoboDojo/tasks" / (
        binding["native_task_name"] + ".py")
    if str(required_source) not in {row["path"] for row in source_refs}:
        raise ID24RuntimeError("runtime_native_task_source_unbound")
    original_task = binding["source_provenance"].get("task_source")
    if original_task and not any(
        row["path"] == str(required_source) and row["sha256"] == original_task["sha256"]
        for row in source_refs
    ):
        raise ID24RuntimeError("runtime_native_task_changed_from_case_source")
    for ref in refs:
        path = Path(ref["path"])
        if not path.is_file():
            raise ID24RuntimeError("runtime_bound_file_missing: " + str(path))
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(
                hashlib, "file_digest") else _stream_sha(stream)
        if digest != ref["sha256"]:
            raise ID24RuntimeError("runtime_bound_file_changed: " + str(path))
    slices = binding.get("initial_state_slices", [])
    static_arrays = {
        "bbox", "native_vertex_indexing/authored_to_physics",
        "native_vertex_indexing/physics_to_authored_representative",
    }
    for item in slices:
        if item.get("method") != "hdf5_initial_slice_v1":
            raise ID24RuntimeError("runtime_initial_slice_method_invalid")
        for dataset in item["datasets"]:
            if dataset.get("selection") == "0:1":
                continue
            if dataset.get("selection") != "all" or (
                dataset.get("source_shape") != []
                and dataset.get("dataset") not in static_arrays
            ):
                raise ID24RuntimeError("runtime_future_trajectory_slice_forbidden")
    if slices:
        from .manifest import verify_initial_slices
        verify_initial_slices(slices)
    receipt = dict(
        schema="agentbench.id24.runtime-sources.v1", status="sources_verified",
        case_id=binding["case_id"], binding_sha256=binding["binding_sha256"],
        verified_files=len(refs), native_root=native_root, pipeline_root=pipeline_root,
        implementation_sha256=runtime_implementation_sha256(),
    )
    if "initialization_contract" in binding:
        receipt["initialization_contract"] = binding["initialization_contract"]
    if overlays:
        receipt["pipeline_module_overlays_sha256"] = _digest(overlays)
    if conveyor_inputs:
        receipt["conveyor_view_dependencies"] = conveyor_inputs
        receipt["verified_conveyor_view_dependencies"] = len(conveyor_inputs)
    return receipt


def admit_verified_sources(binding: dict) -> dict:
    """Admit the established policy lifecycle without claiming physical checks.

    Source verification does not replace the live initialization checks. The
    simulator repeats this verification before owner imports and still performs
    the same measured single-reset restoration before initial VQA/control.
    """
    receipt = verify_runtime_sources(binding)
    return dict(
        receipt, schema="agentbench.id24.runtime-admission.v1", status="admitted",
        admission_basis="verified_sources", physical_qualification_required=False,
        sources_receipt_sha256=_digest(receipt),
    )


def verify_runtime(binding: dict, qualification: dict | None = None) -> dict:
    """Optional strict admission, including the exact physical qualification."""
    receipt = verify_runtime_sources(binding)
    if not isinstance(qualification, dict):
        raise ID24RuntimeError("runtime_physical_qualification_missing")
    if (
        qualification.get("schema") != "agentbench.id24.runtime-qualification.v1"
        or qualification.get("case_id") != binding["case_id"]
        or qualification.get("binding_sha256") != binding["binding_sha256"]
        or qualification.get("status") != "passed"
        or qualification.get("physical_reset_count") != 1
        or qualification.get("expert_action_count") != 0
        or qualification.get("model_call_count") != 0
    ):
        raise ID24RuntimeError("runtime_physical_qualification_mismatch")
    checks = qualification.get("checks", {})
    if any(checks.get(key) is not True for key in binding["required_qualification_checks"]):
        raise ID24RuntimeError("runtime_physical_qualification_checks_incomplete")
    if qualification.get("implementation_sha256") != receipt["implementation_sha256"]:
        raise ID24RuntimeError("runtime_physical_qualification_implementation_changed")
    if binding.get("initialization_contract") is not None and qualification.get(
        "initialization_contract") != binding["initialization_contract"]:
        raise ID24RuntimeError("runtime_physical_initialization_contract_mismatch")
    return dict(
        receipt, schema="agentbench.id24.runtime-admission.v1", status="admitted",
        admission_basis="physical_qualification", physical_qualification_required=True,
        qualification_sha256=_digest(qualification), sources_receipt_sha256=_digest(receipt),
    )


def _stream_sha(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()
