"""Source-bound, pre-policy hooks for ID24 cloth, fluid, imitation and Pack.

These hooks operate on an already constructed, single-reset native environment.
They do not create a simulator, import expert capture entrypoints, or execute a
learner trajectory. Policy use requires the source-bound admission receipt;
separately issued physical qualification is an optional strict audit mode.
"""

from __future__ import annotations

import re

from copy import deepcopy
import hashlib
import importlib
import inspect
import json
import math
from pathlib import Path

from ..id24.manifest import _array_digest, verify_initial_slices
from ..id24.runtime import ID24RuntimeError


SPECIAL_TASKS = frozenset({
    "fold_clothes", "imitate_sorting_sequence", "pour_liquid_into_cup",
    "pack_mixed_objects_into_box_v1",
})


def _sha(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _bound_file(record, name):
    refs = [r for r in record["files"] if Path(r["path"]).name == name]
    if len(refs) != 1 or _sha(refs[0]["path"]) != refs[0]["sha256"]:
        raise ID24RuntimeError("special_input_missing_ambiguous_or_changed: " + name)
    return Path(refs[0]["path"])


def _json(record, name):
    return json.loads(_bound_file(record, name).read_text())


def _source_refs(record, binding):
    lock = binding.get("execution_lock") or {}
    redirects = {}
    if lock.get("pipeline_module_overlays"):
        from .id24_source_overlay import locked_pipeline_module_source
        redirects = {str(Path(row["original_path"]).resolve()): locked_pipeline_module_source(binding, row["module"])
                     for row in lock["pipeline_module_overlays"]}
    refs = list(record["runtime"].get("source_files", []))
    refs += list(lock.get("source_files", []))
    source = record["runtime"].get("task_source")
    if source:
        refs.append(source)
    result = {}
    for ref in refs:
        path = str(Path(ref["path"]).resolve())
        if path in redirects:
            ref = redirects[path]
            path = str(Path(ref["path"]).resolve())
        if path in result and result[path] != ref["sha256"]:
            raise ID24RuntimeError("special_conflicting_source_binding")
        result[path] = ref["sha256"]
    return result


def _verify_module(module, record, binding):
    path = Path(inspect.getsourcefile(module)).resolve(strict=True)
    if _source_refs(record, binding).get(str(path)) != _sha(path):
        raise ID24RuntimeError("special_imported_source_not_locked: " + str(path))
    return module


def _owned(record, binding, name):
    # Check the intended file before importing; the launcher chooses one frozen
    # pipeline in this process. Reject an already imported different tree.
    module = "robodojo_data_generation." + name
    overlays = (binding.get("execution_lock") or {}).get("pipeline_module_overlays", [])
    if any(row["module"] == module for row in overlays):
        from .id24_source_overlay import locked_pipeline_module_source
        intended = locked_pipeline_module_source(binding, module)
        refs = [(intended["path"], intended["sha256"])]
    else:
        suffix = "/src/robodojo_data_generation/" + name.replace(".", "/") + ".py"
        refs = [(p, h) for p, h in _source_refs(record, binding).items() if p.endswith(suffix)]
    if len(refs) != 1 or _sha(refs[0][0]) != refs[0][1]:
        raise ID24RuntimeError("special_owner_source_missing_ambiguous_or_changed: " + name)
    return _verify_module(importlib.import_module(module), record, binding)


def _receipt(record, binding, receipt, purpose):
    statuses = {"admitted"} if purpose == "policy" else {"sources_verified", "admitted"}
    if purpose not in {"policy", "zero_model_qualification"} or (
        record.get("task_name") not in SPECIAL_TASKS
        or record.get("case_id") != binding.get("case_id")
        or record.get("task_name") != binding.get("task_name")
        or receipt.get("status") not in statuses
        or receipt.get("case_id") != record.get("case_id")
        or not binding.get("binding_sha256")
        or receipt.get("binding_sha256") != binding.get("binding_sha256")
    ):
        raise ID24RuntimeError("special_runtime_receipt_required")


def _prepare(env, record, binding, receipt, preparation, purpose):
    _receipt(record, binding, receipt, purpose)
    if getattr(env, "_agentbench_id24_special_prepared", None) is not None:
        raise ID24RuntimeError("special_preparation_cannot_repeat")
    if (
        preparation.get("case_id") != record["case_id"]
        or preparation.get("physical_reset_count") != 1
        or preparation.get("policy_action_count") != 0
        or preparation.get("expert_action_count") != 0
        or preparation.get("future_trajectory_read") is not False
        or preparation.get("initialization_complete") is not True
    ):
        raise ID24RuntimeError("special_single_reset_preparation_required")
    # Mark before native mutation. A failed attempt must not silently reset and
    # retry against the same case or consume additional candidate starts.
    env._agentbench_id24_special_prepared = record["case_id"]


def _report(record, binding, purpose, **kwargs):
    return dict(
        schema="agentbench.id24.special-prepared.v1", case_id=record["case_id"],
        task_name=record["task_name"], binding_sha256=binding["binding_sha256"],
        purpose=purpose, model_execution_allowed=purpose == "policy",
        physical_resets_added=0, expert_actions_added=0, policy_actions_added=0,
        **kwargs,
    )


def _initial_arrays(record, filename, names):
    """Read named measured arrays at index zero, with their frozen slice hashes."""
    import h5py
    rows = [r for r in record.get("initial_state_slices", [])
            if Path(r["path"]).name == filename]
    if len(rows) != 1:
        raise ID24RuntimeError("special_initial_slice_source_ambiguous")
    row = deepcopy(rows[0])
    row["datasets"] = [d for d in row["datasets"] if d["dataset"] in names]
    if {d["dataset"] for d in row["datasets"]} != set(names) or any(
        d["selection"] != "0:1" for d in row["datasets"]
    ):
        raise ID24RuntimeError("special_initial_slice_not_frame_zero")
    verify_initial_slices([row])
    result = {}
    with h5py.File(row["path"], "r") as handle:
        for item in row["datasets"]:
            value = handle[item["dataset"]][0:1]
            if _array_digest(value) != item["sha256"]:
                raise ID24RuntimeError("special_initial_slice_changed")
            result[item["dataset"]] = value[0]
    return result


def read_fold_initial_state(record: dict) -> dict:
    """Extract physical frame zero; never transfer saved reward/history flags."""
    import numpy as np
    if record.get("task_name") != "fold_clothes":
        raise ID24RuntimeError("not_fold_case")
    with np.load(_bound_file(record, "canonical_particle_state.npz"), allow_pickle=False) as data:
        if str(data["schema_version"]) != "benchmark2027.fold_native_state_source.v1":
            raise ID24RuntimeError("fold_initial_state_schema_invalid")
        state = json.loads(str(data["snapshot_json"]))
        identity = json.loads(str(data["identity_json"]))
        if (identity.get("task_name") != record["task_name"]
                or identity.get("scene_seed") != record["scene_seed"]
                or identity.get("layout_sha256") != record["layout_sha256"]):
            raise ID24RuntimeError("fold_initial_state_case_identity_mismatch")
        arrays = _initial_arrays(record, "cloth_observations.hdf5", (
            "positions_world", "velocities_world", "root_pose_world"))
        for name in ("positions_world", "velocities_world"):
            value = np.asarray(state[name], dtype=np.float32)
            if (not np.array_equal(data[name], value)
                    or not np.array_equal(arrays[name], value)
                    or value.ndim != 2 or value.shape[1] != 3
                    or not np.isfinite(value).all()):
                raise ID24RuntimeError("fold_canonical_state_is_not_measured_frame_zero")
        if not np.allclose(arrays["root_pose_world"], state["root_pose_world"], rtol=0, atol=1e-7):
            raise ID24RuntimeError("fold_canonical_root_is_not_measured_frame_zero")
    physical_keys = {
        "schema_version", "label", "positions_world", "velocities_world",
        "root_pose_world", "root_scale", "env_origin", "topology_sha256",
        "parameter_sha256", "functional_vertex_ids", "authored_functional_vertex_ids",
        "native_vertex_indexing", "native_vertex_indexing_provenance",
    }
    return {key: deepcopy(state[key]) for key in physical_keys if key in state}


def _verify_fold_indexing(live: dict, saved: dict, owner) -> dict:
    """Compare exact native indexing, allowing only its JSON list encoding.

    The owner keeps the two static index arrays as tuples in live snapshots;
    checkpoint JSON encodes those same arrays as lists. Validate both through
    the locked native implementation before comparing every field and index.
    This never derives, sorts, or applies a particle permutation.
    """
    values = []
    for record in (live, saved):
        if not isinstance(record, dict):
            raise ID24RuntimeError("fold_native_vertex_indexing_record_missing")
        try:
            owner.indexing_from_record(record)
        except (KeyError, TypeError, ValueError) as exc:
            raise ID24RuntimeError("fold_native_vertex_indexing_record_invalid") from exc
        normalized = dict(record)
        for name in ("authored_to_physics", "physics_to_authored_representative"):
            if name in normalized:
                if not isinstance(normalized[name], (list, tuple)):
                    raise ID24RuntimeError("fold_native_vertex_indexing_sequence_invalid: " + name)
                normalized[name] = list(normalized[name])
        values.append(normalized)
    if values[0] != values[1]:
        raise ID24RuntimeError("fold_live_particle_identity_mismatch: native_vertex_indexing")
    return {**{name: saved[name] for name in (
        "schema_version", "mode", "sha256", "authored_vertex_count", "physics_particle_count")},
        "native_records_validated": 2, "all_index_values_and_fields_equal": True,
        "sequence_encoding_normalized": "tuple_or_json_list", "particle_order_changed": False}


def prepare_fold_trial(env, record: dict, *, binding: dict, admission: dict,
                       preparation: dict, purpose="policy") -> dict:
    """Restore native particle buffers and install owner-authored fold order.

    The caller establishes the native reward baseline only after this function,
    and invokes ``adapter.start()`` before the first published observation.
    """
    import numpy as np
    _receipt(record, binding, admission, purpose)
    state = read_fold_initial_state(record)
    rules = _owned(record, binding, "fold_program_rules")
    adapter_type = _owned(record, binding, "fold_cloth_state").ClothStateAdapter
    indexing_owner = _owned(record, binding, "fold_native_vertex_indexing")
    program = _json(record, "fold_program_runtime.json")["binding"]
    task_source = record["runtime"]["task_source"]
    from ..id24.instructions import scene_bound_instruction
    if (program["instruction"] != scene_bound_instruction(record)
            or program["native_task_sha256"] != task_source["sha256"]
            or Path(program["native_task_path"]).resolve() != Path(task_source["path"]).resolve()):
        raise ID24RuntimeError("fold_program_identity_mismatch")
    _prepare(env, record, binding, admission, preparation, purpose)
    adapter = adapter_type(env)
    live = adapter.snapshot(env)
    for name in ("topology_sha256", "parameter_sha256", "functional_vertex_ids",
                 "authored_functional_vertex_ids"):
        if live.get(name) != state.get(name):
            raise ID24RuntimeError("fold_live_particle_identity_mismatch: " + name)
    indexing_identity = _verify_fold_indexing(
        live.get("native_vertex_indexing"), state.get("native_vertex_indexing"), indexing_owner)
    for name in ("root_scale", "env_origin"):
        if not np.allclose(live[name], state[name], rtol=0, atol=1e-7):
            raise ID24RuntimeError("fold_live_frame_mismatch: " + name)
    adapter.initial = deepcopy(state)
    adapter.task_reset(env)
    rules.install_after_initialization(env, adapter, program["program"], task_source["path"])
    env._agentbench_id24_cloth_adapter = adapter
    return _report(record, binding, purpose,
                   restore=deepcopy(adapter.last_restore_report), program=program["program"],
                   native_vertex_indexing_identity=indexing_identity,
                   history_restored=False, physics_commit_steps_added=0,
                   complete_simulator_snapshot=False,
                   reward_baseline_required=True, adapter_start_required=True)


def read_pour_initial_state(record: dict) -> dict:
    """Read the owner's canonical seed and measured frame zero separately.

    The delivery contains no particle velocity at recorded frame zero. The
    canonical seed has an explicit native zero-velocity initialization rule;
    it must not be advertised as restoring the historical hidden fluid state.
    """
    import numpy as np
    if record.get("task_name") != "pour_liquid_into_cup":
        raise ID24RuntimeError("not_pour_case")
    seed = _json(record, "canonical_fluid_start.json")["seed"]
    frame = _json(record, "particle_affine_frame_binding.json")
    arrays = _initial_arrays(record, "raw_fluid_250Hz.hdf5", (
        "particle_positions_local_m", "particle_local_to_env", "particles_env_m"))
    positions = np.asarray(seed["positions_local_m"], dtype=np.float32)
    matrix = np.asarray(frame["initial_local_to_env"], dtype=float)
    if (seed.get("version") != "pour_liquid_into_cup.canonical_fluid.v1"
            or frame.get("version") != "pour_liquid_into_cup.USD_particle_affine.v1"
            or type(seed.get("particle_count")) is not int or seed["particle_count"] <= 0
            or positions.shape != (seed["particle_count"], 3)
            or not np.isfinite(positions).all() or matrix.shape != (4, 4)
            or not np.isfinite(matrix).all()
            or not np.allclose(matrix[:, 3], [0, 0, 0, 1], rtol=0, atol=1e-12)
            or not np.allclose(arrays["particle_local_to_env"], matrix, rtol=0, atol=1e-7)
            or arrays["particle_positions_local_m"].shape != positions.shape):
        raise ID24RuntimeError("pour_canonical_or_affine_binding_invalid")
    for name, shape in (("transform_position", (3,)), ("transform_rotation", (4,))):
        value = np.asarray(seed[name], dtype=float)
        if value.shape != shape or not np.isfinite(value).all():
            raise ID24RuntimeError("pour_seed_transform_invalid")
    expected_world = arrays["particle_positions_local_m"].astype(float) @ matrix[:3, :3] + matrix[3, :3]
    if not np.allclose(expected_world, arrays["particles_env_m"], rtol=0, atol=1e-7):
        raise ID24RuntimeError("pour_recorded_affine_frame_inconsistent")
    return dict(seed=seed, affine=frame, measured_first_positions_local=arrays["particle_positions_local_m"].tolist(),
                recorded_frame_zero_velocities_available=False,
                seed_vs_recorded_frame_zero_max_abs_m=float(np.max(np.abs(
                    positions - arrays["particle_positions_local_m"]))),
                initialization_contract="owner_canonical_seed_zero_velocity_one_commit")


def prepare_pour_trial(env, record: dict, *, binding: dict, admission: dict,
                       preparation: dict, purpose="policy", initialization_contract=None) -> dict:
    """Run the real source-bound canonical-fluid initializer once.

    A caller must explicitly choose the canonical seed contract. Proximity after
    its commit is diagnostic; valid moving particles do not block initialization.
    Exact recorded frame-zero dynamics remain unavailable.
    """
    import numpy as np
    _receipt(record, binding, admission, purpose)
    state = read_pour_initial_state(record)
    if initialization_contract != state["initialization_contract"]:
        raise ID24RuntimeError("pour_recorded_frame_zero_velocity_unavailable_choose_canonical_contract")
    if purpose == "policy" and admission.get("initialization_contract") != initialization_contract:
        raise ID24RuntimeError("pour_canonical_contract_not_bound_to_admission")
    fluids = _owned(record, binding, "pour_single_fluid")
    oracle = _owned(record, binding, "pour_single_oracle")

    def same_particle_prim(live_path, recorded_path):
        # OOD behavior recordings spawned extra prims first, so only the
        # trailing instance ordinal of the same fluid prim may differ.
        if live_path == recorded_path:
            return True
        strip = lambda path: re.sub(r"_\d+/particles$", "/particles", path)
        recorded_view = record.get("ood24") is not None or record.get("rec24") is not None
        return recorded_view and strip(live_path) == strip(recorded_path)

    def check_frame():
        live = oracle.particle_frame(env)
        if (not same_particle_prim(live["prim_path"], state["affine"]["prim_path"]) or not np.allclose(
                live["local_to_env"], state["affine"]["initial_local_to_env"], rtol=0, atol=1e-7)):
            raise ID24RuntimeError("pour_live_affine_frame_mismatch")
        return live

    check_frame()
    _prepare(env, record, binding, admission, preparation, purpose)
    from .id24_fluid import canonical_fluid_once
    restored, verification, diagnostic = canonical_fluid_once(
        fluids.canonical_fluid_start, env, state["seed"])
    seed_matches = (
        restored.get("version") == state["seed"]["version"]
        and restored.get("particle_count") == state["seed"]["particle_count"]
        and np.array_equal(np.asarray(restored["positions_local_m"], dtype=np.float32),
                           np.asarray(state["seed"]["positions_local_m"], dtype=np.float32))
        and all(np.allclose(restored[name], state["seed"][name], rtol=0, atol=1e-7)
                for name in ("transform_position", "transform_rotation")))
    if (not seed_matches or verification.get("unrecorded_commit_steps") != 1
            or verification.get("passed") is not diagnostic["native_initializer_returned"]):
        raise ID24RuntimeError("pour_native_canonical_readback_failed")
    live = check_frame()
    positions = np.asarray(live["positions_local"], dtype=float)
    if positions.shape != (state["seed"]["particle_count"], 3) or not np.isfinite(positions).all():
        raise ID24RuntimeError("pour_live_particle_count_or_state_invalid")
    return _report(record, binding, purpose, initialization_contract=initialization_contract,
                   verification=verification, physics_commit_steps_added=1,
                   initialization_available=True, particle_proximity_is_diagnostic=True,
                   native_initialization_diagnostic=diagnostic,
                   recorded_frame_zero_dynamics_restored=False,
                   frame_zero_velocity_available=False,
                   reward_baseline_required=True,
                   particle_frame=state["affine"]["version"])


def read_imitation_teacher_binding(record: dict) -> dict:
    """Return a frozen public teacher reference, never the learner's actions."""
    if record.get("task_name") != "imitate_sorting_sequence":
        raise ID24RuntimeError("not_imitation_case")
    scene = _json(record, "scene_manifest.json")
    aux = scene["auxiliary_demonstration"]
    refs = [r for r in record["files"] if r.get("role") == "public_demonstration"]
    if (len(refs) != 1 or scene["scene_seed"] != record["scene_seed"]
            or Path(refs[0]["path"]).resolve() != Path(aux["path"]).resolve()
            or refs[0]["sha256"] != aux["sha256"]
            or _sha(aux["path"]) != aux["sha256"]):
        raise ID24RuntimeError("imitation_public_teacher_binding_invalid")
    return {key: deepcopy(aux[key]) for key in (
        "path", "sha256", "eval_seed_directory", "eval_layout_id", "control_count", "physics_tick_hz")}


def bind_imitation_teacher(env, task_module, record: dict, *, binding: dict,
                           admission: dict, preparation: dict, purpose="policy") -> dict:
    """Bind the native teacher loader to this case's actual public auxiliary PKL.

    Install before native ``run_reward`` (which loads the teacher). The native
    support-arm queue and its rendered history remain part of the live task;
    target labels/order are not copied into any model-facing result.
    """
    _receipt(record, binding, admission, purpose)
    _verify_module(task_module, record, binding)
    aux = read_imitation_teacher_binding(record)
    if (getattr(env, "num_envs", None) != 1 or env.get_env_seed(0) != record["scene_seed"]
            or env.eval_seed != aux["eval_seed_directory"]
            or getattr(task_module, "BENCHMARK", None) != "RoboDojo"
            or getattr(task_module, "_agentbench_id24_teacher", None) is not None):
        raise ID24RuntimeError("imitation_native_seed_or_loader_identity_mismatch")
    requested = (Path(task_module.ASSETS_PATH) / "Traj" / "RoboDojo" /
                 "imitate_sorting_sequence" / str(env.eval_seed) / (str(record["scene_seed"]) + ".pkl")).resolve()
    original = task_module.load_pkl
    if not callable(original):
        raise ID24RuntimeError("imitation_native_pickle_loader_missing")
    _prepare(env, record, binding, admission, preparation, purpose)

    def load(path, *args, **kwargs):
        if Path(path).resolve() == requested:
            if _sha(aux["path"]) != aux["sha256"]:
                raise ID24RuntimeError("imitation_public_teacher_changed_before_load")
            return original(aux["path"], *args, **kwargs)
        return original(path, *args, **kwargs)

    task_module.load_pkl = load
    task_module._agentbench_id24_teacher = record["case_id"]
    env._agentbench_id24_teacher = deepcopy(aux)
    return _report(record, binding, purpose, public_teacher_sha256=aux["sha256"],
                   teacher_control_count=aux["control_count"], physics_tick_hz=aux["physics_tick_hz"],
                   learner_actions_read=False, native_reward_registration_required=True,
                   native_teacher_queue_required=True, live_public_teacher_history_required=True)


def start_imitation_teacher(env) -> dict:
    """Start only the native public teacher queue after its native registration."""
    aux = getattr(env, "_agentbench_id24_teacher", None)
    if not aux or getattr(env, "_agentbench_id24_teacher_started", False):
        raise ID24RuntimeError("imitation_teacher_not_bound_or_already_started")
    if (env.query_support_times[0] != 0 or len(env.support_arm_action[0]) != 0
            or len(env.traj["arm"][0]["position"]) != aux["control_count"]
            or len(env.traj["eef"][0]["position"]) != aux["control_count"]):
        raise ID24RuntimeError("imitation_native_teacher_trajectory_inconsistent")
    env._agentbench_id24_teacher_started = True
    env.query_support_arm_traj(0)
    if env.query_support_times[0] != 1 or not env.support_arm_action[0]:
        raise ID24RuntimeError("imitation_native_teacher_queue_not_started")
    return dict(public_teacher_sha256=aux["sha256"], native_queue_started=True,
                learner_policy_actions_added=0, public_observation_history_complete=False)


def configure_pack_task(task_config: dict, record: dict, *, binding: dict,
                        source_receipt: dict) -> dict:
    """Configure native roles before construction using the frozen owner domain."""
    _receipt(record, binding, source_receipt, "zero_model_qualification")
    if record["task_name"] != "pack_mixed_objects_into_box_v1":
        raise ID24RuntimeError("not_pack_small_case")
    owner = _owned(record, binding, "pack_mixed_asset_domains")
    scene = _json(record, "scene_manifest.json")
    case = _json(record, "CASE.json")
    from ..id24.instructions import scene_bound_instruction
    split = ("REC" if record.get("rec24") is not None
             else "ID" if record.get("ood24") is None else record["ood24"]["slot"][0])
    # A semantic recording's CASE.json carries its own paraphrase, which is the
    # evaluation24 view; its episode-level raw text keeps the native wording.
    expected = record["instruction"]["text"] if split == "S" else scene_bound_instruction(record)
    if (case["program"] != scene["program"] or case["instruction"] != expected
            or case["asset_domain_id"] != scene["asset_domain_id"] or case.get("split") != split):
        raise ID24RuntimeError("pack_case_program_or_domain_mismatch")
    domain = owner.for_scene(scene)
    result = owner.configure_native_roles(deepcopy(task_config), domain["spec"])
    # The owner's evaluation runtime withholds B packing sequences unless the
    # evaluation explicitly allows them; an OOD24 behavior case is exactly that.
    result.update(program=scene["program"], evaluation_allow_B=split == "B")
    return result


def prepare_pack_trial(env, executor, task_module, record: dict, *, binding: dict,
                       admission: dict, preparation: dict, geometry_output: Path,
                       purpose="policy") -> dict:
    """Bind SmallReward to current SDK hulls using the owner's guarded reader.

    The reader may render for SDK queries but does not step physics, plan or
    control. Its new report is written to the caller's private run directory.
    Saved expert geometry reports are never accepted as current measurements.
    """
    _receipt(record, binding, admission, purpose)
    _verify_module(task_module, record, binding)
    owner = _owned(record, binding, "pack_mixed_asset_domains")
    geometry = _owned(record, binding, "pack_mixed_native_geometry")
    definition = _owned(record, binding, "pack_mixed_definition")
    scene = _json(record, "scene_manifest.json")
    assets = _json(record, "semantic_assets.json")
    domain = owner.for_scene(scene)
    reward = env.reward_manager
    behavior = (record.get("ood24") or {}).get("slot", "")[:1] == "B"
    if (type(reward) is not task_module.SmallReward or executor.env is not env
            or reward.tick != 0 or reward.order.events
            or getattr(reward, "allow_B", not behavior) is not behavior
            or env.small_domain != domain["domain"]
            or env.small_program != scene["program"]):
        raise ID24RuntimeError("pack_small_native_reward_identity_or_baseline_mismatch")
    destination = Path(geometry_output).resolve()
    source_root = Path(record["source_directory"]).resolve()
    if destination.exists() or destination.is_relative_to(source_root) or not destination.parent.is_dir():
        raise ID24RuntimeError("pack_geometry_output_must_be_new_private_run_file")
    _prepare(env, record, binding, admission, preparation, purpose)
    # Actual source-bound SDK reader checks all-scene invariance and emits its
    # own current report; neither an expert controller nor a replay is invoked.
    model, report = geometry.collect_models(executor, assets, {"sources": []}, destination, definition.ITEMS)
    if (report.get("passed") is not True or report.get("overall_invariance", {}).get("passed") is not True
            or model.get("native_representation_validated") is not True):
        raise ID24RuntimeError("pack_live_sdk_geometry_not_verified")
    poses = {label: definition.pose_from_env(env, label) for label in (*definition.ITEMS, "box")}
    bound = owner.bind_sdk_definition(domain["spec"], report, assets, poses)
    reward.bind_definition(bound)
    return _report(record, binding, purpose, native_score_kind="native_partial", program=scene["program"],
                   asset_domain_id=domain["domain"], geometry_report_path=str(destination),
                   geometry_report_sha256=_sha(destination), physics_commit_steps_added=0,
                   native_score_levels=[0, 25, 50, 75, 100], partial_score_is_success=False)


def read_pack_outcome(env) -> dict:
    """Preserve native partial progress and terminal success as separate values."""
    if getattr(env, "_agentbench_id24_special_prepared", None) is None:
        raise ID24RuntimeError("pack_trial_not_prepared")
    manager = env.reward_manager
    score = float(manager.get_score()[0])
    reward = float(manager.get_reward(final_check=True)[0])
    if not math.isfinite(score) or score not in (0, 25, 50, 75, 100) or reward not in (0, 1):
        raise ID24RuntimeError("pack_native_outcome_invalid")
    return dict(success=reward == 1, process_score=score, native_score=score,
                native_reward=reward, score_kind="native_partial", partial_score_is_success=False)
