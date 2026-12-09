from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from agentbench.id24.manifest import _array_digest
from agentbench.id24.runtime import ID24RuntimeError
from agentbench.runtime import id24_special as special
from agentbench import datapaths


def bind_file(record, path, role="initialization"):
    record["files"].append(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(), role=role))


def write_json(record, tmp_path, name, value, role="initialization"):
    path = tmp_path / name
    path.write_text(json.dumps(value))
    bind_file(record, path, role)
    return path


def base(task):
    record = dict(task_name=task, case_id=f"unibench-id24-v1/{task}/ID1", files=[],
                  runtime={"source_files": []}, scene_seed=19, layout_sha256="layout", instruction={"text": "Do it."})
    binding = dict(task_name=task, case_id=record["case_id"], binding_sha256="binding")
    receipt = dict(status="sources_verified", case_id=record["case_id"], binding_sha256="binding")
    preparation = dict(case_id=record["case_id"], physical_reset_count=1, policy_action_count=0,
                       expert_action_count=0, future_trajectory_read=False, initialization_complete=True)
    return record, binding, receipt, preparation


def hdf(record, tmp_path, name, arrays):
    path = tmp_path / name
    ds = []
    with h5py.File(path, "w") as f:
        for key, arr in arrays.items():
            value = np.asarray(arr)[None]
            # Add a differing future sample; the readers must select only 0:1.
            f.create_dataset(key, data=np.concatenate([value, value + 7], axis=0))
            ds.append(dict(dataset=key, sha256=_array_digest(value), selection="0:1",
                           source_shape=list(f[key].shape), dtype=str(value.dtype)))
    record.setdefault("initial_state_slices", []).append(dict(
        path=str(path), method="hdf5_initial_slice_v1", datasets=ds))
    return path


def fold(tmp_path):
    record, binding, receipt, prep = base("fold_clothes")
    pos, vel = np.arange(24, dtype=np.float32).reshape(8, 3), np.zeros((8, 3), dtype=np.float32)
    state = dict(schema_version="benchmark2027.fold_particle_state.v1", positions_world=pos.tolist(),
                 velocities_world=vel.tolist(), root_pose_world=[0, 0, 1, 1, 0, 0, 0],
                 root_scale=[1, 1, 1], env_origin=[0, 0, 0], topology_sha256="topology",
                 parameter_sha256="parameters", functional_vertex_ids={"left": [0]},
                 native_vertex_indexing=fold_indexing(), authored_functional_vertex_ids={"left": [0]},
                 task_history={"score": 100}, env_success=[True], parser_history={"private": "never"})
    p = tmp_path / "canonical_particle_state.npz"
    np.savez(p, schema_version="benchmark2027.fold_native_state_source.v1", positions_world=pos,
             velocities_world=vel, snapshot_json=json.dumps(state),
             identity_json=json.dumps(dict(task_name=record["task_name"], scene_seed=19, layout_sha256="layout")))
    bind_file(record, p)
    hdf(record, tmp_path, "cloth_observations.hdf5", {k: np.asarray(state[k], dtype=np.float32)
        for k in ("positions_world", "velocities_world", "root_pose_world")})
    return record, binding, receipt, prep, state


def fold_indexing():
    return dict(schema_version="benchmark2027.fold_native_vertex_indexing.v1",
                mode="native_cooked_maps", sha256="index", authored_vertex_count=9,
                physics_particle_count=8, authored_to_physics=[0, 1, 2, 3, 4, 5, 6, 7, 7],
                physics_to_authored_representative=list(range(8)),
                mapping_source="actual_native_cooked_cloth_attributes", inferred_from_coordinates=False,
                identity_mapping=False)


def test_fold_reads_only_frame_zero_and_drops_historical_success(tmp_path):
    record, *_ = fold(tmp_path)
    result = special.read_fold_initial_state(record)
    assert "task_history" not in result and "env_success" not in result and "parser_history" not in result
    assert result["positions_world"][0] == [0, 1, 2]


def test_fold_rejects_changed_initial_particles(tmp_path):
    record, *_ = fold(tmp_path)
    path = Path(record["initial_state_slices"][0]["path"])
    with h5py.File(path, "r+") as f:
        f["positions_world"][0, 0, 0] += 1
    with pytest.raises(ValueError):
        special.read_fold_initial_state(record)


def test_fold_invokes_real_adapter_contract_without_history_restore(tmp_path, monkeypatch):
    record, binding, receipt, prep, state = fold(tmp_path)
    task = tmp_path / "fold_clothes.py"
    task.write_text("# native")
    ref = dict(path=str(task), sha256=hashlib.sha256(task.read_bytes()).hexdigest())
    record["runtime"]["task_source"] = ref
    write_json(record, tmp_path, "fold_program_runtime.json", {"binding": dict(
        program="LRD", instruction="Do it.", native_task_path=str(task), native_task_sha256=ref["sha256"])})
    calls = []

    class Adapter:
        def __init__(self, env): self.env = env
        def snapshot(self, env):
            live = deepcopy(state)
            for key in ("authored_to_physics", "physics_to_authored_representative"):
                live["native_vertex_indexing"][key] = tuple(live["native_vertex_indexing"][key])
            return live
        def task_reset(self, env):
            assert "env_success" not in self.initial and "task_history" not in self.initial
            calls.append("reset-particles")
            self.last_restore_report = {"passed": True}

    validated = []
    modules = dict(fold_cloth_state=SimpleNamespace(ClothStateAdapter=Adapter),
                   fold_native_vertex_indexing=SimpleNamespace(indexing_from_record=validated.append),
                   fold_program_rules=SimpleNamespace(install_after_initialization=lambda *args: calls.append("bind-order")))
    monkeypatch.setattr(special, "_owned", lambda r, b, name: modules[name])
    env = SimpleNamespace()
    result = special.prepare_fold_trial(env, record, binding=binding, admission=receipt, preparation=prep,
                                       purpose="zero_model_qualification")
    assert calls == ["reset-particles", "bind-order"]
    assert len(validated) == 2
    assert isinstance(validated[0]["authored_to_physics"], tuple)
    assert isinstance(validated[1]["authored_to_physics"], list)
    assert result["native_vertex_indexing_identity"]["all_index_values_and_fields_equal"] is True
    assert result["native_vertex_indexing_identity"]["particle_order_changed"] is False
    assert result["physical_resets_added"] == 0 and not result["model_execution_allowed"]
    with pytest.raises(ID24RuntimeError, match="cannot_repeat"):
        special.prepare_fold_trial(env, record, binding=binding, admission=receipt, preparation=prep,
                                   purpose="zero_model_qualification")


@pytest.mark.parametrize("field,value", [
    ("authored_to_physics", [1, 0, 2, 3, 4, 5, 6, 7, 7]),
    ("physics_to_authored_representative", [1, 0, 2, 3, 4, 5, 6, 7]),
    ("sha256", "other-index"),
    ("mapping_source", "inferred"),
    ("extra_field", True),
])
def test_fold_indexing_preserves_every_index_order_and_metadata(field, value):
    saved = fold_indexing()
    live = deepcopy(saved)
    live[field] = value
    owner = SimpleNamespace(indexing_from_record=lambda record: None)
    with pytest.raises(ID24RuntimeError, match="particle_identity_mismatch"):
        special._verify_fold_indexing(live, saved, owner)


@pytest.mark.parametrize("invalid_side", [0, 1])
def test_fold_indexing_native_validation_cannot_be_skipped(invalid_side):
    values = [fold_indexing(), fold_indexing()]
    def validate(record):
        if record is values[invalid_side]:
            raise ValueError("native cloth vertex indexing record hash changed")
    with pytest.raises(ID24RuntimeError, match="record_invalid"):
        special._verify_fold_indexing(*values, SimpleNamespace(indexing_from_record=validate))


def test_fold_unwelded_identity_retains_original_record_contract():
    record = dict(schema_version="benchmark2027.fold_native_vertex_indexing.v1",
                  mode="native_unwelded_no_maps", authored_vertex_count=8, physics_particle_count=8,
                  mapping_source="native_unwelded_no_maps", inferred_from_coordinates=False,
                  native_weld_array_lengths=[0, 0, 0], sha256="unwelded")
    seen = []
    result = special._verify_fold_indexing(record, deepcopy(record),
                                           SimpleNamespace(indexing_from_record=seen.append))
    assert seen == [record, record]
    assert result["mode"] == "native_unwelded_no_maps"
    assert "authored_to_physics" not in record


def pour(tmp_path):
    record, binding, receipt, prep = base("pour_liquid_into_cup")
    local = np.asarray([[0, 0, 0], [1, 2, 3]], dtype=np.float32)
    matrix = np.eye(4)
    seed = dict(version="pour_liquid_into_cup.canonical_fluid.v1", positions_local_m=(local + .001).tolist(),
                particle_count=2, transform_position=[0, 0, 0], transform_rotation=[1, 0, 0, 0])
    write_json(record, tmp_path, "canonical_fluid_start.json", {"seed": seed})
    write_json(record, tmp_path, "particle_affine_frame_binding.json", dict(
        version="pour_liquid_into_cup.USD_particle_affine.v1", initial_local_to_env=matrix.tolist(), prim_path="/particles"))
    hdf(record, tmp_path, "raw_fluid_250Hz.hdf5", dict(
        particle_positions_local_m=local, particle_local_to_env=matrix, particles_env_m=local))
    return record, binding, receipt, prep, seed


def test_pour_does_not_claim_missing_recorded_velocities(tmp_path):
    record, binding, receipt, prep, _ = pour(tmp_path)
    result = special.read_pour_initial_state(record)
    assert result["recorded_frame_zero_velocities_available"] is False
    assert result["seed_vs_recorded_frame_zero_max_abs_m"] > 0
    with pytest.raises(ID24RuntimeError, match="velocity_unavailable"):
        special.prepare_pour_trial(SimpleNamespace(), record, binding=binding, admission=receipt,
                                   preparation=prep, purpose="zero_model_qualification")


def test_pour_canonical_initializer_one_tick_and_affine_checked(tmp_path, monkeypatch):
    record, binding, receipt, prep, seed = pour(tmp_path)
    calls = []
    owner = SimpleNamespace(canonical_fluid_start=lambda env, reference: (
        calls.append(reference) or reference, dict(passed=True, unrecorded_commit_steps=1)))
    oracle = SimpleNamespace(particle_frame=lambda env: dict(prim_path="/particles", local_to_env=np.eye(4),
                                                           positions_local=seed["positions_local_m"]))
    monkeypatch.setattr(special, "_owned", lambda r, b, n: owner if n == "pour_single_fluid" else oracle)
    result = special.prepare_pour_trial(SimpleNamespace(), record, binding=binding, admission=receipt,
        preparation=prep, purpose="zero_model_qualification",
        initialization_contract="owner_canonical_seed_zero_velocity_one_commit")
    assert len(calls) == 1 and result["physics_commit_steps_added"] == 1
    assert result["recorded_frame_zero_dynamics_restored"] is False


def test_imitation_redirects_only_its_seed_and_rechecks_teacher_hash(tmp_path):
    record, binding, receipt, prep = base("imitate_sorting_sequence")
    teacher = tmp_path / "62.pkl"
    teacher.write_bytes(b"public teacher reference")
    bind_file(record, teacher, "public_demonstration")
    write_json(record, tmp_path, "scene_manifest.json", dict(scene_seed=19, auxiliary_demonstration=dict(
        path=str(teacher), sha256=record["files"][0]["sha256"], eval_layout_id=62, eval_seed_directory=0,
        control_count=7, physics_tick_hz=250, target_order=["private-order-never-returned"])))
    module_path = tmp_path / "imitate_sorting_sequence.py"
    module_path.write_text("BENCHMARK='RoboDojo'\nASSETS_PATH='/assets'\ndef load_pkl(path): return str(path)\n")
    spec = importlib.util.spec_from_file_location("special_teacher_test", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    record["runtime"]["source_files"].append(dict(path=str(module_path), sha256=special._sha(module_path)))
    env = SimpleNamespace(num_envs=1, get_env_seed=lambda i: 19, eval_seed=0)
    result = special.bind_imitation_teacher(env, module, record, binding=binding, admission=receipt,
                                           preparation=prep, purpose="zero_model_qualification")
    assert "target_order" not in str(result)
    assert module.load_pkl("/assets/Traj/RoboDojo/imitate_sorting_sequence/0/19.pkl") == str(teacher)
    assert module.load_pkl("/assets/other.pkl") == "/assets/other.pkl"
    teacher.write_bytes(b"modified")
    with pytest.raises(ID24RuntimeError, match="teacher_changed"):
        module.load_pkl("/assets/Traj/RoboDojo/imitate_sorting_sequence/0/19.pkl")


def test_native_pack_100_progress_can_still_be_failure():
    env = SimpleNamespace(_agentbench_id24_special_prepared="case", reward_manager=SimpleNamespace(
        get_score=lambda: [100], get_reward=lambda final_check: [0]))
    result = special.read_pack_outcome(env)
    assert result["process_score"] == 100 and result["success"] is False


@pytest.mark.legacy_data
@pytest.mark.needs_data
def test_special_owner_import_uses_capsule_and_discards_overlaid_original_ref(monkeypatch):
    from types import ModuleType
    from agentbench.id24.execution_locks import bind_execution_lock, load_execution_registry
    records = json.loads(datapaths.contract("scenes/unibench-id24-v1.json").read_text())["cases"]
    record = next(row for row in records if row["task_name"] == "fold_clothes" and row["layout_id"] == 0)
    bound = bind_execution_lock(record, load_execution_registry())
    binding = {"execution_lock": bound["runtime"]["execution_lock"]}
    overlay = binding["execution_lock"]["pipeline_module_overlays"][0]
    source = next(row for row in binding["execution_lock"]["source_files"] if row.get("original_path") == overlay["original_path"])
    record["runtime"]["source_files"].append(dict(path=source["original_path"], sha256=source["original_sha256"]))
    refs = special._source_refs(record, binding)
    assert source["original_path"] not in refs
    assert refs[source["path"]] == overlay["sha256"]
    module = ModuleType(overlay["module"])
    module.__file__ = source["path"]
    monkeypatch.setattr(special.importlib, "import_module", lambda name: module if name == overlay["module"] else None)
    assert special._owned(record, binding, "failure_semantics") is module


def test_special_source_receipt_never_allows_policy():
    record, binding, receipt, prep = base("fold_clothes")
    with pytest.raises(ID24RuntimeError, match="receipt_required"):
        special._prepare(SimpleNamespace(), record, binding, receipt, prep, "policy")


def test_special_preparation_rejects_previous_controls():
    record, binding, receipt, prep = base("fold_clothes")
    prep["policy_action_count"] = 1
    with pytest.raises(ID24RuntimeError, match="single_reset"):
        special._prepare(SimpleNamespace(), record, binding, receipt, prep, "zero_model_qualification")


def test_owner_import_must_be_exact_source_tree(tmp_path):
    record, binding, _, _ = base("fold_clothes")
    module_path = tmp_path / "owner.py"
    module_path.write_text("marker=1")
    spec = importlib.util.spec_from_file_location("special_owner_test", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with pytest.raises(ID24RuntimeError, match="not_locked"):
        special._verify_module(module, record, binding)
