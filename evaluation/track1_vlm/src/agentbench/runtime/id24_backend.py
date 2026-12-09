"""Source-bound ID24 launch selection and native-process lifecycle.

Normal policy launches verify frozen source/input bytes and actual assets before
the live single-reset lifecycle. Strict physical qualification is optional and
explicit. The zero-model qualification purpose still cannot run a model or
controller. Immutable scene records remain separate from execution locks.
"""
from __future__ import annotations

from copy import deepcopy
import inspect
import json
from pathlib import Path
import sys

from ..datapaths import contract
from ..id24.instructions import model_instruction
from ..id24.runtime import (
    ID24RuntimeError, admit_verified_sources, resolve_runtime,
    verify_runtime, verify_runtime_sources,
)
from ..storage import Journal, file_sha, read_json, write_new

SOURCE = "unibench_id24"
PURPOSES = {"policy", "zero_model_qualification"}
DEFAULT_QUALIFICATIONS = contract("scenes/unibench-id24-qualifications-v1.json")


def _registry(value, default):
    if isinstance(value, dict):
        return value
    path = Path(value or default)
    if not path.is_file():
        raise ID24RuntimeError("id24_runtime_registry_missing: " + str(path))
    return read_json(path)


def _select(registry, identity, key):
    rows = registry.get(key, {})
    if isinstance(rows, dict):
        row = rows.get(identity)
    else:
        found = [row for row in rows if row.get("case_id", row.get("task_name")) == identity]
        row = found[0] if len(found) == 1 else None
    if not isinstance(row, dict):
        raise ID24RuntimeError("id24_runtime_registry_member_missing: " + identity)
    return deepcopy(row)


def bind_execution(record, locks=None):
    """Return a private runtime binding; never mutate the scene/VQA record."""
    if record.get("runtime", {}).get("family") == "roboquiz":
        # RoboQuiz scenes run on the checkout's simulator/: there is no per-case source lock.
        return resolve_runtime(record)
    if locks is None and isinstance(record.get("runtime", {}).get("execution_lock"), dict):
        return resolve_runtime(record)
    from ..id24.execution_locks import bind_execution_lock

    registry = read_json(Path(locks)) if isinstance(locks, (str, Path)) else locks
    bound = bind_execution_lock(record, registry)
    return resolve_runtime(bound)


def runtime_admission(record, *, purpose="policy", locks=None, qualifications=None):
    if purpose not in PURPOSES:
        raise ID24RuntimeError("id24_runtime_purpose_invalid")
    binding = bind_execution(record, locks)
    if purpose == "zero_model_qualification":
        qualification = None
        receipt = verify_runtime_sources(binding)
    elif qualifications is None:
        qualification = None
        receipt = admit_verified_sources(binding)
    else:
        qualification = _select(_registry(qualifications, DEFAULT_QUALIFICATIONS), record["case_id"], "cases")
        receipt = verify_runtime(binding, qualification)
    return dict(binding=binding, receipt=receipt, qualification=qualification, purpose=purpose)


def launch_description(record, runtime):
    """Select a verified backend; unimplemented lifecycle routes fail closed."""
    binding = runtime["binding"]
    if binding["family"] == "roboquiz":
        from ..id24.roboquiz import launch_description as roboquiz_launch_description

        spec = roboquiz_launch_description(record, binding)
    elif binding["family"] == "native_rigid":
        from .id24_rigid import rigid_launch_description
        spec = rigid_launch_description(record)
    elif binding["family"] == "conveyor":
        from .id24_conveyor import conveyor_launch_description

        spec = conveyor_launch_description(record, binding)
    elif binding["family"] in {"cloth", "fluid", "demonstration"}:
        from .id24_special_backend import special_launch_description

        spec = special_launch_description(record, binding)
    elif binding["family"] == "new7":
        from .id24_new7_backend import new7_launch_description

        spec = new7_launch_description(record, binding)
    elif binding["family"] == "pack_small":
        from .id24_pack_backend import pack_launch_description

        spec = pack_launch_description(record, binding)
    else:
        # A source binding or helper does not prove that all dynamic state,
        # owner lifecycle stages and native evaluator hooks are connected.
        raise ID24RuntimeError("id24_backend_lifecycle_not_connected: " + binding["family"])
    if Path(spec["native_root"]).resolve() != Path(runtime["receipt"]["native_root"]).resolve():
        raise ID24RuntimeError("id24_backend_native_root_differs_from_lock")
    return spec


def prepare_launch(case, root, *, purpose="policy", locks=None, qualifications=None):
    if case.source != SOURCE or not isinstance(case.id24_record, dict):
        raise ID24RuntimeError("id24_case_record_required")
    record = case.id24_record
    if record["task_name"] != case.task_name or record["layout_id"] != case.layout_id:
        raise ID24RuntimeError("id24_case_identity_mismatch")
    runtime = runtime_admission(record, purpose=purpose, locks=locks, qualifications=qualifications)
    from ..id24.asset_geometry import verify_case_assets

    assets = verify_case_assets(record)
    spec = launch_description(record, runtime)
    root = Path(root).resolve()
    (root / "private").mkdir(parents=True, exist_ok=True)
    layout_path = root / "private/id24_native_layout.json"
    with layout_path.open("x") as stream:
        json.dump(spec["physical_layout"], stream, sort_keys=True, indent=2)
        stream.write("\n")
    layout = dict(path=str(layout_path), sha256=file_sha(layout_path))
    native_case = dict(
        task_name=case.task_name, layout_id=case.layout_id,
        source_episode_id=case.source_episode_id, scene_seed=case.scene_seed,
        directory=str(case.directory), manifest_sha256=case.manifest_sha256,
        source_layout_sha256=case.layout_sha256, layout_sha256=layout["sha256"],
        source=SOURCE, native_seed=case.native_seed, eval_seed=case.eval_seed,
        layout_path=layout["path"], id24_record=record, id24_runtime=runtime,
        id24_instruction=model_instruction(record),
    )
    if runtime["binding"]["family"] == "roboquiz":
        native_case["id24_roboquiz"] = dict(
            episode_directory=spec["episode_directory"], source_layout_path=spec["source_layout_path"],
            instruction=native_case["id24_instruction"]["text"])
    write_new(root / "private/id24_runtime_binding.json", runtime["binding"])
    write_new(root / "private/id24_runtime_admission.json", runtime["receipt"])
    write_new(root / "private/id24_assets_verified.json", assets)
    # the simulator runs with the machine file's sim_python
    return dict(native_case=native_case, native_root=Path(spec["native_root"]), source_runtime=spec["source_runtime"])


def verify_server_case(case, native_root):
    """Recheck source bytes inside the owned simulator before native imports."""
    record, runtime = case["id24_record"], case["id24_runtime"]
    roboquiz = runtime["binding"]["family"] == "roboquiz"
    bound = deepcopy(record)
    if not roboquiz:
        from ..id24.execution_locks import case_contract_sha256

        lock = runtime["binding"].get("execution_lock") or {}
        if lock.get("case_contract_sha256") != case_contract_sha256(record):
            raise ID24RuntimeError("id24_server_case_contract_differs_from_source_lock")
        bound["runtime"]["execution_lock"] = deepcopy(lock)
        registry = runtime["binding"]["source_provenance"].get("execution_registry")
        if registry is not None:
            bound["runtime"]["execution_registry"] = deepcopy(registry)
    if resolve_runtime(bound) != runtime["binding"]:
        raise ID24RuntimeError("id24_server_case_differs_from_binding")
    if runtime["purpose"] == "policy":
        basis = runtime["receipt"].get("admission_basis")
        if basis == "verified_sources":
            if runtime.get("qualification") is not None:
                raise ID24RuntimeError("id24_source_admission_has_physical_qualification")
            receipt = admit_verified_sources(runtime["binding"])
        elif basis == "physical_qualification":
            receipt = verify_runtime(runtime["binding"], runtime.get("qualification"))
        else:
            raise ID24RuntimeError("id24_runtime_admission_basis_invalid")
    elif runtime["purpose"] == "zero_model_qualification":
        receipt = verify_runtime_sources(runtime["binding"])
    else:
        raise ID24RuntimeError("id24_runtime_purpose_invalid")
    if receipt != runtime["receipt"]:
        raise ID24RuntimeError("id24_runtime_admission_changed")
    if Path(native_root).resolve() != Path(receipt["native_root"]).resolve():
        raise ID24RuntimeError("id24_server_native_root_mismatch")
    if case["id24_instruction"] != model_instruction(record):
        raise ID24RuntimeError("id24_server_instruction_binding_changed")
    from ..id24.asset_geometry import verify_case_assets

    if verify_case_assets(record) != read_json(Path(case["layout_path"]).parent / "id24_assets_verified.json"):
        raise ID24RuntimeError("id24_server_asset_verification_changed")
    if not roboquiz:
        from .id24_source_overlay import install_pipeline_overlays

        pipeline = str(Path(receipt["pipeline_root"]) / "src")
        if pipeline not in sys.path:
            sys.path.insert(1, pipeline)
        overlays = install_pipeline_overlays(runtime["binding"], receipt)
        if overlays is not None:
            write_new(Path(case["layout_path"]).parent / "id24_pipeline_source_overlays.json", overlays.receipt)
    spec = launch_description(record, runtime)
    if roboquiz and (spec["episode_directory"] != case["id24_roboquiz"]["episode_directory"]
                     or spec["source_layout_path"] != case["id24_roboquiz"]["source_layout_path"]
                     or spec["instruction"] != case["id24_roboquiz"]["instruction"]):
        raise ID24RuntimeError("roboquiz_server_episode_binding_changed")
    layout = read_json(case["layout_path"])
    if file_sha(case["layout_path"]) != case["layout_sha256"] or layout != spec["physical_layout"]:
        raise ID24RuntimeError("id24_private_native_layout_changed")
    if runtime["binding"]["family"] == "new7":
        from .id24_assets import bind_new7_asset_environment

        bind_new7_asset_environment(case)
    return spec


def install_task_registry(registry, case):
    record = case["id24_record"]
    if case["id24_runtime"]["binding"]["family"] == "roboquiz":
        from .id24_roboquiz import install_task_registry as install_roboquiz_task_registry

        return install_roboquiz_task_registry(registry, case)
    if case["id24_runtime"]["binding"]["family"] == "native_rigid":
        from .id24_rigid import install_rigid_task_registry

        return install_rigid_task_registry(registry, record)
    if case["id24_runtime"]["binding"]["family"] == "new7":
        from .id24_new7_backend import configure_new7_task

        configure_new7_task(registry, case)
    original = registry.load_task_class
    if getattr(registry, "_agentbench_id24_case", None) is not None:
        raise ID24RuntimeError("id24_registry_already_bound")

    def load(task_name):
        result = original(task_name)
        if task_name == record["task_name"]:
            from .id24_rigid import native_registry_task_class

            base = native_registry_task_class(result, task_name)
            source = Path(inspect.getsourcefile(base)).resolve(strict=True)
            if file_sha(source) != record["runtime"]["task_source"]["sha256"]:
                raise ID24RuntimeError("id24_imported_task_source_changed")
        return result

    registry.load_task_class = load
    registry._agentbench_id24_case = record["case_id"]
    return dict(case_id=record["case_id"], original_class_factory_preserved=True)


def install_preinit(case, root):
    runtime = case["id24_runtime"]
    if runtime["binding"]["family"] == "roboquiz":
        if case["id24_record"]["task_name"] == "match_and_pick_from_conveyor":
            # Register the belt's OmniGraph node before the simulator loads the scene.
            from isaacsim.core.utils.extensions import enable_extension

            if not enable_extension("isaacsim.asset.gen.conveyor"):
                raise ID24RuntimeError("roboquiz_conveyor_extension_unavailable")
        return None
    if runtime["binding"]["family"] == "conveyor":
        from .id24_conveyor import install_conveyor_preinit

        journal = Journal(Path(root) / "private/id24_preinit.ndjson")
        return install_conveyor_preinit(runtime["binding"], runtime["receipt"],
                                        lambda event: journal.append("native_preinit", **event))
    if runtime["binding"]["family"] == "new7":
        from .id24_assets import verify_new7_asset_resolver
        from .id24_new7_backend import install_new7_preinit

        verify_new7_asset_resolver(case, root)
        return install_new7_preinit(case, root)
    return None


def configure_task_config(case, task_config):
    if case["id24_runtime"]["binding"]["family"] == "pack_small":
        from .id24_pack_backend import configure_pack_backend

        return configure_pack_backend(case, task_config)
    return task_config


def install_ood24_condition(env, case, root):
    """Apply an OOD24 case's frozen stage operations after its single reset.

    Wraps the already installed family reset (restoration included) so the
    condition is in place before the first observation is captured. ID24
    records and OOD cases without stage operations are left untouched.
    """
    record = case["id24_record"]
    condition = (record.get("ood24") or {}).get("condition") or {}
    if not condition.get("stage_ops"):
        return None
    from .ood24_visual import apply_condition

    inner = env.reset
    state = dict(applied=False)
    layout = read_json(case["layout_path"])
    payload = dict(case_id=record["case_id"], family=record["ood24"]["family"], axis=record["ood24"]["axis"],
                   **condition)

    def reset(*args, **kwargs):
        result = inner(*args, **kwargs)
        if state["applied"]:
            raise ID24RuntimeError("ood24_condition_second_reset_forbidden")
        state["receipt"] = apply_condition(env, payload, Path(root) / "private", layout=layout)
        state["applied"] = True
        return result

    env.reset = reset
    env._agentbench_ood24_condition = state
    return state


def install_environment(env, case, root, *, preinit=None):
    result = _install_family_environment(env, case, root, preinit=preinit)
    install_ood24_condition(env, case, root)
    return result


def _install_family_environment(env, case, root, *, preinit=None):
    from .id24_rigid import install_rigid_native_score_observer, install_rigid_reset_bridge
    root, record = Path(root), case["id24_record"]
    family = case["id24_runtime"]["binding"]["family"]
    if family == "roboquiz":
        from .id24_roboquiz import install_environment as install_roboquiz_environment

        return install_roboquiz_environment(env, case, root)
    if family == "new7":
        from .id24_new7_backend import install_new7_environment

        return install_new7_environment(env, case, root, preinit)
    elif family == "native_rigid":
        reset = install_rigid_reset_bridge(
            env, record, receipt_sink=lambda receipt: write_new(root / "private/id24_reset.json", receipt))
    elif family == "pack_small":
        from .id24_pack_backend import install_pack_environment

        reset = install_pack_environment(env, case, root)
    elif family == "conveyor":
        from .id24_conveyor import install_conveyor_reset_bridge

        runtime = case["id24_runtime"]
        journal = Journal(root / "private/id24_reset_events.ndjson")
        reset = install_conveyor_reset_bridge(
            env, record, runtime["binding"], runtime["receipt"], preinit,
            root / "private/id24_conveyor_initialization",
            lambda event: journal.append("native_reset", **event))
        # Conveyor tracks its own source-bound initialization state. The generic
        # native tick observer accepts an explicit readiness view, with no reset
        # or extra reward evaluation added.
        state = dict(ready=False, poisoned=False)
        original = env.reset

        def reset_with_readiness(*args, **kwargs):
            try:
                result = original(*args, **kwargs)
                state["ready"] = reset["recording_started"]
                return result
            except BaseException:
                state["poisoned"] = True
                raise

        env.reset = reset_with_readiness
        env._agentbench_id24_policy_state = state
    elif family in {"cloth", "fluid", "demonstration"}:
        from .id24_special_backend import install_special_reset_bridge

        reset = install_special_reset_bridge(
            env, case, receipt_sink=lambda receipt: write_new(root / "private/id24_reset.json", receipt))
    else:
        raise ID24RuntimeError("id24_backend_lifecycle_not_connected: " + family)
    journal = Journal(root / "private/id24_native_events.ndjson")
    install_rigid_native_score_observer(
        env, record, lambda event: journal.append("native_tick", **event),
        state_attribute=("_agentbench_id24_rigid" if family == "native_rigid"
                         else "_agentbench_id24_policy_state"))
    return reset


def record_initial_check(session):
    """Persist measured initialization evidence, never a fabricated qualification."""
    case = session.agentbench_case
    if case.get("source") != SOURCE:
        return
    family = case["id24_runtime"]["binding"]["family"]
    rigid = family == "native_rigid"
    attribute = ("_agentbench_id24_rigid" if rigid else "_agentbench_id24_new7"
                 if family == "new7" else "_agentbench_id24_policy_state")
    state = getattr(session.env, attribute, {})
    if not state.get("ready") or state.get("poisoned"):
        raise ID24RuntimeError("id24_initial_capture_before_restored_state")
    expected = model_instruction(case["id24_record"])["text"]
    if session.obs["instruction"] != expected or session.step_id != 0:
        raise ID24RuntimeError("id24_initial_capture_identity_mismatch")
    checks = dict(single_reset=True,
                  instruction_matches=True, no_expert_actions=True, no_future_trajectory_read=True)
    if rigid:
        checks.update(initial_state_matches=True, robot_state_matches=True)
    if family == "roboquiz":
        from .id24_roboquiz import initial_checks

        checks.update(initial_checks(state))
    write_new(session.agentbench_root / "private/id24_initialization_check.json", dict(
        schema="agentbench.id24.initialization-check.v1", case_id=case["id24_record"]["case_id"],
        binding_sha256=case["id24_runtime"]["binding"]["binding_sha256"],
        implementation_sha256=case["id24_runtime"]["receipt"]["implementation_sha256"],
        purpose=case["id24_runtime"]["purpose"], status="initialization_captured",
        checks=checks, physical_reset_count=1, expert_action_count=0, model_call_count=0,
        qualification_passed=False,
        remaining_checks=[key for key in case["id24_runtime"]["binding"]["required_qualification_checks"]
                          if key not in checks],
    ))
