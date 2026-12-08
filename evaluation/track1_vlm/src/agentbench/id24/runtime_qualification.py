"""Bounded zero-model hold evidence and independently reviewed admission.

A short hold proves an RPC/ACK path, not task success, terminal semantics, or
all goal modes. Those required checks remain pending until an independent
reviewer cites actual sealed observations. Nothing retries an uncertain action.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np

from ..datapaths import contract
from ..compat import project_root
from ..storage import file_sha, fingerprint, read_json, verify_directory, write_new

VERSION = "agentbench.id24.hold-probe.v1"
REVIEW = "agentbench.id24.runtime-review.v1"
MAX_STEPS = 5
READ_OPS = {"metadata", "goal_capabilities", "goal_public_observation", "teacher_observation"}
PROBE_OPS = READ_OPS | {"chunk_step"}
AUTO_CHECKS = {"single_reset", "instruction_matches", "no_expert_actions", "no_future_trajectory_read"}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _within(root, name):
    path = Path(name)
    _require(not path.is_absolute() and ".." not in path.parts, "evidence_path_outside_capture")
    value = (Path(root) / path).resolve(strict=True)
    _require(value.is_relative_to(Path(root).resolve()), "evidence_path_outside_capture")
    return value


def _ref(root, path):
    return {"path": Path(path).relative_to(root).as_posix(), "sha256": file_sha(path)}


def _pack(root, value, stem):
    """Keep full RPC arrays as immutable, pickle-free files (including images)."""
    if isinstance(value, np.ndarray):
        path = root / (stem + ".npy")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            np.save(stream, value, allow_pickle=False)
        return {"__array__": _ref(root, path)}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _pack(root, item, stem + f"-{i}") for i, (key, item) in enumerate(value.items())}
    if isinstance(value, (tuple, list)):
        return [_pack(root, item, stem + f"-{i}") for i, item in enumerate(value)]
    return value


def _unpack(root, value):
    if isinstance(value, dict) and set(value) == {"__array__"}:
        ref = value["__array__"]
        path = _within(root, ref["path"])
        _require(file_sha(path) == ref["sha256"], "probe_array_changed")
        return np.load(path, allow_pickle=False)
    if isinstance(value, dict):
        return {k: _unpack(root, v) for k, v in value.items()}
    if isinstance(value, list):
        return [_unpack(root, v) for v in value]
    return value


def held_action(observation, capabilities, step):
    states = np.asarray(observation["states"], dtype=np.float32)
    _require(states.shape == (14,) and np.isfinite(states).all(), "probe_measured_joints_invalid")
    commands = capabilities.get("last_gripper_opening_commands", {})
    sources = capabilities.get("last_gripper_command_sources", {})
    _require(set(commands) == {"left", "right"} and set(sources) == set(commands), "probe_gripper_ledger_missing")
    action = states.copy()
    for side, index in (("left", 6), ("right", 13)):
        value, source = commands[side], sources[side]
        _require(type(value) in (int, float) and np.isfinite(value) and 0 <= value <= 1,
                 "probe_gripper_command_invalid")
        _require(type(source.get("step_id")) is int and source["step_id"] == step
                 and isinstance(source.get("source"), str), "probe_gripper_ledger_step_invalid")
        if step:
            _require(source["source"] == "ack_executed_action", "probe_gripper_ack_provenance_invalid")
        action[index] = value
    return action


def _ack(result, episode, step, action):
    rows = result.get("steps", [])
    _require(result.get("episode_id") == episode and result.get("step_id") == step + 1
             and len(rows) == 1 and rows[0].get("valid") is True
             and rows[0].get("step_id") == step + 1, "probe_single_ack_required")
    row = rows[0]
    executed = np.asarray(row.get("executed_action"), dtype=np.float32)
    _require(executed.shape == (14,) and np.array_equal(executed, action), "probe_executed_action_changed")
    _require(all(type(row.get(k)) is bool for k in ("terminated", "truncated", "success")),
             "probe_native_terminal_readback_missing")
    return row


def hold_probe(*, steps=2, operator):
    """Return the only callback used by the qualification capture CLI."""
    _require(type(steps) is int and 1 <= steps <= MAX_STEPS, "probe_steps_must_be_1_to_5")
    _require(isinstance(operator, str) and operator.strip(), "capture_operator_required")

    def probe(sim, snapshot, root):
        root = Path(root)
        _require(sim.runtime_purpose == "zero_model_qualification", "probe_requires_qualification_session")
        _require(sim.reset["episode_id"] == snapshot.episode_id and sim.reset["step_id"] == 0,
                 "probe_requires_original_reset")
        episode, tick, calls, frames = snapshot.episode_id, 0, [], []
        contract = {"schema": VERSION, "operator": operator, "requested_steps": steps,
                    "episode_id": episode, "allowed_operations": sorted(PROBE_OPS),
                    "model_calls": 0, "expert_actions": 0, "physical_resets": 1,
                    "action_policy": "measured_arm_joints_and_acknowledged_gripper_hold"}
        write_new(root / "private/runtime_probe/contract.json", contract)

        def rpc(operation, **arguments):
            _require(operation in PROBE_OPS, "probe_operation_forbidden")
            number = len(calls)
            base = f"private/runtime_probe/rpc-{number:03d}"
            request = {"operation": operation, "arguments": _pack(root, arguments, base + "-request-array")}
            request_path = root / (base + "-request.json")
            write_new(request_path, request)  # Publish before the single physical call.
            calls.append({"request": _ref(root, request_path)})
            try:
                result = sim.client.request(operation, **arguments)
            except Exception as error:
                write_new(root / (base + "-error.json"), {"type": type(error).__name__, "message": str(error)})
                raise  # Never repeat an uncertain request.
            response_path = root / (base + "-response.json")
            write_new(response_path, _pack(root, result, base + "-response-array"))
            calls[-1]["response"] = _ref(root, response_path)
            return result

        metadata = rpc("metadata")
        _require(type(metadata.get("max_episode_steps")) is int and metadata["max_episode_steps"] > 0,
                 "probe_native_limit_missing")
        for index in range(steps):
            identity = {"episode_id": episode, "step_id": tick}
            capabilities = rpc("goal_capabilities", **identity)
            public = rpc("goal_public_observation", **identity)
            _require(public.get("episode_id") == episode and public.get("step_id") == tick,
                     "probe_public_observation_identity_changed")
            observation = rpc("teacher_observation", **identity)
            action = held_action(observation, capabilities, tick)
            command = {"request_id": f"{episode}:{tick}", "reason": "Verify one measured-state hold without task-directed motion.",
                       "mode": "hold", "arm": "left", "steps": 1}
            command_id = f"id24-qualification-hold-{index}"
            write_new(root / f"private/runtime_probe/goal-{index:03d}.json", command)
            result = rpc("chunk_step", **identity, actions=action.reshape(1, 14),
                         teacher_request_id=command["request_id"], goal_command_id=command_id,
                         goal_plan_id=None, goal_stage="hold")
            row = _ack(result, episode, tick, action)
            tick += 1
            frame_path = root / f"private/process_trace/step-{tick:06d}.json"
            frame = read_json(frame_path)
            _require(frame.get("episode_id") == episode and frame.get("native_step_id") == tick,
                     "probe_frame_identity_invalid")
            _require(all(k in frame for k in ("clock", "reward_state", "task_state")), "probe_online_readback_missing")
            frames.append(_ref(root, frame_path))
            if row["terminated"] or row["truncated"]:
                break
        report = {**contract, "calls": calls, "frames": frames, "acknowledged_steps": tick,
                  "observed_hold_rpc": True, "full_policy_interface_verified": False,
                  "native_success_semantics_verified": False, "native_terminal_semantics_verified": False}
        write_new(root / "private/runtime_probe/result.json", report)
        return {"schema": VERSION, "acknowledged_steps": tick, "result": _ref(root, root / "private/runtime_probe/result.json")}

    return probe


def verify_probe(root):
    """Replay only evidence checks, never physical actions or source programs."""
    root = Path(root)
    result = read_json(root / "private/runtime_probe/result.json")
    contract = read_json(root / "private/runtime_probe/contract.json")
    _require(all(result.get(k) == v for k, v in contract.items()), "probe_contract_changed")
    _require(contract.get("schema") == VERSION and type(contract.get("requested_steps")) is int
             and 1 <= contract["requested_steps"] <= MAX_STEPS
             and contract.get("model_calls") == 0 and contract.get("expert_actions") == 0
             and contract.get("physical_resets") == 1, "probe_contract_invalid")
    episode, step, position = result["episode_id"], 0, 0
    calls = result["calls"]

    def read_call(expected):
        nonlocal position
        _require(position < len(calls), "probe_rpc_missing")
        row = calls[position]; position += 1
        values = []
        for key in ("request", "response"):
            path = _within(root, row[key]["path"])
            _require(file_sha(path) == row[key]["sha256"], "probe_rpc_changed")
            values.append(_unpack(root, read_json(path)))
        request, response = values
        _require(request["operation"] == expected, "probe_rpc_sequence_invalid")
        if expected != "metadata":
            _require(request["arguments"].get("episode_id") == episode
                     and request["arguments"].get("step_id") == step, "probe_rpc_identity_invalid")
        return request["arguments"], response

    _, metadata = read_call("metadata")
    _require(type(metadata.get("max_episode_steps")) is int and metadata["max_episode_steps"] > 0,
             "probe_native_limit_missing")
    while position < len(calls):
        _require(step < contract["requested_steps"], "probe_step_budget_exceeded")
        _, capabilities = read_call("goal_capabilities")
        _, public = read_call("goal_public_observation")
        _require(public.get("episode_id") == episode and public.get("step_id") == step,
                 "probe_public_observation_identity_changed")
        _, observation = read_call("teacher_observation")
        expected = held_action(observation, capabilities, step)
        arguments, response = read_call("chunk_step")
        command = read_json(root / f"private/runtime_probe/goal-{step:03d}.json")
        _require(set(command) == {"request_id", "reason", "mode", "arm", "steps"}
                 and command["request_id"] == f"{episode}:{step}"
                 and command["mode"] == "hold" and command["arm"] == "left" and command["steps"] == 1,
                 "probe_public_hold_command_changed")
        _require(set(arguments) == {"episode_id", "step_id", "actions", "teacher_request_id", "goal_command_id", "goal_plan_id", "goal_stage"}
                 and arguments["teacher_request_id"] == command["request_id"]
                 and arguments["goal_command_id"] == f"id24-qualification-hold-{step}"
                 and arguments["goal_stage"] == "hold" and arguments["goal_plan_id"] is None
                 and np.array_equal(np.asarray(arguments["actions"]), expected.reshape(1, 14)), "probe_hold_changed")
        ack = _ack(response, episode, step, expected)
        step += 1
        frame_ref = result["frames"][step - 1]
        path = _within(root, frame_ref["path"])
        _require(file_sha(path) == frame_ref["sha256"], "probe_frame_changed")
        frame = read_json(path)
        _require(frame.get("episode_id") == episode and frame.get("native_step_id") == step
                 and all(k in frame for k in ("clock", "reward_state", "task_state")), "probe_frame_readback_invalid")
        if ack["terminated"] or ack["truncated"]:
            _require(position == len(calls), "probe_continued_after_native_terminal")
    _require(step > 0 and step == result["acknowledged_steps"] == len(result["frames"]), "probe_step_count_invalid")
    return result


def _inspect(root, *, manifest=None, locks=None):
    from .manifest import load_manifest
    from ..runtime.id24_backend import runtime_admission
    root = Path(root).resolve()
    sealed = verify_directory(root)
    _require(read_json(root / "check_result.json").get("status") == "initialization_captured", "reset_check_failed")
    native = read_json(root / "private/native_case.json")
    manifest = manifest or load_manifest(contract("scenes/unibench-id24-v1.json"))
    records = {c["case_id"]: c for c in manifest["cases"]}
    record = records.get(native["id24_record"]["case_id"])
    _require(record is not None and record == native["id24_record"], "qualification_case_not_frozen")
    runtime = runtime_admission(record, purpose="zero_model_qualification", locks=locks)
    binding, receipt = runtime["binding"], runtime["receipt"]
    from .asset_geometry import verify_case_assets
    _require(verify_case_assets(record) == read_json(root / "private/id24_assets_verified.json"),
             "qualification_physical_assets_changed")
    _require(read_json(root / "private/id24_runtime_binding.json") == binding
             and read_json(root / "private/id24_runtime_admission.json") == receipt,
             "qualification_source_or_implementation_changed")
    initial = read_json(root / "private/id24_initialization_check.json")
    _require(initial.get("binding_sha256") == binding["binding_sha256"]
             and initial.get("implementation_sha256") == receipt["implementation_sha256"]
             and initial.get("physical_reset_count") == 1 and initial.get("expert_action_count") == 0
             and initial.get("model_call_count") == 0, "qualification_initialization_identity_invalid")
    probe = verify_probe(root)
    _require(probe["episode_id"] == read_json(root / "private/runtime_initial_capture.json")["episode_id"],
             "qualification_probe_episode_changed")
    evidence = {r["path"]: r["sha256"] for r in sealed["files"]}
    automatic = {k for k in AUTO_CHECKS if initial.get("checks", {}).get(k) is True}
    template = {"schema": REVIEW, "case_id": record["case_id"], "episode_id": probe["episode_id"],
                "binding_sha256": binding["binding_sha256"], "implementation_sha256": receipt["implementation_sha256"],
                "capture_manifest_sha256": file_sha(root / "EVIDENCE_MANIFEST.json"),
                "source_receipt_sha256": fingerprint(receipt), "capture_operator": probe["operator"],
                "reviewer": None, "independent_observer": False,
                "checks": {key: {"status": "verified" if key in automatic else "pending",
                                 "observation": "Verified single-reset restricted probe contract." if key in automatic else "",
                                 "evidence": [{"path": "private/id24_initialization_check.json",
                                               "sha256": evidence["private/id24_initialization_check.json"]},
                                              {"path": "private/runtime_probe/result.json",
                                               "sha256": evidence["private/runtime_probe/result.json"]}] if key in automatic else []}
                           for key in binding["required_qualification_checks"]},
                "limits": ["Hold ACK does not establish reach/fine/gripper correctness.",
                           "Unchanged score/false terminal does not establish success/failure trigger semantics.",
                           "Source inspection alone does not establish measured reset or physical dependency closure."]}
    return root, manifest, binding, receipt, evidence, template


def review_template(root, *, manifest=None, locks=None):
    return _inspect(root, manifest=manifest, locks=locks)[-1]


def collect_review(root, *, reviewer, manifest=None, locks=None, prior=None, checks=None, ask=input):
    """Guided human observations; no manual JSON authoring or implied pass."""
    _, _, _, _, evidence, template = _inspect(root, manifest=manifest, locks=locks)
    _require(isinstance(reviewer, str) and reviewer.strip() and reviewer != template["capture_operator"],
             "independent_reviewer_required")
    value = deepcopy(template)
    if prior is not None:
        _validate_review(template, prior, evidence, require_complete=False)
        _require(prior["reviewer"] == reviewer, "reviewer_changed")
        value = deepcopy(prior)
    value.update(reviewer=reviewer, independent_observer=True)
    selected = set(checks or value["checks"])
    _require(selected <= set(value["checks"]), "unknown_required_check")
    for key, item in value["checks"].items():
        if key not in selected or template["checks"][key]["status"] == "verified":
            continue
        status = ask(f"{key}: observed / pending / rejected [pending]: ").strip() or "pending"
        _require(status in {"observed", "pending", "rejected"}, "invalid_review_status")
        note, refs = "", []
        if status != "pending":
            note = ask("Describe what you actually observed (not an expected result): ").strip()
            paths = [p.strip() for p in ask("Evidence file paths within this sealed capture (comma-separated): ").split(",") if p.strip()]
            _require(len(note) >= 20 and paths and len(paths) == len(set(paths)), "explicit_observation_and_evidence_required")
            for path in paths:
                _require(path in evidence, "review_evidence_not_in_sealed_capture")
                refs.append({"path": path, "sha256": evidence[path]})
        item.update(status=status, observation=note, evidence=refs)
    _validate_review(template, value, evidence, require_complete=False)
    return value


def _validate_review(template, review, evidence, *, require_complete):
    _require(set(review) == set(template), "review_fields_changed")
    for key in set(template) - {"checks", "reviewer", "independent_observer"}:
        _require(review.get(key) == template[key], "review_evidence_binding_changed")
    _require(isinstance(review["reviewer"], str) and review["reviewer"].strip()
             and review["reviewer"] != template["capture_operator"] and review["independent_observer"] is True,
             "independent_reviewer_required")
    _require(set(review["checks"]) == set(template["checks"]), "review_required_checks_changed")
    for key, item in review["checks"].items():
        expected = template["checks"][key]
        if expected["status"] == "verified":
            _require(item == expected, "automatic_check_changed")
            continue
        _require(set(item) == {"status", "observation", "evidence"} and item["status"] in {"pending", "observed", "rejected"},
                 "review_check_invalid")
        if require_complete:
            _require(item["status"] == "observed", "runtime_checks_still_pending_or_rejected:" + key)
        if item["status"] != "pending":
            _require(isinstance(item["observation"], str) and len(item["observation"].strip()) >= 20
                     and isinstance(item["evidence"], list) and item["evidence"], "review_observation_missing")
            for ref in item["evidence"]:
                _require(set(ref) == {"path", "sha256"} and evidence.get(ref["path"]) == ref["sha256"],
                         "review_evidence_not_in_sealed_capture")


def issue(root, review_path, output, *, manifest=None, locks=None, existing=None):
    """Write a new consumable registry only after every required observation."""
    from ..runtime.id24_backend import runtime_admission
    from .runtime import verify_runtime
    root, manifest, binding, receipt, evidence, template = _inspect(root, manifest=manifest, locks=locks)
    review = read_json(review_path)
    _validate_review(template, review, evidence, require_complete=True)
    qualification = {"schema": "agentbench.id24.runtime-qualification.v1", "case_id": template["case_id"],
                     "binding_sha256": template["binding_sha256"], "implementation_sha256": template["implementation_sha256"],
                     "status": "passed", "physical_reset_count": 1, "expert_action_count": 0, "model_call_count": 0,
                     "checks": {k: True for k in binding["required_qualification_checks"]},
                     "evidence": {"root": str(root), "manifest_sha256": template["capture_manifest_sha256"],
                                  "review": str(Path(review_path).resolve()), "review_sha256": file_sha(review_path),
                                  "reviewer": review["reviewer"], "source_receipt_sha256": fingerprint(receipt)}}
    if binding.get("initialization_contract"):
        qualification["initialization_contract"] = binding["initialization_contract"]
    verify_runtime(binding, qualification)
    registry = {"schema": "agentbench.id24.runtime-qualifications.v1", "cases": {}}
    if existing:
        registry = deepcopy(read_json(existing))
        _require(registry.get("schema") == "agentbench.id24.runtime-qualifications.v1"
                 and isinstance(registry.get("cases"), dict), "existing_qualification_registry_invalid")
        records = {c["case_id"]: c for c in manifest["cases"]}
        for key, row in registry["cases"].items():
            _require(key in records and row.get("case_id") == key, "existing_qualification_case_invalid")
            runtime_admission(records[key], locks=locks, qualifications={"cases": {key: row}})
            proof = row.get("evidence", {})
            prior_root, prior_review = Path(proof["root"]), Path(proof["review"])
            _require(file_sha(prior_root / "EVIDENCE_MANIFEST.json") == proof["manifest_sha256"]
                     and file_sha(prior_review) == proof["review_sha256"], "existing_qualification_evidence_changed")
            _, _, _, _, prior_evidence, prior_template = _inspect(prior_root, manifest=manifest, locks=locks)
            _require(prior_template["case_id"] == key, "existing_qualification_evidence_case_changed")
            _validate_review(prior_template, read_json(prior_review), prior_evidence, require_complete=True)
    _require(template["case_id"] not in registry["cases"], "qualification_case_already_exists")
    registry["cases"][template["case_id"]] = qualification
    write_new(Path(output), registry)
    return registry


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    for name in ("capture", "template", "review", "issue"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--manifest", type=Path, default=contract("scenes/unibench-id24-v1.json"))
        cmd.add_argument("--execution-locks", type=Path)
        cmd.add_argument("--output", type=Path, required=True)
        if name != "capture":
            cmd.add_argument("--capture", type=Path, required=True)
    capture = sub.choices["capture"]
    capture.add_argument("--case", required=True)
    capture.add_argument("--machine", type=Path, default=project_root() / "configs/machine.json")
    capture.add_argument("--gpu", type=int, default=0)
    capture.add_argument("--steps", type=int, default=2)
    capture.add_argument("--operator", required=True)
    review = sub.choices["review"]
    review.add_argument("--reviewer", required=True)
    review.add_argument("--prior", type=Path)
    review.add_argument("--check", action="append")
    sub.choices["issue"].add_argument("--review", type=Path, required=True)
    sub.choices["issue"].add_argument("--existing", type=Path)
    args = parser.parse_args(argv)
    from .manifest import load_manifest, resolve_cases
    manifest = load_manifest(args.manifest)
    common = dict(manifest=manifest, locks=args.execution_locks)
    if args.operation == "capture":
        from ..config import load_machine
        from .oracle import ID24SnapshotOracle
        from .qualification import capture_reset
        selected = [c for c in resolve_cases(manifest) if c.id24_record["case_id"] == args.case]
        _require(len(selected) == 1, "capture_requires_one_frozen_case")
        callback = hold_probe(steps=args.steps, operator=args.operator)
        machine = load_machine(args.machine, project_root())
        result = capture_reset(selected[0], machine, args.output, gpu=args.gpu, locks=args.execution_locks,
                               oracle_factory=lambda: ID24SnapshotOracle(manifest, machine.asset_geometry),
                               probe_callback=callback)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["status"] == "initialization_captured" else 2
    if args.operation == "template":
        value = review_template(args.capture, **common)
    elif args.operation == "review":
        value = collect_review(args.capture, reviewer=args.reviewer, prior=read_json(args.prior) if args.prior else None,
                               checks=args.check, **common)
    else:
        issue(args.capture, args.review, args.output, existing=args.existing, **common)
        print(str(args.output))
        return 0
    write_new(args.output, value)
    print(str(args.output))
    return 0


if __name__ == "__main__":
    sys.exit(main())
