"""Publish a frozen call-level catalogue without copying source media."""

import collections
import json
from pathlib import Path
import time

from .binding import resolve_consumer
from .common import (
    ReplayError,
    code_identity,
    file_ref,
    object_sha,
    read,
    references,
    require,
    rows,
    safe_id,
    verify,
    write,
)

SCHEMA = "pyrualean.decision_replay.case.v1"
EXPECTED = {"ID": 722, "OOD": 2219, "REC": 555}


def build_cases(inventory, out, population=None):
    inventory, out = Path(inventory), Path(out).absolute()
    require(not out.exists(), "Release identity already exists; preserve it and use a new staging identity")
    inputs = {
        name: file_ref(inventory / name)
        for name in ("calls.jsonl", "decision_groups.json", "freeze.json", "episodes.jsonl")
    }
    calls = list(rows(inventory / "calls.jsonl"))
    episodes = {e["identity"]: e for e in rows(inventory / "episodes.jsonl")}
    frozen_groups = read(inventory / "decision_groups.json")
    candidates = [c for c in calls if c.get("successful_consumer")]
    expected = {"frozen_calls": 3573, "candidates": 3496, "candidate_strata": EXPECTED}
    if population is not None:
        expected = read(population)
        require(expected["inventory_inputs"] == inputs, "Population contract binds a different inventory")
        require(expected["selection_uses_model_outcomes"] is False, "Outcome-selected population is forbidden")
    require(
        len(calls) == expected["frozen_calls"] and len(candidates) == expected["candidates"],
        "Frozen population count changed",
    )
    require(
        dict(collections.Counter(c["stratum"] for c in candidates)) == expected["candidate_strata"],
        "Frozen population strata changed",
    )
    require(len({c["case_id"] for c in calls}) == len(calls), "Duplicate call identity")
    out.mkdir(parents=True)
    source_refs = {}

    def add(item):
        if not item:
            return
        key = (item["path"], item["sha256"])
        source_refs[key] = {k: item[k] for k in ("path", "sha256", "bytes", "byte_size") if k in item}

    for item in inputs.values():
        add(item)
    for item in references(read(inventory / "freeze.json")):
        add(item)
    discovered = {}

    def discover(path):
        path = str(path)
        if path not in discovered:
            discovered[path] = file_ref(path) if Path(path).is_file() else None
        add(discovered[path])
        return discovered[path]

    index, coverage, corrections, unresolved, group_rows = {}, [], [], [], {}
    for call in calls:
        require(call["case_id"] == call["identity"] + "__" + call["forecast_id"], "Unstable case ID")
        if not call.get("successful_consumer"):
            coverage.append(
                {
                    "case_id": call["case_id"],
                    "stratum": call["stratum"],
                    "candidate": False,
                    "reason": "no_successful_panel_delivery_in_frozen_inventory",
                    "inventory_gaps": call["gaps"],
                    "available": call["available"],
                    "text_only_consumer": call.get("text_only_consumer"),
                }
            )
            continue
        episode = episodes[call["identity"]]
        ep = Path(call["directory"]).parents[1]
        gap_rows = [{"stage": "cpu_input", "code": g} for g in call["gaps"]]
        for item in references({"call": call, "episode": episode}):
            add(item)
        try:
            consumer, loc, correction = resolve_consumer(call)
            consumption = {
                "qualified": True,
                "consumer": consumer,
                "positions": loc,
                "binding_method": "tool_call_id + forecast-labelled ordered filename + position + SHA",
                "original_inventory_consumer": call["successful_consumer"],
                "correction": correction,
            }
            if correction:
                corrections.append({"case_id": call["case_id"], **correction})
            # Every history image is a checked read-only reference, not copied into each case.
            for item in references(read(consumer["request"]["path"])["request"]):
                add(item)
            for item in references(consumption):
                add(item)
            group_id = consumer["decision_group_id"]
        except ReplayError as exc:
            consumption = {
                "qualified": False,
                "error": str(exc),
                "original_inventory_consumer": call["successful_consumer"],
            }
            gap_rows.append({"stage": "consumption", "code": "exact_consumer_unresolved", "detail": str(exc)})
            unresolved.append(call["case_id"])
            group_id = call["successful_consumer"]["decision_group_id"]
        source_files = {}
        for name in ("prediction.npy", "time.npz", "service/metadata.json"):
            source_files[name] = discover(Path(call["directory"]) / name)
            if source_files[name] is None:
                gap_rows.append({"stage": "condition_input", "code": "missing_" + name})
        spec = read(ep / "effective_case_spec.json")
        for item in references(spec):
            add(item)
        runtime_lock = discover(spec["runtime_lock_path"]) if spec.get("runtime_lock_path") else None
        measured = read(ep / "dataset_input_verified.json")
        native_imports = {key: discover(path) for key, path in measured.get("native_imports", {}).items()}
        # Preserve declared versions separately from the current pipeline checkout.
        versions = {
            k: episode.get(k) for k in ("source_export", "source_commit", "sim_root", "sim_commit", "seed", "receipt")
        }
        versions.update(
            runtime_lock=runtime_lock,
            native_imports=native_imports,
            task_spec=episode["files"].get("effective_case_spec.json"),
            native_entry=episode["files"].get("native_optional_entry.json"),
            source_assembly=episode["files"].get("source_assembly.json"),
        )
        stages = {
            "catalogue_candidate": True,
            "frozen_cpu_trace_complete": call["cpu_trace_complete"],
            "exact_consumption_bound": consumption["qualified"],
            "physical_restoration": "not_qualified_by_catalogue",
            "A0_label": "not_executed",
            "GT": "not_qualified_by_catalogue",
            "condition_execution": "not_executed",
        }
        case = {
            "schema": SCHEMA,
            "case_id": call["case_id"],
            "episode_identity": call["identity"],
            "forecast_id": call["forecast_id"],
            "task": call["task"],
            "stratum": call["stratum"],
            "case_key": call["case_key"],
            "decision_group_id": group_id,
            "inventory_decision_group_id": call["successful_consumer"]["decision_group_id"],
            "cluster_id": call["identity"],
            "source_call": call,
            "source_versions": versions,
            "source_episode": episode,
            "source_files": source_files,
            "consumption": consumption,
            "anchor": {
                "snapshot": call.get("snapshot"),
                "payloads": call.get("snapshot_payloads"),
                "step": call["anchor_step"],
                "clock": call.get("snapshot_clock"),
                "snapshot_hash": call["snapshot_hash"],
                "serialization_failures": call.get("snapshot_failures", []),
            },
            "t0": {
                "source": source_files["prediction.npy"],
                "index": 0,
                "status": "archived_real_t0_requires_restore_readback",
                "camera_order": ["cam_head", "cam_left_wrist", "cam_right_wrist"],
            },
            "A0": {
                "plan_id": call["plan_id"],
                "npz": call["files"].get("plan.npz"),
                "json": call["files"].get("plan.json"),
                "controls": call.get("plan_coverage", {}).get("covered_controls"),
                "control_dt_s": measured.get("control_dt_s"),
                "covered_s": call["covered_s"],
                "visible_timestamps_s": call["timestamps_s"],
                "time": source_files["time.npz"],
                "hidden_tail_semantics": call.get("plan_coverage"),
                "label": "not_executed",
            },
            "scoring": {
                "native_task": versions["task_spec"],
                "native_imports": native_imports,
                "local_protocol": None,
                "status": "freeze_task_specific_local_protocol_before_new_model_output",
                "full_episode_and_local_are_separate": True,
            },
            "qualification": stages,
            "gaps": gap_rows,
            "effect_interpretation": (
                "Replace only this forecast while holding all other forecasts "
                "in the consumer request fixed; cluster inference by episode."
            ),
        }
        path = out / "cases" / (safe_id(call["case_id"]) + ".json")
        write(path, case)
        ref = file_ref(path)
        index[call["case_id"]] = {
            "relative_path": str(path.relative_to(out)),
            "sha256": ref["sha256"],
            "bytes": ref["bytes"],
            "stratum": call["stratum"],
            "episode_identity": call["identity"],
            "decision_group_id": group_id,
        }
        coverage.append(
            {
                "case_id": call["case_id"],
                "stratum": call["stratum"],
                "candidate": True,
                "cpu_trace_complete": call["cpu_trace_complete"],
                "binding_qualified": consumption["qualified"],
                "decision_group_id": group_id,
                "gaps": gap_rows,
            }
        )
        group = group_rows.setdefault(
            group_id,
            {
                "decision_group_id": group_id,
                "episode_identity": call["identity"],
                "stratum": call["stratum"],
                "case_ids": [],
                "anchor_steps": [],
            },
        )
        group["case_ids"].append(call["case_id"])
        group["anchor_steps"].append(call["anchor_step"])
        if len(index) % 250 == 0:
            print(json.dumps({"stage": "build-cases", "cases": len(index)}), flush=True)
    for group in group_rows.values():
        group["same_anchor_step"] = len(set(group["anchor_steps"])) == 1
    write(out / "index.json", index)
    write(out / "decision_groups.json", list(group_rows.values()))
    write(out / "binding_corrections.json", corrections)
    with (out / "coverage.jsonl").open("x") as stream:
        for item in coverage:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    with (out / "source_refs.jsonl").open("x") as stream:
        for item in sorted(source_refs.values(), key=lambda x: (x["path"], x["sha256"])):
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    summary = {
        "frozen_calls": len(calls),
        "candidates": len(index),
        "candidate_strata": expected["candidate_strata"],
        "coverage_only": len(calls) - len(index),
        "frozen_cpu_complete": sum(c["cpu_trace_complete"] for c in candidates),
        "frozen_cpu_incomplete": [c["case_id"] for c in candidates if not c["cpu_trace_complete"]],
        "inventory_decision_groups": len(frozen_groups),
        "inventory_joint_groups": sum(len(g["case_ids"]) > 1 for g in frozen_groups),
        "resolved_decision_groups": len(group_rows),
        "resolved_joint_groups": sum(len(g["case_ids"]) > 1 for g in group_rows.values()),
        "resolved_joint_calls": sum(len(g["case_ids"]) for g in group_rows.values() if len(g["case_ids"]) > 1),
        "binding_corrections": len(corrections),
        "unresolved_bindings": unresolved,
        "unique_source_refs": len(source_refs),
        "source_media_copied": False,
        "publication_is_not_physical_qualification": True,
    }
    write(out / "coverage_summary.json", summary)
    lock = {
        "schema": "pyrualean.decision_replay.release.v1",
        "release_id": out.name,
        "created_unix": time.time(),
        "inputs": inputs,
        "frozen_inventory": read(inventory / "freeze.json"),
        "pipeline_code": code_identity(),
        "index": file_ref(out / "index.json"),
        "coverage": file_ref(out / "coverage.jsonl"),
        "source_refs": file_ref(out / "source_refs.jsonl"),
        "decision_groups": file_ref(out / "decision_groups.json"),
        "binding_corrections": file_ref(out / "binding_corrections.json"),
        "summary": summary,
        "source_mutations": 0,
        "definition": "one successful-panel forecast invocation = one candidate case",
    }
    if population is not None:
        lock["population_contract"] = file_ref(population)
    write(out / "release.json", lock)
    return summary


def validate_cases(release, out, verify_sources=True):
    root = Path(release)
    lock = read(root / "release.json")
    for key in ("index", "coverage", "source_refs", "decision_groups", "binding_corrections"):
        verify(lock[key])
    index = read(root / "index.json")
    coverage = list(rows(root / "coverage.jsonl"))
    expected = lock["summary"]
    require(
        len(index) == expected["candidates"] and len(coverage) == expected["frozen_calls"],
        "Release counts incorrect",
    )
    require(len({x["case_id"] for x in coverage}) == expected["frozen_calls"], "Duplicate coverage ID")
    if lock.get("population_contract"):
        verify(lock["population_contract"])
        contract = read(lock["population_contract"]["path"])
        require(contract["inventory_inputs"] == lock["inputs"], "Population inventory binding changed")
        for key in ("frozen_calls", "candidates", "candidate_strata"):
            require(contract[key] == expected[key], "Population contract differs from release summary")
    else:
        require(expected["candidates"] == 3496 and expected["frozen_calls"] == 3573, "Legacy population changed")
    failures, checks = [], 0
    for case_id, item in index.items():
        path = root / item["relative_path"]
        verify({**item, "path": str(path)})
        case = read(path)
        require(case["case_id"] == case_id and case["schema"] == SCHEMA, "Invalid case identity/schema")
        require(case_id == case["episode_identity"] + "__" + case["forecast_id"], "Case identity no longer stable")
    if verify_sources:
        for item in rows(root / "source_refs.jsonl"):
            try:
                verify(item)
            except (ReplayError, OSError) as exc:
                failures.append({"reference": item, "error": str(exc)})
            checks += 1
            if checks % 5000 == 0:
                print(
                    json.dumps({"stage": "validate-cases", "source_checks": checks, "failures": len(failures)}),
                    flush=True,
                )
    gaps_by_case = {}
    failed = {(x["reference"]["path"], x["reference"]["sha256"]): x for x in failures}
    for case_id, item in index.items():
        case = read(root / item["relative_path"])
        refs = list(references(case))
        spec = case["source_versions"].get("task_spec")
        if spec and Path(spec["path"]).is_file():
            refs.extend(references(read(spec["path"])))
        hits = [failed[(r["path"], r["sha256"])] for r in refs if (r["path"], r["sha256"]) in failed]
        gaps_by_case[case_id] = {
            "source_integrity_passed": not hits and verify_sources,
            "source_gaps": list({object_sha(x): x for x in hits}.values()),
            "declared_gaps": case["gaps"],
        }
    gap_path = Path(out).with_name(Path(out).stem + ".case_gaps.json")
    write(gap_path, gaps_by_case)
    result = {
        "schema": "pyrualean.decision_replay.validation.v1",
        "release": file_ref(root / "release.json"),
        "passed": not failures and verify_sources,
        "catalogue_structure_passed": True,
        "source_verification_performed": verify_sources,
        "source_refs_checked": checks,
        "source_failures": failures,
        "case_gaps": file_ref(gap_path),
        "source_integrity_affected_cases": [k for k, v in gaps_by_case.items() if v["source_gaps"]],
        "publication_qualified": True,
        "all_sources_integrity_passed": not failures and verify_sources,
        "summary": lock["summary"],
        "created_unix": time.time(),
        "scope": "catalogue integrity and readability only; not physics or VLM admission",
    }
    write(out, result)
    return result


def publish_cases(release, validation):
    root = Path(release)
    result = read(validation)
    require(result["release"] == file_ref(root / "release.json"), "Validation targets another release")
    require(
        result["catalogue_structure_passed"] and result["source_verification_performed"],
        "Full catalogue validation required",
    )
    verify(result["case_gaps"])
    require(
        len(read(result["case_gaps"]["path"])) == result["summary"]["candidates"],
        "Per-case source gaps are incomplete",
    )
    publication = {
        "schema": "pyrualean.decision_replay.publication.v1",
        "release": result["release"],
        "validation": file_ref(validation),
        "case_gaps": result["case_gaps"],
        "created_unix": time.time(),
        "pipeline_code": code_identity(),
        "catalogue_qualified": True,
        "all_source_integrity_passed": result["all_sources_integrity_passed"],
        "source_integrity_affected_cases": result["source_integrity_affected_cases"],
        "physical_and_condition_qualification_inherited": False,
        "note": (
            "All candidates retained. Failed source references are explicit per-case "
            "execution blockers, not removed cases."
        ),
    }
    write(root / "publication.json", publication)
    return publication


def attach_diagnostics(release, pilot_index):
    """Append historical restoration findings without changing the frozen candidates."""
    root = Path(release)
    index = read(root / "index.json")
    pilot = read(pilot_index)
    observations = {}
    for point in pilot["points"]:
        for case_id, source in zip(point["case_ids"], point["source_forecast"]):
            require(case_id in index, "Historical diagnostic is outside this release")
            case = read(root / index[case_id]["relative_path"])
            verify(source)
            require(
                source["sha256"] == case["source_call"]["files"]["request.json"]["sha256"],
                "Diagnostic forecast differs",
            )
            observations[case_id] = {
                "historical_point": point,
                "historical_physics_qualified": point["qualification"].get("passed") is True,
                "observed_A0_local_success": point.get("observed_local_success"),
                "current_decision_group_id": case["decision_group_id"],
                "inventory_decision_group_id": case["inventory_decision_group_id"],
                "execution_qualification_transferred": False,
            }
    document = {
        "release": file_ref(root / "release.json"),
        "source": file_ref(pilot_index),
        "cases": observations,
        "policy": (
            "Retain all cases. Drift, incomplete restoration, early terminal "
            "and undefined local labels remain diagnostic."
        ),
        "pipeline_code": code_identity(),
    }
    write(root / "physical_diagnostics_v1.json", document)
    return {
        "attached_cases": len(observations),
        "historically_unqualified": sum(not x["historical_physics_qualified"] for x in observations.values()),
        "path": str(root / "physical_diagnostics_v1.json"),
    }
