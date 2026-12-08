"""Inspect and freeze ID24 inputs, question contracts and dispatch plans offline."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from ..datapaths import contract
from ..compat import project_root
from ..storage import file_sha, read_json, seal_directory, write_new
from .manifest import load_manifest, release_of, slot_label
from .planning import canonical_candidate, make_plan, run_config_from_plan
from .questions import BANK_PATH, build_questions, load_question_bank
from .runtime import resolve_runtime
from .instructions import model_instruction
from .process import build_process_catalog


def inspect_release(manifest, *, include_questions=False):
    from .execution_locks import REGISTRY_PATH, load_execution_registry
    registry = load_execution_registry() if REGISTRY_PATH.exists() else None
    rows = []
    for case in manifest["cases"]:
        questions = build_questions(case)
        runtime = resolve_runtime(case)
        process = build_process_catalog(case)
        locked = None
        if registry is not None:
            entry = registry["cases"].get(case["case_id"], {})
            locked = registry["locks"].get(entry.get("lock_id"), {})
        row = dict(
            case_id=case["case_id"], task_name=case["task_name"],
            layout_id=case["layout_id"], instruction=model_instruction(case)["text"],
            source_directory=case["source_directory"],
            source_layout_sha256=case.get("layout_sha256"),
            initialization_sha256=case["initialization_sha256"],
            question_count=len(questions["public_questions"]),
            source_reference_count=sum(r["source_reference_status"] == "available" for r in questions["private_items"]),
            process_policy=questions["process_contract"]["policy"],
            process_slots=len(process["slots"]),
            runtime_family=runtime["family"],
            runtime_missing_inputs=runtime["missing_input_names"],
            runtime_source_lock_available=bool(locked and locked.get("status") == "source_lock_ready"),
            runtime_source_blockers=(locked or {}).get("blockers", []),
            physical_qualification="not_verified", dispatch_ready=False,
        )
        if include_questions:
            row["questions"] = questions
        rows.append(row)
    return dict(
        schema="agentbench.id24.release-inspection.v1", scene_manifest_sha256=manifest["sha256"],
        question_bank_sha256=file_sha(BANK_PATH),
        execution_registry_sha256=registry["sha256"] if registry else None,
        counts=dict(tasks=24, cases=120, questions=sum(r["question_count"] for r in rows),
                    source_references=sum(r["source_reference_count"] for r in rows),
                    process_slots=sum(r["process_slots"] for r in rows),
                    runtime_families=dict(Counter(r["runtime_family"] for r in rows))),
        source_inventory_valid=True, formal_runtime_ready=False,
        model_calls=0, physical_steps=0, cases=rows,
    )


def export_questions(manifest, destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "private").mkdir(mode=0o700)
    index = []
    for case in manifest["cases"]:
        compiled = build_questions(case)
        process = build_process_catalog(case)
        name = f"{case['task_name']}/{slot_label(release_of(case), case['layout_id'])}.json"
        public = dict(schema="agentbench.id24.public-questions.v1", case_id=case["case_id"],
                      instruction=model_instruction(case)["text"],
                      questions=compiled["public_questions"], dispatch_ready=False)
        if process["applicable"]:
            public["process"] = {k: process[k] for k in ("question", "answer_template")}
            public["process"]["stage_catalogue"] = process["stage_catalogue"]
        write_new(destination / "public" / name, public)
        write_new(destination / "private" / name, {
            **{k: v for k, v in compiled.items() if k != "public_questions"},
            "process_catalogue": process,
        })
        index.append(dict(case_id=case["case_id"], public=f"public/{name}", private=f"private/{name}",
                          questions=len(public["questions"]), process_slots=len(process["slots"]), dispatch_ready=False))
    write_new(destination / "index.json", dict(schema="agentbench.id24.question-bundle.v1",
              scene_manifest_sha256=manifest["sha256"], cases=index, model_calls=0,
              note="Static source preparation. Actual reset references and eligibility must be bound before dispatch."))
    seal_directory(destination)
    return dict(path=str(destination), cases=120, questions=sum(r["questions"] for r in index),
                process_slots=sum(r["process_slots"] for r in index), model_calls=0)


def verify_release_readiness(manifest, inspection, *, locks=None, qualifications=None):
    """Read-only source admission; explicit strict qualifications are optional."""
    from ..runtime.id24_backend import launch_description, runtime_admission
    from .execution_locks import load_execution_registry
    registry = load_execution_registry(locks) if locks else load_execution_registry()
    receipts = read_json(qualifications) if qualifications is not None else None
    index = {row["case_id"]: row for row in inspection["cases"]}
    for case in manifest["cases"]:
        row = index[case["case_id"]]
        try:
            runtime = runtime_admission(case, locks=registry, qualifications=receipts)
            launch_description(case, runtime)
        except (ValueError, OSError, KeyError, TypeError) as error:
            row.update(physical_qualification="not_verified", dispatch_ready=False,
                       admission_blocker=str(error))
        else:
            physical = runtime["receipt"].get("admission_basis") == "physical_qualification"
            row.update(physical_qualification="verified" if physical else "not_required", dispatch_ready=True,
                       admission_receipt=runtime["receipt"])
    inspection["formal_runtime_ready"] = all(row["dispatch_ready"] for row in inspection["cases"])
    inspection["readiness_checked"] = True
    return inspection


def task_policies(manifest):
    bank = load_question_bank()
    policies = {}
    for case in manifest["cases"]:
        task = case["task_name"]
        process = bank["tasks"][task]["process_vqa"]
        # The bank uses a closed explicit policy, never inference from answer availability.
        policies_by_name = {
            "case_program_native": True,
            "not_applicable_no_defined_subtasks": False,
            "not_applicable_changed_semantics_or_no_defined_subtasks": False,
        }
        if process not in policies_by_name:
            raise ValueError("Unknown frozen process policy: " + str(process))
        applicable = policies_by_name[process]
        policies[task] = dict(process_applicable=applicable,
                              partial_score_available=bool(case["scoring"].get("native_partial_score")))
    return policies


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["process-vqa"]:
        from .process_cli import main as process_main
        return process_main(argv[1:])
    if argv[:1] == ["runtime-qualification"]:
        from .runtime_qualification import main as qualification_main
        return qualification_main(argv[1:])
    if argv[:1] == ["qualification-batch"]:
        from .batch_qualification import main as batch_main
        return batch_main(argv[1:])
    root = project_root()
    parser = argparse.ArgumentParser(
        prog="agentbench id24", description=__doc__,
        epilog="Additional commands: process-vqa --help; runtime-qualification --help; qualification-batch --help")
    parser.add_argument("--manifest", type=Path, default=contract("scenes/unibench-id24-v1.json"))
    sub = parser.add_subparsers(dest="operation", required=True)
    inspect = sub.add_parser("inspect", help="inspect all 120 frozen case and question contracts")
    inspect.add_argument("--output", type=Path)
    validate = sub.add_parser("validate", help="validate source identity without model or simulator calls")
    validate.add_argument("--verify-files", action="store_true", help="read hashes and initial HDF slices of the source files")
    validate.add_argument("--require-ready", action="store_true", help="also require qualified physical execution")
    validate.add_argument("--execution-locks", type=Path)
    validate.add_argument("--qualifications", type=Path)
    validate.add_argument("--output", type=Path)
    plan = sub.add_parser("plan", help="new model 120 cases, or approved historical reuse and supplement")
    plan.add_argument("--candidate", required=True)
    plan.add_argument("--all-new", action="store_true")
    plan.add_argument("--verify-history", action="store_true")
    plan.add_argument("--legacy", type=Path, default=root / "src/agentbench/data/id24.legacy.v1.json")
    plan.add_argument("--output", required=True, type=Path)
    plan.add_argument("--run-config", type=Path)
    plan.add_argument("--model", help="existing model config path, required for --run-config")
    plan.add_argument("--machine", default="configs/machine.json")
    questions = sub.add_parser("questions", help="export public templates and private source references separately")
    questions.add_argument("--output", required=True, type=Path)
    reset = sub.add_parser("check-reset", help="capture one actual native reset with zero model calls")
    reset.add_argument("--case", required=True, help="exact unibench-id24-v1/<task>/ID<n> identity")
    reset.add_argument("--output", required=True, type=Path)
    reset.add_argument("--machine", default="configs/machine.json")
    reset.add_argument("--gpu", type=int, default=0)
    reset.add_argument("--execution-locks", type=Path)
    reset.add_argument("--visual-qualifications", type=Path,
                       help="exact-current-reset visual review store; overrides the machine setting")
    report = sub.add_parser("report", help="reduce derived case scores with fixed five-case and 24-task denominators")
    report.add_argument("--records", required=True, type=Path)
    report.add_argument("--output", required=True, type=Path)
    verified = sub.add_parser("verified-report", help="verify sealed episodes and grading campaigns before aggregating")
    verified.add_argument("--candidate", required=True)
    verified.add_argument("--source-run", action="append", default=[], type=Path)
    verified.add_argument("--process-scores", action="append", default=[], type=Path)
    verified.add_argument("--process-root", action="append", default=[], type=Path,
                          help="output root of 'process-vqa run'; adds every scores/<task>/<layout> directory")
    verified.add_argument("--legacy", type=Path, default=root / "src/agentbench/data/id24.legacy.v1.json")
    verified.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        manifest = load_manifest(args.manifest, verify_files=getattr(args, "verify_files", False))
        if args.operation in {"inspect", "validate"}:
            result = inspect_release(manifest)
            result["source_files_verified"] = getattr(args, "verify_files", False)
            if args.operation == "validate" and args.require_ready:
                result = verify_release_readiness(manifest, result, locks=args.execution_locks,
                                                  qualifications=args.qualifications)
            if args.output:
                write_new(args.output, result)
            if args.operation == "validate" and args.require_ready and not result["formal_runtime_ready"]:
                print(json.dumps(dict(status="blocked", reason="source_bound_runtime_unavailable",
                                      counts=result["counts"], model_calls=0), ensure_ascii=False))
                return 2
        elif args.operation == "plan":
            if args.run_config and not args.model:
                raise ValueError("--model is required with --run-config")
            history = read_json(args.legacy)
            candidate = canonical_candidate(args.candidate)
            if args.model:
                from ..config import load_model_profile
                selected_model = load_model_profile(args.model, root).public()
                for known, model in history.get("candidate_models", {}).items():
                    if model == selected_model and candidate != known:
                        raise ValueError("Selected model has frozen history; use canonical candidate " + known)
            result = make_plan(manifest, candidate=candidate,
                               legacy=None if args.all_new else history,
                               verify_legacy=args.verify_history)
            if args.run_config and result["model_profile_required"] is not None:
                from ..config import load_model_profile
                if load_model_profile(args.model, root).public() != result["model_profile_required"]:
                    raise ValueError("Supplement model configuration differs from the frozen historical candidate")
            try:
                scene_path = str(args.manifest.resolve().relative_to(root.resolve()))
            except ValueError:
                scene_path = str(args.manifest.resolve())
            config = run_config_from_plan(result, name=f"id24-{result['candidate']}-v1", model=args.model,
                                          machine=args.machine, scenes=scene_path) if args.run_config else None
            # Detect collisions before publishing either artifact.
            if args.output.exists() or args.run_config and args.run_config.exists():
                raise ValueError("Plan/config destination already exists")
            write_new(args.output, result)
            if config:
                write_new(args.run_config, config)
        elif args.operation == "questions":
            result = export_questions(manifest, args.output)
        elif args.operation == "verified-report":
            from .reporting import build_verified_report
            from .process_batch import process_scores_dirs
            candidate = canonical_candidate(args.candidate)
            result = build_verified_report(
                manifest, candidate=candidate,
                source_runs=args.source_run,
                process_scores=[*args.process_scores,
                                *(p for root in args.process_root for p in process_scores_dirs(root))],
                legacy=read_json(args.legacy) if candidate in {"deepseek", "gpt"} else None,
                output=args.output,
            )
        elif args.operation == "check-reset":
            from ..config import load_machine
            from .manifest import resolve_cases
            from .qualification import capture_reset
            cases = [c for c in resolve_cases(manifest) if c.id24_record["case_id"] == args.case]
            if len(cases) != 1:
                raise ValueError("--case must select exactly one frozen case")
            from .oracle import ID24SnapshotOracle
            machine = load_machine(args.machine, root)
            result = capture_reset(cases[0], machine, args.output,
                                   gpu=args.gpu, locks=args.execution_locks,
                                   oracle_factory=lambda: ID24SnapshotOracle(
                                       manifest, machine.asset_geometry,
                                       qualification_root=args.visual_qualifications or machine.id24_visual_qualification_root))
            print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
            return 0 if result["status"] == "initialization_captured" else 2
        else:
            from .aggregation import aggregate
            data = read_json(args.records)
            if data.get("scene_manifest_sha256") != manifest["sha256"]:
                raise ValueError("Derived score records belong to a different scene release")
            result = aggregate(manifest, data["records"], task_policies(manifest))
            result["scene_manifest_sha256"] = manifest["sha256"]
            result["diagnostic_only"] = True
            result["leaderboard_eligible"] = False
            result["evidence_status"] = "derived_records_not_yet_verified_against_sealed_grading_campaigns"
            write_new(args.output, result)
        print(json.dumps({k: v for k, v in result.items() if k not in {"cases", "tasks"}},
                         ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (ValueError, OSError, KeyError, TypeError) as error:
        print(json.dumps(dict(status="invalid", reason=str(error), model_calls=0), ensure_ascii=False))
        return 2
