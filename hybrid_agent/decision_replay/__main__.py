"""Unified, explicit stage CLI. No command silently starts a full campaign."""

import argparse
import json
from pathlib import Path
import sys
import time
import traceback

from .common import write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build-cases")
    build.add_argument("--inventory", required=True)
    build.add_argument("--out", required=True)
    validate = sub.add_parser("validate-cases")
    validate.add_argument("--release", required=True)
    validate.add_argument("--out", required=True)
    publish = sub.add_parser("publish-cases")
    publish.add_argument("--release", required=True)
    publish.add_argument("--validation", required=True)
    diagnostics = sub.add_parser("attach-diagnostics")
    diagnostics.add_argument("--release", required=True)
    diagnostics.add_argument("--pilot-index", required=True)
    prepare = sub.add_parser("prepare-case")
    prepare.add_argument("--release", required=True)
    prepare.add_argument("--case-id", required=True)
    prepare.add_argument("--run-root", required=True)
    prepare.add_argument("--repeat", type=int, default=1)
    prepare.add_argument("--reuse-pilot")
    prepare.add_argument("--reexecute", action="store_true")
    execute = sub.add_parser("run-case")
    execute.add_argument("--release")
    execute.add_argument("--case-id")
    execute.add_argument("--run-root")
    execute.add_argument(
        "--condition", choices=["blank", "gt", "archived", "lingbot_va", "motus", "ctrl_world", "pelican"]
    )
    execute.add_argument("--repeat", type=int, default=1)
    execute.add_argument("--preparation")
    execute.add_argument("--reuse-pilot")
    execute.add_argument("--reuse-condition")
    execute.add_argument("--reexecute", action="store_true")
    execute.add_argument("--send", action="store_true")
    execute.add_argument("--execute", action="store_true")
    execute.add_argument("--generation-config")
    execute.add_argument("--collect", metavar="STAGE")
    summary = sub.add_parser("summarize")
    summary.add_argument("--run-root", required=True)
    summary.add_argument("--out", required=True)
    audit = sub.add_parser("audit-isolation")
    audit.add_argument("--release", required=True)
    audit.add_argument("--out", required=True)
    args = parser.parse_args()
    try:
        from .cases import build_cases, publish_cases, validate_cases

        if args.command == "build-cases":
            result = build_cases(args.inventory, args.out)
        elif args.command == "validate-cases":
            result = validate_cases(args.release, args.out)
        elif args.command == "publish-cases":
            result = publish_cases(args.release, args.validation)
        elif args.command == "attach-diagnostics":
            from .cases import attach_diagnostics

            result = attach_diagnostics(args.release, args.pilot_index)
        elif args.command == "prepare-case":
            from .pipeline import prepare_case

            result = prepare_case(
                args.release, args.case_id, args.run_root, args.repeat, args.reuse_pilot, args.reexecute
            )
        elif args.command == "run-case":
            from .common import require
            from .pipeline import collect_case, fresh_case, run_case

            if args.collect:
                result = collect_case(args.collect)
            else:
                require(
                    all([args.release, args.case_id, args.run_root, args.condition, args.preparation]),
                    "run-case requires release, case, run, condition and preparation",
                )
                if args.reuse_pilot:
                    require(args.reuse_condition, "--reuse-condition required for explicit evidence selection")
                    result = run_case(
                        args.release,
                        args.case_id,
                        args.run_root,
                        args.condition,
                        args.repeat,
                        args.preparation,
                        args.reuse_pilot,
                        args.reuse_condition,
                        args.reexecute,
                    )
                else:
                    require(
                        not args.reexecute,
                        "--reexecute uses an explicit reused response; fresh execution uses --send --execute",
                    )
                    result = fresh_case(
                        args.release,
                        args.case_id,
                        args.run_root,
                        args.condition,
                        args.repeat,
                        args.preparation,
                        args.send,
                        args.execute,
                        args.generation_config,
                    )
        elif args.command == "summarize":
            from .pipeline import summarize

            result = summarize(args.run_root, args.out)
        else:
            from .acceptance import audit_isolation

            result = audit_isolation(args.release, args.out)
        print(json.dumps(result, ensure_ascii=False))
        return 0 if result.get("passed", True) or result.get("status", "").endswith("submitted") else 2
    except Exception as exc:
        failure = {
            "status": "engineering_gap",
            "error": str(exc),
            "exception_type": type(exc).__name__,
            "traceback": traceback.format_exc(),
            "created_unix": time.time(),
        }
        stage = None
        if getattr(args, "collect", None):
            stage = Path(args.collect)
        elif getattr(args, "run_root", None) and getattr(args, "case_id", None):
            from .pipeline import stage_path

            condition = "prepare" if args.command == "prepare-case" else args.condition
            stage = stage_path(args.run_root, args.case_id, condition, args.repeat)
        if stage and stage.is_dir() and "pyrualean_decision_replay/runs/" in str(stage):
            write(stage / f"failure_{time.time_ns()}.json", failure)
        print(json.dumps({k: v for k, v in failure.items() if k != "traceback"}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
