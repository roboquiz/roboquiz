"""agentbench run | report | doctor | id24  (the e²RUA episode engine; most users want the ``e2rua`` CLI)"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["id24"]:
        from .id24.cli import main as id24_main

        return id24_main(argv[1:])
    if argv[:1] == ["doctor"]:
        # Hand every doctor option through unchanged (argparse REMAINDER drops
        # leading --options inside subcommands).
        from .doctor import main as doctor_main

        return doctor_main(argv[1:])
    parser = argparse.ArgumentParser(
        prog="agentbench",
        description=__doc__,
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run or resume all episodes of a run config")
    run.add_argument("--config", required=True, help="run config JSON")
    run.add_argument(
        "--share-gpu",
        action="store_true",
        help="explicit runtime GPU sharing; preserves the saved experiment config",
    )
    run.add_argument(
        "--rerun-infra",
        action="store_true",
        help="rerun layouts whose latest attempt is infra_error",
    )
    run.add_argument(
        "--only",
        nargs="*",
        metavar="TASK/LAYOUT",
        help="restrict to these task/layout pairs",
    )
    report = sub.add_parser("report", help="rebuild summary.json/summary.csv for a run")
    report.add_argument("--run", required=True, type=Path, help="run directory")
    doctor = sub.add_parser(
        "doctor", help="check machine paths, GPUs and model endpoints"
    )
    doctor.add_argument("rest", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)

    if args.command == "doctor":
        from .doctor import main as doctor_main

        return doctor_main(args.rest)
    if args.command == "report":
        from .report import summary_lines, write_summary

        summary = write_summary(args.run)
        print("\n".join(summary_lines(summary)))
        return 0
    from .config import ConfigError, load_run_config
    from .runner import RunLocked, run_batch

    try:
        result = run_batch(
            load_run_config(args.config), rerun_infra=args.rerun_infra,
            only=args.only, share_gpu=args.share_gpu,
        )
    except (ConfigError, RunLocked) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    from .report import summary_lines

    print("\n".join(summary_lines(result["summary"])))
    print(
        json.dumps(
            {k: v for k, v in result.items() if k != "summary"}, ensure_ascii=False
        )
    )
    return 0
