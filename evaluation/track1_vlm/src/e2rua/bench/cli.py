"""e2rua bench: run RoboQuiz Track 1 (the e²RUA benchmark) for any model that has a config file.

  e2rua bench suite                                  the 600 cases (ID/V/S/B/REC x 24 tasks x 5)
  e2rua bench plan   --model SLUG [--settings ID,V]  what a run would do (nothing starts)
  e2rua bench run    --model SLUG --gpus 0,1 [--lanes-per-gpu 2] [--settings ..] [--max-lanes N]
                     [--only TASK[/SLOT] ...] [--limit N]
                                                     queue the model's missing cases and start the lanes
  e2rua bench lanes  status|stop --model SLUG        lane state; stop = finish current episodes, then exit
  e2rua bench store  sync|status [--model SLUG]      index every result, write coverage
  e2rua bench probes --model SLUG [--steps vqa3,process,process14] [--workers 4]
                                                     post-episode probes: VQA v3 bank, C2/C3 (both protocols)
  e2rua bench score  --model SLUG [--model ..] [--version NAME]
                                                     score the given models -> results/boards/NAME
  e2rua bench board  [--model SLUG ..] [--version NAME]
                                                     the leaderboard of every model with results (Markdown + JSON)
  e2rua bench vqa3   build|ask|score [--model SLUG]  the shared VQA v3 bank (advanced)

scripts/run_track1.sh MODEL GPUS runs run -> probes -> score in one go (resumable).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv=None) -> int:
    from agentbench.datapaths import DataMissing
    try:
        return _main(argv)
    except DataMissing as error:
        print(f"e2rua bench: {error}", file=sys.stderr)
        return 1


def _main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="e2rua bench", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("suite", help="show the pinned suite")
    s.add_argument("action", nargs="?", choices=["show", "build"], default="show")
    s.add_argument("--exclusions", help="(maintainers) JSON {case_id: reason} of cases that cannot run")
    st = sub.add_parser("store", help="results store")
    st.add_argument("action", choices=["sync", "status"])
    st.add_argument("--model", action="append")
    st.add_argument("--no-cache", action="store_true")
    for name in ("plan", "run"):
        r = sub.add_parser(name, help="plan / start the episodes of one model")
        r.add_argument("--model", required=True)
        r.add_argument("--settings", default="ID,REC,V,S,B")
        r.add_argument("--gpus", default="")
        r.add_argument("--lanes-per-gpu", type=int, default=3)
        r.add_argument("--max-lanes", type=int)
        r.add_argument("--wait", action="store_true", help="block until every lane has finished")
        r.add_argument("--min-free-mib", type=int, default=8192)
        r.add_argument("--max-infra-retries", type=int, default=3)
        r.add_argument("--port-base", type=int)
        r.add_argument("--include-fallback", action="store_true",
                       help="also run canonical layouts now covered by a fallback layout")
        r.add_argument("--only", nargs="+", metavar="TASK[/SLOT]",
                       help="only these tasks or cases (e.g. cover_blocks/ID1 or a full case id)")
        r.add_argument("--limit", type=int, help="only the first N missing cases")
    ln = sub.add_parser("lanes", help="lane status / stop")
    ln.add_argument("action", choices=["status", "stop"])
    ln.add_argument("--model", required=True)
    lw = sub.add_parser("lane", help=argparse.SUPPRESS)
    lw.add_argument("--model", required=True)
    lw.add_argument("--lane", type=int, required=True)
    lw.add_argument("--gpu", type=int, required=True)
    pr = sub.add_parser("probes", help="post-episode probes of one model")
    pr.add_argument("--model", required=True)
    pr.add_argument("--steps", default="vqa3,process,process14")
    pr.add_argument("--workers", type=int, default=4)
    sc = sub.add_parser("score", help="build the board")
    sc.add_argument("--model", action="append", required=True)
    sc.add_argument("--version", default="e2rua24")
    sc.add_argument("--no-sync", action="store_true")
    bd = sub.add_parser("board", help="leaderboard of every model with results (or the --model ones)")
    bd.add_argument("--model", action="append", default=[])
    bd.add_argument("--version", default="roboquiz600")
    bd.add_argument("--no-sync", action="store_true")
    v3 = sub.add_parser("vqa3", help="shared VQA v3 bank (advanced)")
    v3.add_argument("action", choices=["build", "ask", "score"])
    v3.add_argument("--model")
    v3.add_argument("--workers", type=int, default=4)
    v3.add_argument("--max-calls", type=int)
    v3.add_argument("--from-qualification", nargs="+", type=Path, metavar="DIR",
                    help="(maintainers, build) take each case's scene from its zero-model qualification capture "
                         "(`agentbench id24 qualification-batch --output DIR`) instead of the model runs")
    v3.add_argument("--output", type=Path, help="(build) write the bank to DIR/bank instead of the data package")
    args = p.parse_args(argv)

    if args.cmd == "suite":
        from . import suite
        if args.action == "build":
            exclusions = json.loads(Path(args.exclusions).read_text()) if args.exclusions else None
            value = suite.build(exclusions=exclusions)
            suite.save(value)
        else:
            value = suite.load()
        print(json.dumps(value["counts"]), value["total"], "cases;", "budgets", json.dumps(value["budgets"]))
        return 0
    if args.cmd == "store":
        from . import store
        if args.action == "sync":
            store.sync(slugs=args.model, cache=not args.no_cache)
        from .paths import STORE
        print((STORE / "coverage.md").read_text() if (STORE / "coverage.md").is_file() else "no coverage yet")
        return 0
    if args.cmd in ("plan", "run"):
        from . import runner
        settings = [s.strip() for s in args.settings.split(",") if s.strip()]
        gpus = [int(g) for g in args.gpus.split(",") if g.strip()]
        plan = runner.plan(args.model, settings, include_fallback=args.include_fallback, only=args.only,
                           limit=args.limit)
        print(runner.plan_text(plan))
        if args.cmd == "plan":
            return 0
        if not gpus:
            p.error("run needs --gpus")
        runner.start(plan, gpus=gpus, lanes_per_gpu=args.lanes_per_gpu, max_lanes=args.max_lanes,
                     min_free_mib=args.min_free_mib, max_infra_retries=args.max_infra_retries,
                     port_base=args.port_base)
        if args.wait:
            runner.wait(args.model)
        return 0
    if args.cmd == "lanes":
        from . import runner
        print(runner.lanes(args.model, stop=args.action == "stop"))
        return 0
    if args.cmd == "lane":
        from . import runner
        return runner.lane_main(args.model, args.lane, args.gpu)
    if args.cmd == "probes":
        from . import probes
        steps = [s.strip() for s in args.steps.split(",") if s.strip()]
        unknown = set(steps) - set(probes.STEPS)
        if unknown:
            p.error(f"unknown steps {sorted(unknown)}; choose from {','.join(probes.STEPS)}")
        print(json.dumps(probes.run(args.model, steps=steps, workers=args.workers), indent=1, default=str)[:6000])
        return 0
    if args.cmd == "score":
        from . import board
        path = board.build(args.version, args.model, sync=not args.no_sync)
        print(open(path).read())
        return 0
    if args.cmd == "board":
        from . import board, catalog
        from .paths import STORE
        models = args.model or [m["slug"] for m in catalog.load_all()
                                if any((STORE / "models" / m["slug"] / "runs").glob("*/run.json"))]
        if not models:
            p.error(f"no model has results under {STORE}/models/*/runs; run `e2rua bench run` first")
        path = board.build(args.version, models, sync=not args.no_sync)
        print(open(path).read())
        print("board:", path, "| JSON:", Path(path).with_name("board.json"))
        return 0
    if args.cmd == "vqa3":
        from . import vqa3
        if args.action == "build":
            attempts = vqa3.qualification_attempts(args.from_qualification) if args.from_qualification else None
            root = args.output.resolve() if args.output else vqa3.ROOT
            print(json.dumps(vqa3.build(root, attempts=attempts), indent=1)[:4000])
        elif not args.model:
            p.error("vqa3 ask/score needs --model")
        elif args.action == "ask":
            print(json.dumps(vqa3.ask(args.model, workers=args.workers, max_calls=args.max_calls)))
        else:
            print(json.dumps(vqa3.score(args.model), indent=1))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
