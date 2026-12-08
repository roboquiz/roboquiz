"""Offline or configured-Judge CLI; no inference calls without --judge-config."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .aggregation import aggregate
from .judge import CachedProvider, FixtureProvider, JSONChatProvider, SemanticJudge, prompt_fingerprint
from .schema import ContractError, fingerprint, validate_manifest
from .scoring import grade_item


def read(path):
    path = Path(path)
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return json.loads(path.read_text())


def grade_dataset(manifest, predictions, *, judge=None, expected_task_count=25,
                  expected_layouts_per_task=20):
    items = validate_manifest(manifest)
    rows = predictions.get("predictions", predictions.get("items")) if isinstance(predictions, dict) else predictions
    if not isinstance(rows, list):
        raise ContractError("predictions must be a list")
    indexed = {}
    for row in rows:
        if not isinstance(row, dict) or row.get("instance_id") in indexed:
            raise ContractError("predictions need unique instance IDs")
        indexed[row.get("instance_id")] = row
    if set(indexed) - {item["instance_id"] for item in items}:
        raise ContractError("prediction not in frozen manifest")
    graded = [grade_item(item, indexed.get(item["instance_id"], {
        "instance_id": item["instance_id"], "status": "infrastructure_missing",
        "reason": "candidate_record_missing"}), judge=judge) for item in items]
    return {"schema": "initial-vqa-formal-grades.v1", "manifest_sha256": fingerprint(manifest),
        "predictions_sha256": fingerprint(predictions), "items": graded,
        "aggregate": aggregate(manifest, graded, expected_task_count=expected_task_count,
            expected_layouts_per_task=expected_layouts_per_task)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    judge_options = parser.add_mutually_exclusive_group()
    judge_options.add_argument("--judge-config", help="Pinned HTTPS endpoint/model and key_env; never a key")
    judge_options.add_argument("--judge-fixtures", help="Offline mock responses; not semantic calibration")
    parser.add_argument("--judge-cache", help="Immutable first-valid semantic stage cache")
    parser.add_argument("--expected-task-count", type=int, default=25)
    parser.add_argument("--expected-layouts-per-task", type=int, default=20)
    args = parser.parse_args(argv)
    output = Path(args.output)
    if output.exists():
        parser.error("output already exists; choose a fresh immutable run path")
    provider = None
    if args.judge_config:
        provider = JSONChatProvider(read(args.judge_config))
    elif args.judge_fixtures:
        provider = FixtureProvider(read(args.judge_fixtures))
    if provider and args.judge_cache:
        provider = CachedProvider(provider, args.judge_cache,
            identity=read(args.judge_config) if args.judge_config else {"mode": "offline_fixture", "fixture_sha256": fingerprint(read(args.judge_fixtures))})
    judge = SemanticJudge(provider) if provider else None
    report = grade_dataset(read(args.manifest), read(args.predictions), judge=judge,
        expected_task_count=args.expected_task_count,
        expected_layouts_per_task=args.expected_layouts_per_task)
    if args.judge_config:
        report["judge_config_sha256"] = fingerprint(read(args.judge_config))
        report["judge_audit"] = provider.audit
        report["judge_mode"] = "configured_live"
    else:
        report["judge_mode"] = "offline_fixture" if provider else "deterministic_only"
        if provider and args.judge_cache:
            report["judge_audit"] = provider.audit
    report["judge_prompt_sha256"] = prompt_fingerprint()
    if args.judge_cache:
        report["judge_cache_path"] = str(Path(args.judge_cache).resolve())
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"output": str(output.resolve()), "items": len(report["items"]),
        "official_score_eligible": report["aggregate"]["official_score_eligible"],
        "status_counts": report["aggregate"]["status_counts"]}))
    return 0 if report["aggregate"]["official_score_eligible"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
