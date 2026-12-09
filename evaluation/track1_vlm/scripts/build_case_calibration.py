#!/usr/bin/env python3
"""(Maintainers) Build the frozen case-calibration tables of the 480 ID/OOD cases from their zero-model captures.

    PYTHONPATH=src python scripts/build_case_calibration.py --captures <qualification-batch outputs...> \\
        [--carry <previous contracts dir>] [--reviews reviews.json]
    PYTHONPATH=src python scripts/build_case_calibration.py --captures <...> --check report.json

Run it with the data package's environment (``E2RUA_DATA``, ``ROBOQUIZ_DATA_ROOT``, ``ROBOQUIZ_ASSETS_DIR``,
``ROBOQUIZ_SIMULATOR_ROOT``) after ``build_roboquiz600.py``: the rows bind the cases' portable digests.

A row binds one case's contract, task source and asset receipt to what the automatic oracle cannot measure itself:
semantic traits of an object (a mug's colour, a box's opening state) and observations (whether a digit is readable
in a view), plus questions excluded for a recorded reason. Numeric answers are never stored; they are recomputed from
every live reset. Values come from

``--carry``    the previous release's row of the same case when its episode and layout are unchanged (same labels);
               ``<dir>/scenes/unibench-{id24,ood24}-v1.json`` and ``<dir>/*.case-calibration*.json``
``--reviews``  a visual review of the case's own capture, which wins over a carried value:
               ``{case_id: {"traits": [{label, trait, value, view}], "observations": [{label, trait, value, view}],
               "excluded_questions": {question_id: reason}}}``

Every value is bound to the sha256 of that capture's image of its view. The tables are written to the package's
``contracts/`` (ID: ``id24.case-calibration.v1.json``, 120 rows; V/S/B: ``ood24.case-calibration.wave1.json``) and
``MANIFEST.json`` is rewritten. ``--check`` recompiles every capture's initial questions with the automatic oracle
(no simulator, no model) and reports each case that is not dispatch-ready with what it still lacks. A case the suite
excludes (``configs/suite/roboquiz600.json``) gets no row.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

RELEASES = ("unibench-id24-v1", "unibench-ood24-v1")
SUCCESS = ("completed", "pending_vqa")
ID_TABLE = "id24.case-calibration.v1.json"
OOD_TABLE = "ood24.case-calibration.wave1.json"
VIEWS = ("cam_head", "cam_left_wrist", "cam_right_wrist")


def excluded():
    """Cases the suite excludes (``configs/suite/roboquiz600.json``, with their reason): no row, so they fail closed."""
    suite = Path(__file__).resolve().parents[1] / "configs/suite/roboquiz600.json"
    return {row["case_id"] for row in json.loads(suite.read_text()).get("exclusions") or []}


def captures(roots):
    """case_id -> latest successful capture directory of the qualification-batch outputs under ``roots``."""
    found = {}
    for root in roots:
        for campaign in sorted(Path(root).glob("**/campaign.json")):
            for row in json.loads(campaign.read_text())["cases"]:
                if row["status"] in SUCCESS and row.get("capture"):
                    found[row["case_id"]] = Path(row["capture"])
    return found


def capture_images(capture):
    snapshot = json.loads((capture / "public/initial_snapshot.json").read_text())
    return {row["view"]: row["sha256"] for row in snapshot["images"]}


def scenes(directory):
    return {c["case_id"]: c for name in RELEASES
            for c in json.loads((Path(directory) / f"{name}.json").read_text())["cases"]}


def carried_rows(carry, current):
    """case_id -> previous row, for cases whose episode and layout are unchanged."""
    if carry is None:
        return {}
    previous = scenes(Path(carry) / "scenes")
    rows = {}
    for table in sorted(Path(carry).glob("*.case-calibration*.json")):
        for row in json.loads(table.read_text())["cases"]:
            rows[row["case_id"]] = dict(row, _table=table.name)
    out = {}
    for case_id, case in current.items():
        old = previous.get(case_id)
        if (old and case_id in rows and old.get("source_episode_id") == case.get("source_episode_id")
                and old.get("layout_sha256") == case.get("layout_sha256")):
            out[case_id] = rows[case_id]
    return out


def bound(values, images, kind):
    out = {}
    for value in values:
        if value["view"] not in VIEWS:
            raise ValueError(f"{kind} {value}: view must be one of {VIEWS}")
        key = (value["label"], value["trait"]) if kind == "trait" else (value["label"], value["view"], value["trait"])
        out[key] = {"label": value["label"], "trait": value["trait"], "value": value["value"], "view": value["view"],
                    "image_sha256": images[value["view"]]}
    return out


def row_for(case, capture, previous, review):
    from agentbench.id24.asset_geometry import compile_case_geometry, registry_path
    from agentbench.storage import case_digest, file_sha, fingerprint, portable_fingerprint, table_digest

    images = capture_images(capture)
    traits, observations, excluded = {}, {}, {}
    if previous:
        traits.update(bound(previous["traits"], images, "trait"))
        observations.update(bound(previous["observations"], images, "observation"))
        excluded.update(previous.get("excluded_questions") or {})
    if review:
        traits.update(bound(review.get("traits", []), images, "trait"))
        observations.update(bound(review.get("observations", []), images, "observation"))
        excluded.update(review.get("excluded_questions") or {})
    receipt = compile_case_geometry(case)["receipt"]
    receipt["files_verified"] = True     # the expected receipt (see case_calibration.case_calibration)
    check = json.loads((capture / "check_result.json").read_text())
    origin = {
        "scope": "roboquiz600_zero_model_capture",
        "capture": {"attempt": "/".join(capture.parts[-3:]), "seal_sha256": file_sha(capture / "EVIDENCE_MANIFEST.json")},
        "episode_id": check.get("episode_id"),
        "images": [{"view": view, "sha256": images[view]} for view in VIEWS if view in images],
        "carried_from": ({"table": previous["_table"], "row_sha256": fingerprint({k: v for k, v in previous.items()
                                                                                  if k != "_table"})}
                         if previous else None),
        "review_sha256": fingerprint(review) if review else None,
    }
    return {
        "case_id": case["case_id"], "task_name": case["task_name"], "layout_id": case["layout_id"],
        "case_contract_sha256": case_digest(case), "source_task_sha256": case["runtime"]["task_source"]["sha256"],
        "asset_registry_sha256": table_digest(registry_path(case)), "case_assets_sha256": portable_fingerprint(receipt),
        "traits": [traits[k] for k in sorted(traits)], "observations": [observations[k] for k in sorted(observations)],
        "excluded_questions": dict(sorted(excluded.items())), "origin": origin,
    }


def placeholder(case):
    """(--partial, while captures are still running) a row without values, so the tables stay complete."""
    from agentbench.id24.asset_geometry import compile_case_geometry, registry_path
    from agentbench.storage import case_digest, portable_fingerprint, table_digest

    receipt = compile_case_geometry(case)["receipt"]
    receipt["files_verified"] = True
    return {"case_id": case["case_id"], "task_name": case["task_name"], "layout_id": case["layout_id"],
            "case_contract_sha256": case_digest(case), "source_task_sha256": case["runtime"]["task_source"]["sha256"],
            "asset_registry_sha256": table_digest(registry_path(case)), "case_assets_sha256": portable_fingerprint(receipt),
            "traits": [], "observations": [], "excluded_questions": {},
            "origin": {"scope": "placeholder_without_capture", "images": []}}


def table(rows, release=None):
    value = {"schema": "agentbench.id24.case-calibration.v1", "private": True,
             "policy": "Frozen case semantics and observability; numeric truth and plans are recomputed from the "
                       "current reset.",
             "source": "RoboQuiz 600-scene release: zero-model captures on the RoboQuiz simulator",
             "model_calls": 0, "reset_calls": 0, "cases": sorted(rows, key=lambda r: r["case_id"])}
    if release:
        value["release"] = release
    return value


def build(args):
    from agentbench.datapaths import contracts_dir, data_root

    current = scenes(contracts_dir() / "scenes")
    found = captures(args.captures)
    previous = carried_rows(args.carry, current)
    reviews = json.loads(args.reviews.read_text()) if args.reviews else {}
    unknown = set(reviews) - set(current)
    if unknown:
        raise SystemExit(f"reviews for unknown cases: {sorted(unknown)[:5]}")
    skip = excluded()
    missing = sorted(set(current) - set(found) - skip)
    if missing and not args.partial:
        raise SystemExit(f"{len(missing)} cases have no successful capture, e.g. {missing[:5]}")
    rows = {"id": [], "ood": []}
    for case_id, case in sorted(current.items()):
        if case_id in skip:
            continue
        row = (row_for(case, found[case_id], previous.get(case_id), reviews.get(case_id)) if case_id in found
               else placeholder(case))
        rows["ood" if case_id.startswith("unibench-ood24-v1/") else "id"].append(row)
    if len(rows["id"]) != 120:
        raise SystemExit(f"the ID table needs exactly 120 rows, got {len(rows['id'])}")
    directory = contracts_dir()
    (directory / ID_TABLE).write_text(json.dumps(table(rows["id"]), ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    (directory / OOD_TABLE).write_text(json.dumps(table(rows["ood"], "unibench-ood24-v1"), ensure_ascii=False,
                                                  indent=1, sort_keys=True) + "\n")
    stale = directory / "ood24.case-calibration.wave2.json"
    if stale.exists():
        stale.unlink()
    subprocess.run([sys.executable, str(Path(__file__).with_name("data_manifest.py")), str(data_root())], check=True)
    return {"rows": {k: len(v) for k, v in rows.items()}, "excluded": sorted(skip & set(current)),
            "carried": len(previous), "reviewed": len(reviews),
            "traits": sum(len(r["traits"]) for v in rows.values() for r in v),
            "observations": sum(len(r["observations"]) for v in rows.values() for r in v),
            "excluded_questions": sum(len(r["excluded_questions"]) for v in rows.values() for r in v)}


def check(args):
    """Recompile every capture's initial questions with the automatic oracle; list what is still not ready."""
    from agentbench.datapaths import contract, contracts_dir
    from agentbench.id24.oracle import ID24SnapshotOracle
    from agentbench.id24.qualification import recompile_initial_items

    found = captures(args.captures)
    manifests = {name: json.loads((contracts_dir() / "scenes" / f"{name}.json").read_text()) for name in RELEASES}
    assets = contract("id24.asset-geometry.v1.json")
    report, counts, skip = {}, Counter(), excluded()
    for name, manifest in manifests.items():
        oracle = ID24SnapshotOracle(manifest, assets, automatic=True)
        for case in manifest["cases"]:
            capture = found.get(case["case_id"])
            if case["case_id"] in skip:
                counts["excluded"] += 1
                report[case["case_id"]] = {"status": "excluded"}
                continue
            if capture is None:
                counts["no_capture"] += 1
                report[case["case_id"]] = {"status": "no_capture"}
                continue
            try:
                _, items = recompile_initial_items(capture, case, oracle)
            except Exception as error:     # reported per case, never dropped
                counts["error"] += 1
                report[case["case_id"]] = {"status": "error", "error": f"{type(error).__name__}: {error}"[:500]}
                continue
            ready = oracle.last_report["dispatch_ready"] is True
            counts["ready" if ready else "pending"] += 1
            entry = {"status": "ready" if ready else "pending",
                     "eligibility": dict(Counter(i["eligibility"]["status"] for i in items))}
            if not ready:
                entry["pending"] = [{"question_id": i["question_id"], "reason": i["eligibility"].get("reason"),
                                     "truth_error": i.get("truth_error"), "requirements": i.get("requirements")}
                                    for i in items if i["eligibility"]["status"] not in ("eligible", "ineligible")]
            report[case["case_id"]] = entry
    args.check.write_text(json.dumps({"counts": dict(counts), "cases": report}, ensure_ascii=False, indent=1,
                                     default=str) + "\n")
    return dict(counts)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--captures", nargs="+", type=Path, required=True,
                   help="agentbench id24 qualification-batch output directories")
    p.add_argument("--carry", type=Path, help="previous release's contracts directory (scenes/ and tables)")
    p.add_argument("--reviews", type=Path, help="visual review values per case (see above)")
    p.add_argument("--check", type=Path, metavar="REPORT", help="only check readiness; write the report here")
    p.add_argument("--partial", action="store_true", help="(while captures run) empty rows for cases without one")
    args = p.parse_args()
    result = check(args) if args.check else build(args)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
