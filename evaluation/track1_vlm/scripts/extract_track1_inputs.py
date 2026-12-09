#!/usr/bin/env python3
"""Maintainer tool: cut the few recording inputs Track 1 needs out of the raw RoboQuiz recordings.

    PYTHONPATH=src python scripts/extract_track1_inputs.py --scene-root $ROBOQUIZ_DATA_ROOT \\
        --manifests <contracts built from raw/>/scenes --hub-listing eval_scenes.json --output <package>

The public Hub ships ``eval_scenes/`` (each episode's JSON/NPZ files, no HDF5) and ``data/eval/`` (videos and
metadata). Track 1 additionally needs, per case, what the raw HDF5 recordings hold and a few small files. This tool
writes them under ``<package>/``:

``recordings/<episode dir>/<recording>.hdf5``
    frame 0 of every measured dataset the scene manifests bind (``state/``, ``objects/``, ``control/applied/``, the
    fluid/cloth side files), with the original dataset names and the full source shape kept as the ``source_shape``
    attribute, so the frozen slice digests stay the same. A REC recording also keeps its replay inputs: the per-tick
    applied joint controls up to the takeover tick, ``state/`` and ``objects/`` up to the takeover sample, and the
    timeline.
``episodes/<episode dir>/<file>``
    episode files the scene builder reads that the Hub's ``eval_scenes/`` copy does not carry (``--hub-listing``:
    the Hub's file list as JSON rows with ``path``). A missing ``episode_manifest.json`` ships as
    ``episode_manifest.facts.json``: the facts the builder reads from it (none from one of 50 MB or more).
``source_mapping/<bundle source_mapping path>``
    each member's effective instruction and, for REC, the recording's failure metadata (the bundle's mapping files
    are tens of MB each; only these fields are read).
``recovery/``
    RoboQuiz's current REC adoption the builder takes takeover bounds from: pointer, adoption index and per-case
    reports reduced to the fields the builder reads, re-pinned by sha256 among themselves and keeping the upstream
    files' sha256 (the upstream files name the recording host's paths).

``<episode dir>`` is the recording's directory relative to ``raw/`` (the same relative path ``eval_scenes/`` uses).
The scene manifests are the ones ``build_roboquiz600.py`` writes from ``raw/`` (they name every bound file).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

BUNDLE = "simulation/dataset/evaluation24_sdk_ee20_25hz_episode_mp4_instruction_20261029_v3"
NAMED = ("episode_manifest.json", "scene_manifest.json", "layout.json", "task_initial_state.json",
         "bound_initial_state.json", "semantic_assets.json", "runtime_resolved_config.json",
         "capture_contract.v3.json", "fold_program_runtime.json", "view.json", "CASE.json")
FACT_KEYS = ("instruction", "scene_seed", "episode_id", "initial_object_poses", "task_program")
FACTS = "episode_manifest.facts.json"
MANIFEST_LIMIT = 50_000_000


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True) + "\n")


def cut_recording(source, target, frame_zero, prefixes):
    """Copy ``frame_zero`` datasets as their first row (``all`` ones whole) and ``prefixes`` (name -> rows)."""
    import h5py

    target.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(source, "r") as src, h5py.File(target, "w") as dst:
        for name, selection in sorted(frame_zero.items()):
            if name in prefixes:
                continue
            ds = src[name]
            value = ds[()] if selection == "all" else ds[0:1]
            out = dst.create_dataset(name, data=value)
            out.attrs["source_shape"] = list(ds.shape)
        for name, rows in sorted(prefixes.items()):
            ds = src[name]
            out = dst.create_dataset(name, data=ds[:rows], compression="gzip", compression_opts=4)
            out.attrs["source_shape"] = list(ds.shape)
        dst.attrs["cut_from_sha256"] = sha256(source)
        dst.attrs["cut_from"] = str(Path(source).name)


def rec_prefixes(path, takeover):
    """Replay inputs of one REC recording: controls to the takeover tick, measured state to the takeover sample."""
    import h5py

    rows = {}
    with h5py.File(path, "r") as handle:
        def visit(name, ds):
            if not isinstance(ds, h5py.Dataset) or not ds.shape:
                return
            if name.startswith("control/applied/") and name.endswith("_joint_state"):
                rows[name] = takeover["control_ticks"]
            elif name.startswith(("state/", "objects/")):
                rows[name] = takeover["sample"] + 1
            elif name.startswith("timeline/"):
                rows[name] = ds.shape[0]
        handle.visititems(visit)
    return rows


def compact_mapping(bundle, member):
    top = json.loads((bundle / member["source_mapping"]).read_text())
    out = {"instruction": top["instruction"],
           "compacted_from": {"path": member["source_mapping"], "sha256": sha256(bundle / member["source_mapping"])}}
    if member["family"] == "REC":
        base = top
        if "inherited_source_mapping" in top:
            base = json.loads((bundle / member["subset"] / top["inherited_source_mapping"]["path"]).read_text())
        metadata = base.get("original_metadata") or {}
        out["original_failure_type"] = base.get("original_failure_type")
        # exactly what id24.rec24.failure_boundaries and the builder read
        gt = metadata.get("failure_recovery_gt") or {}
        recovery = (metadata.get("validation") or {}).get("eval90_recovery") or {}
        out["original_metadata"] = {
            "failure_recovery_gt": {k: gt[k] for k in ("boundary_frames", "failure_end_frame", "recovery_start_tick")
                                    if k in gt},
            "campaign_failure": {k: v for k, v in (metadata.get("campaign_failure") or {}).items() if k == "boundaries"},
            "validation": {"eval90_recovery": {k: recovery[k] for k in ("takeover", "accepted") if k in recovery}}}
    return out


def recovery(pointer, bundle, target):
    """The REC adoption chain reduced to what ``build_roboquiz600.recovery_report`` reads, without host paths."""
    current = json.loads(pointer.read_text())
    recorded = Path(current["index"]["path"])
    alignment = bundle.parent / recorded.parent.name
    if sha256(alignment / recorded.name) != current["index"]["sha256"]:
        raise SystemExit(f"{alignment / recorded.name}: does not match {pointer}")
    records = []
    for row in json.loads((alignment / recorded.name).read_text())["records"]:
        source = alignment / row["report"]
        if sha256(source) != row["report_sha256"]:
            raise SystemExit(f"{source}: does not match the adoption index")
        gt = json.loads(source.read_text())["effective_failure_recovery_gt"]
        out = target / alignment.name / row["report"]
        write_json(out, {"effective_failure_recovery_gt": {"source_frame_bounds_inclusive":
                                                           gt["source_frame_bounds_inclusive"]},
                         "upstream_sha256": row["report_sha256"]})
        records.append({k: row[k] for k in ("task", "case_id", "episode_index", "source_episode_id", "status",
                                            "report")} | {"report_sha256": sha256(out),
                                                          "upstream_report_sha256": row["report_sha256"]})
    index = target / alignment.name / recorded.name
    write_json(index, {"schema": "e2rua.track1.recovery-adoption-index.v1", "records": records})
    write_json(target / pointer.name, {
        "schema": "e2rua.track1.recovery-current.v1", "revision": current["revision"],
        "index": {"path": f"{alignment.name}/{recorded.name}", "sha256": sha256(index)},
        "upstream": {"pointer_sha256": sha256(pointer), "index_sha256": current["index"]["sha256"],
                     "schema": current.get("schema")}})
    return len(records) + 2


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scene-root", type=Path, required=True, help="ROBOQUIZ_DATA_ROOT with raw/ and the bundle")
    p.add_argument("--manifests", type=Path, required=True, help="scene manifests built from raw/")
    p.add_argument("--hub-listing", type=Path, help="JSON list of the Hub's eval_scenes/ files ({path})")
    p.add_argument("--output", type=Path, required=True, help="package root to write into")
    p.add_argument("--only", nargs="*", default=None, help="case ids (debugging)")
    args = p.parse_args()
    raw = (args.scene_root / "raw").resolve()
    bundle = args.scene_root / BUNDLE
    hub = {row["path"] for row in json.loads(args.hub_listing.read_text())} if args.hub_listing else None

    def relative(path):
        path = Path(path).resolve()
        if not path.is_relative_to(raw):
            raise ValueError(f"not under raw/: {path}")
        return path.relative_to(raw)

    cases = []
    for name in ("unibench-id24-v1", "unibench-ood24-v1", "unibench-rec24-v1"):
        cases += json.loads((args.manifests / f"{name}.json").read_text())["cases"]
    if args.only:
        cases = [c for c in cases if c["case_id"] in set(args.only)]
    report = {"recordings": 0, "recording_bytes": 0, "episode_files": [], "source_mappings": 0}
    for case in cases:
        rec = case.get("rec24")
        frame_zero = {}
        for item in case.get("initial_state_slices", []):
            frame_zero.setdefault(item["path"], {}).update({row["dataset"]: row["selection"] for row in item["datasets"]})
        if rec:
            frame_zero.setdefault(rec["hdf5"]["path"], {})
        for source, datasets in frame_zero.items():
            prefixes = rec_prefixes(source, rec["takeover"]) if rec and source == rec["hdf5"]["path"] else {}
            target = args.output / "recordings" / relative(source)
            cut_recording(source, target, datasets, prefixes)
            report["recordings"] += 1
            report["recording_bytes"] += target.stat().st_size
        directory = Path(case["source_directory"])
        for candidate in [directory / n for n in NAMED] + [directory.parent / "CASE.json"] + \
                [Path(f["path"]) for f in case["files"] if f["role"] == "public_demonstration"]:
            if not candidate.is_file() or not candidate.resolve().is_relative_to(raw):
                continue
            rel = relative(candidate)
            if hub is not None and f"eval_scenes/{rel.as_posix()}" in hub:
                continue
            if candidate.name == "episode_manifest.json":
                # The Hub leaves out the recordings' episode manifests that are not in eval_scenes/ (up to 1 GB
                # each); the builder only reads a few facts from one under 50 MB, so only those facts ship.
                if candidate.stat().st_size >= MANIFEST_LIMIT:
                    continue
                manifest = json.loads(candidate.read_text())
                target = args.output / "episodes" / rel.parent / FACTS
                write_json(target, {"facts": {k: manifest[k] for k in FACT_KEYS if k in manifest},
                                    "source": {"name": candidate.name, "sha256": sha256(candidate),
                                               "bytes": candidate.stat().st_size}})
                report["episode_files"].append(rel.as_posix())
                continue
            target = args.output / "episodes" / rel
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(candidate, target)
                report["episode_files"].append(rel.as_posix())
    index = json.loads((bundle / "EVALUATION_INDEX.json").read_text())
    for member in index["members"]:
        write_json(args.output / "source_mapping" / member["source_mapping"], compact_mapping(bundle, member))
        report["source_mappings"] += 1
    pointer = bundle / "RECOVERY_CURRENT.json"
    if pointer.is_file():
        report["recovery_files"] = recovery(pointer, bundle, args.output / "recovery")
    report["episode_files"] = len(report["episode_files"])
    print(json.dumps(report))


if __name__ == "__main__":
    main()
