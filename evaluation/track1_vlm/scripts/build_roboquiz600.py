#!/usr/bin/env python3
"""Freeze the 600 RoboQuiz evaluation scenes (the scenes every RoboQuiz track uses) as Track 1 scene manifests.

    python scripts/build_roboquiz600.py        # after scripts/download_data.py --components assets eval_scenes track1

Reads ``$ROBOQUIZ_DATA_ROOT`` (``eval_scenes/``, ``data/eval/EVALUATION_INDEX.json``, ``track1/``) and
``$ROBOQUIZ_ASSETS_DIR``; writes ``<contracts>/scenes/unibench-{id,ood,rec}24-v1.json`` and the three asset-geometry
tables ``<contracts>/{id,ood,rec}24.asset-geometry.v1.json`` (``<contracts>`` = ``$ROBOQUIZ_DATA_ROOT/track1/contracts``
unless ``--contracts``). The task registry (``roboquiz600.tasks.v1.json``) and the OOD condition catalog
(``ood24.conditions.v1.json``) are read from the same contracts directory. The output depends only on the input bytes
and the roots, so every machine builds the same tables for its own paths (and the same portable case digests).

Source of truth: ``EVALUATION_INDEX.json`` of the RoboQuiz evaluation bundle (24 tasks x ID/V/S/B/REC x 5). Every
member is frozen from its own episode directory (``eval_scenes/<the recording's path under raw/>``): whole-file
bindings of the episode's metadata and initialization files, frame-0 slices of its HDF5 recordings, private source
documents and source facts. The Hub's ``eval_scenes/`` carries no HDF5: the Track 1 package (``track1/``) ships the
frame-0 (and REC replay) cuts of the recordings under ``recordings/``, the few episode facts ``eval_scenes/`` lacks
under ``episodes/``, each member's instruction and REC failure metadata under ``source_mapping/`` and the REC adoption
under ``recovery/`` (``scripts/extract_track1_inputs.py`` writes them from the raw recordings). Maintainers can build
from ``raw/`` directly: a ``raw/`` directory of its own under the data root (not the ``raw -> eval_scenes`` link that
``download_data.py`` makes) is used instead of ``eval_scenes/``.

Differences from the original ID24/OOD24/REC24 builders:

* execution runs on RoboQuiz's ``simulator/`` (``runtime.family = "roboquiz"``): no owner runtime trees or
  data-generation pipeline sources are bound;
* OOD conditions come from the OOD condition catalog by task and slot (V1..V5 = bundle episode index 0..4, also for
  classify's V_appearance/V_cam_down/V_cam_up/V_clutter/V_light labels); their files are public Assets/ files or the
  package's ``ood24-assets/``;
* REC takeover boundaries are RoboQuiz's current adopted recovery bounds (``recovery/RECOVERY_CURRENT.json``:
  takeover at the adopted ``failure_end``), else derived from the recording (``id24.rec24.failure_boundaries``);
* object assets resolve under one asset root (``$ROBOQUIZ_ASSETS_DIR``, the simulator's), not per-task owner trees.

Slots and layout IDs: ID1-5 = 0-4, V1-5 = 10-14, S1-5 = 20-24, B1-5 = 30-34, REC1-5 = 40-44. Release names stay
``unibench-{id,ood,rec}24-v1`` so the engine's per-release logic is unchanged. Nothing here starts a simulator.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # also runs from a checkout without pip install

BUNDLE = "simulation/dataset/evaluation24_sdk_ee20_25hz_episode_mp4_instruction_20261029_v3"
SETTING_OF = {"ID": "ID", "V": "V", "S": "S", "B": "B", "REC": "REC"}
BASE = {"ID": 0, "V": 10, "S": 20, "B": 30, "REC": 40}
RELEASE = {"ID": "unibench-id24-v1", "V": "unibench-ood24-v1", "S": "unibench-ood24-v1", "B": "unibench-ood24-v1",
           "REC": "unibench-rec24-v1"}
SPLIT = {"unibench-id24-v1": "id", "unibench-ood24-v1": "ood", "unibench-rec24-v1": "rec"}
OOD_FAMILY = {"V": "visual", "S": "semantic", "B": "behavior"}
INTERVAL = 10          # native 25 Hz control over 250 Hz physics
SPECIAL_HDF5 = {"raw_fluid_250Hz.hdf5", "cloth_observations.hdf5", "native_dynamic_probe.hdf5"}
FILE_CACHE: dict[str, dict] = {}


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":")).encode()).hexdigest()


def portable_digest(value):
    """``digest`` of ``value`` with this machine's roots replaced by tokens, so every machine gets the same value."""
    from agentbench.datapaths import portable

    return digest(portable(value))


def read_json(path):
    return json.loads(Path(path).read_text())


def file_binding(path, role):
    path = Path(path)
    key = str(path)
    if key not in FILE_CACHE:
        before = path.stat()
        sha = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
                sha.update(block)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f"file changed while freezing: {path}")
        FILE_CACHE[key] = {"path": key, "resolved_path": str(path.resolve()), "sha256": sha.hexdigest(),
                           "bytes": after.st_size}
    return dict(FILE_CACHE[key], role=role)


def sha256(path):
    return file_binding(path, "asset")["sha256"]


PACKAGE_ROOT = [None]   # data package root: relative condition asset paths resolve against it
DATA_ROOT = [None]      # ROBOQUIZ_DATA_ROOT as given (absolute)
EPISODES = [None]       # raw/ (maintainers) or eval_scenes/ (the Hub's copy: no HDF5, a curated file set)
FACTS = "episode_manifest.facts.json"


def episode_relative(recorded):
    """A member's recording path relative to raw/ (the same relative path eval_scenes/ and the package use)."""
    parts = Path(recorded).parts
    if "raw" not in parts:
        raise ValueError(f"recording path without raw/: {recorded}")
    i = len(parts) - 1 - parts[::-1].index("raw")
    return Path(*parts[i + 1:])


def binding_order(path):
    """Sort key of a case's bound files that is the same on every machine: by root (simulator/, the data root, the
    simulator Assets/; the most specific root wins), then by the path relative to it. Sorting by absolute path would
    order the roots by where they sit on this machine and so change the case record and its digests."""
    path, best = Path(path), None
    for rank, root in enumerate((SIMULATOR[0], DATA_ROOT[0], REBASE.get("Assets"))):
        if root is not None and path.is_relative_to(root) and (best is None or len(Path(root).parts) > best[2]):
            best = (rank, path.relative_to(root).as_posix(), len(Path(root).parts))
    return (best[0], best[1]) if best else (3, path.as_posix())


def package_path(*parts):
    return Path(PACKAGE_ROOT[0]).joinpath(*parts)


def overlay(raw):
    """The package's files for an episode directory the Hub's eval_scenes/ copy lacks (``episodes/<rel>``)."""
    raw = Path(raw)
    if raw.is_relative_to(EPISODES[0]):
        return package_path("episodes", raw.relative_to(EPISODES[0]))
    return None


def episode_file(raw, name):
    """``raw/name``, else the package's copy of it, else None."""
    for directory in (Path(raw), overlay(raw)):
        if directory is not None and (directory / name).is_file():
            return directory / name
    return None


def episode_files(raw):
    seen = {}
    for directory in (overlay(raw), Path(raw)):
        if directory is not None and directory.is_dir():
            seen.update({p.name: p for p in directory.iterdir() if p.is_file()})
    return sorted(seen.values())


def recording_directory(raw):
    """Where the episode's HDF5 recordings are: the raw directory itself, else the package's frame-0/REC cuts."""
    raw = Path(raw)
    if any(raw.glob("*.hdf5")):
        return raw
    cut = package_path("recordings", raw.relative_to(EPISODES[0])) if raw.is_relative_to(EPISODES[0]) else None
    if cut is None or not cut.is_dir():
        raise FileNotFoundError(f"no HDF5 recording for {raw} (raw/ or the package's recordings/)")
    return cut
# Recorded absolute paths (the index's source_hdf5, scene_manifest references) name the recording host's roots.
# They are rebased onto this machine's roots through their "raw/" or "Assets/" component.
REBASE = {}


def rebase(value):
    path = Path(value)
    for i in range(len(path.parts) - 1, -1, -1):
        base = REBASE.get(path.parts[i])
        if base is not None:
            candidate = base.joinpath(*path.parts[i + 1:])
            if candidate.exists():
                return str(candidate)
    return str(value)


def localize(value, root):
    """Copy of a condition value with its ``{"path", "sha256"}`` files made absolute and checked: relative to the
    simulator's Assets/ (``"base": "assets"``), else relative to the package root."""
    if isinstance(value, dict):
        if isinstance(value.get("path"), str) and isinstance(value.get("sha256"), str) \
                and not Path(value["path"]).is_absolute():
            base = REBASE["Assets"] if value.get("base") == "assets" else Path(root)
            path = base / value["path"]
            if not path.is_file() or sha256(path) != value["sha256"]:
                raise ValueError(f"condition asset missing or different: {path}")
            value = {k: v for k, v in value.items() if k != "base"} | {"path": str(path)}
        return {k: localize(v, root) for k, v in value.items()}
    if isinstance(value, list):
        return [localize(v, root) for v in value]
    return copy.deepcopy(value)


def path_strings(value):
    if isinstance(value, dict):
        for child in value.values():
            yield from path_strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from path_strings(child)
    elif isinstance(value, str) and value.startswith("/"):
        yield value


def initial_slices(paths):
    """Frame 0 of state/objects/applied control (identical to the original ID24/OOD24 freeze)."""
    import h5py

    output = []
    fixed = {"bbox", "native_vertex_indexing/authored_to_physics",
             "native_vertex_indexing/physics_to_authored_representative"}
    special = {"particle_local_to_env", "particle_positions_local_m", "particles_env_m", "poses", "tcp_poses",
               "tick", "positions_world", "velocities_world", "env_origin", "root_pose_world", "root_scale",
               "sim_step"}
    for path in sorted(set(paths)):
        if not Path(path).is_file():
            continue
        entries = []
        with h5py.File(path, "r") as handle:
            def collect(name, ds):
                if not isinstance(ds, h5py.Dataset) or ds.dtype.kind not in "biufc":
                    return
                if not (name.startswith(("state/", "objects/", "control/applied/")) or name in special | fixed):
                    return
                if ds.shape and ds.shape[0] == 0:
                    return
                selection = "all" if name in fixed or not ds.shape else "0:1"
                value = ds[()] if selection == "all" else ds[0:1]
                header = json.dumps({"dtype": str(value.dtype), "shape": list(value.shape)},
                                    sort_keys=True, separators=(",", ":")).encode()
                # a package cut keeps the recording's full shape as an attribute (it holds only frame 0)
                shape = [int(n) for n in ds.attrs["source_shape"]] if "source_shape" in ds.attrs else list(ds.shape)
                entries.append({"dataset": name, "source_shape": shape, "dtype": str(ds.dtype),
                                "selection": selection,
                                "sha256": hashlib.sha256(header + b"\0" + value.tobytes(order="C")).hexdigest()})
            handle.visititems(collect)
        if entries:
            output.append({"path": str(path), "method": "hdf5_initial_slice_v1", "role": "initial_physical_state",
                           "datasets": entries})
    return output


def recording_hdf5(task, raw):
    raw = recording_directory(raw)
    names = sorted(p.name for p in raw.glob("*.hdf5"))
    episode = [] if task == "match_and_pick_from_conveyor" else [n for n in names if n.startswith("episode_")]
    chosen = episode + [n for n in names if n in SPECIAL_HDF5]
    if not chosen:
        raise ValueError(f"no frame-0 HDF5 in {raw}")
    return [str(raw / n) for n in chosen]


def mapping_path(bundle, member):
    """The package's compact copy of a member's source mapping (its instruction and REC facts; the same file on
    every machine), else the bundle's own mapping (maintainers building from raw/)."""
    compact = package_path("source_mapping", member["source_mapping"])
    return compact if compact.is_file() else bundle / member["source_mapping"]


def instruction_source(bundle, member):
    """(path, field, text) of the bundle's effective instruction for this member."""
    path = mapping_path(bundle, member)
    top = read_json(path)
    text = top.get("instruction")
    if not isinstance(text, str):
        raise ValueError(f"no effective instruction in {path}")
    if text != member["instruction"]:
        raise ValueError(f"source mapping and index disagree on the instruction: {path}")
    return path, "instruction", text


def task_scoring(task_row, docs):
    scoring = copy.deepcopy(task_row["scoring"])
    scoring["audit_score_kind"] = scoring["score_kind"]
    scoring["kind"] = ("native_partial" if scoring["native_partial_score"] else
                       "native_binary" if scoring["score_kind"] == "binary_task_success_0_or_100" else
                       "terminal_success_only")
    # the task's success logic is RoboQuiz simulator's; the recorded entry path is provenance only
    scoring["entry"] = f"simulator/task/RoboDojo/tasks/{task_row['task_name']}.py:get_score"
    if task_row["task_name"] == "arrange_largest_number":
        count = docs["scene_manifest.json"]["digit_count"]
        if count not in {4, 5}:
            raise ValueError(f"unbound arrange digit count: {count}")
        levels = [5, 15, 30, 100] if count == 4 else [5, 15, 25, 40, 100]
        scoring["stages"] = [{"completed_digits": i + 1, "score": s} for i, s in enumerate(levels)]
        scoring["digit_count"] = count
    scoring["score_levels_0_100"] = (
        [0] + [s["score"] for s in scoring.get("stages", [])] if scoring["kind"] == "native_partial"
        else [0, 100] if scoring["kind"] == "native_binary" else None)
    if task_row["task_name"] == "pack_mixed_objects_into_box_v1":
        scoring["score_levels_0_100"] = [0, 25, 50, 75, 100]
    scoring["recorded_expert_result_is_policy_score"] = False
    return scoring


def demonstration(raw, scene_manifest):
    """The demonstration imitate's simulator task replays, found as the task finds it (``auxiliary_demonstration``:
    a copy in the episode directory, else the recorded path rebased onto this machine), sha256-checked."""
    aux = scene_manifest.get("auxiliary_demonstration")
    if not isinstance(aux, dict):
        return []
    candidates = [episode_file(raw, "auxiliary_demonstration.pkl")]
    if aux.get("path"):
        candidates += [episode_file(raw, Path(aux["path"]).name), Path(rebase(aux["path"]))]
    candidates = [c for c in candidates if c is not None]
    for candidate in candidates:
        if candidate.is_file() and (not aux.get("sha256") or sha256(candidate) == aux["sha256"]):
            return [str(candidate)]
    raise FileNotFoundError(f"imitate demonstration missing or changed: {raw} ({aux.get('path')})")


SIMULATOR = [None]          # the RoboQuiz simulator/ the cases run on (--simulator-root)


def simulator_task(task):
    """The simulator's task module: the case pins it (path, sha256) like every other input it depends on."""
    path = Path(SIMULATOR[0]) / "task/RoboDojo/tasks" / f"{task}.py"
    if not path.is_file():
        raise FileNotFoundError(f"simulator task module missing: {path}")
    return path


def roboquiz_runtime(task, raw, task_source):
    return {"family": "roboquiz", "simulator": "simulator", "task_name": task,
            "episode_directory": str(raw),
            "layout": str(raw / "layout.json") if (raw / "layout.json").is_file() else None,
            "scene_manifest": str(raw / "scene_manifest.json") if (raw / "scene_manifest.json").is_file() else None,
            "task_initial_state": (str(raw / "task_initial_state.json")
                                   if (raw / "task_initial_state.json").is_file() else None),
            "policy": "scene restored by RoboQuiz simulator/ from the recording's layout (as every RoboQuiz track); "
                      "success logic is the simulator's task get_score",
            "task_source": task_source, "source_files": []}


RECOVERY = {}


def recovery_report(bundle, member):
    """RoboQuiz's current REC adoption for one failure episode (``RECOVERY_CURRENT.json`` -> adoption index ->
    per-case report), or None for a bundle without one. The pointer's absolute paths name the recording host; the
    alignment directory is resolved as a sibling of the bundle and every file is checked against its pinned sha256."""
    key = str(bundle)
    if key not in RECOVERY:
        pointer = package_path("recovery", "RECOVERY_CURRENT.json")     # the package's copy first (see above)
        if not pointer.is_file():
            pointer = Path(bundle) / "RECOVERY_CURRENT.json"
        if not pointer.is_file():
            RECOVERY[key] = None
        else:
            current = read_json(pointer)
            recorded = Path(current["index"]["path"])
            # next to the pointer (the package's reduced copy), else a sibling of the bundle on the recording host
            root = next((r for r in (pointer.parent / recorded.parent.name, Path(bundle).parent / recorded.parent.name)
                         if (r / recorded.name).is_file()), pointer.parent / recorded.parent.name)
            index = root / recorded.name
            if sha256(index) != current["index"]["sha256"]:
                raise ValueError(f"REC adoption index changed since {pointer}")
            rows = {(r["task"], int(r["episode_index"])): r for r in read_json(index)["records"]}
            RECOVERY[key] = {"revision": current["revision"], "root": root, "rows": rows}
    adoption = RECOVERY[key]
    if adoption is None:
        return None
    row = adoption["rows"][(member["task"], int(member["episode_index"]))]
    path = adoption["root"] / row["report"]
    if sha256(path) != row["report_sha256"]:
        raise ValueError(f"REC adoption report changed: {path}")
    gt = read_json(path)["effective_failure_recovery_gt"]
    return {"path": str(path), "sha256": row["report_sha256"], "status": row["status"],
            "revision": adoption["revision"], "bounds": gt["source_frame_bounds_inclusive"]}


def rec_block(member, bundle, map_path, raw, release, slot):
    import h5py
    import numpy as np

    from agentbench.id24.rec24 import failure_boundaries, native_steps

    top = read_json(map_path)
    base = read_json(bundle / member["subset"] / top["inherited_source_mapping"]["path"]) \
        if "inherited_source_mapping" in top else top
    metadata = base.get("original_metadata") or {}
    # the bundle's recording (fluid/cloth side files are not replayed), or the package's REC cut of it
    hdf5s = [str(recording_directory(raw) / Path(member["source_hdf5"]).name)]
    with h5py.File(hdf5s[0], "r") as handle:
        phases = [p.decode() if isinstance(p, bytes) else str(p) for p in handle["timeline/phase"][()]]
        ticks = handle["timeline/control_tick_index"][()].astype(int).tolist()
    adopted = recovery_report(bundle, member)
    bounds = failure_boundaries(metadata, phases, ticks, adopted=adopted and {
        "bounds": adopted["bounds"], "revision": adopted["revision"],
        "report": {k: adopted[k] for k in ("path", "sha256", "status")}})
    takeover = bounds["takeover"]
    controls = {}
    with h5py.File(hdf5s[0], "r") as handle:
        for arm in ("left", "right"):
            for part in ("arm", "ee"):
                name = f"control/applied/{arm}_{part}_joint_state"
                value = np.asarray(handle[name][:takeover["control_ticks"]], np.float64)
                controls[name] = hashlib.sha256(value.tobytes()).hexdigest()
    accepted = ((metadata.get("validation") or {}).get("eval90_recovery") or {}).get("accepted")
    return {"release": release, "slot": slot, "failure_type": base.get("original_failure_type"),
            "eval24": {"leaf": member["subset"], "episode_index": member["episode_index"],
                       "source_entry_id": member.get("source_entry_id"),
                       "source_mapping": {"path": str(map_path), "sha256": file_binding(map_path, "x")["sha256"]}},
            "hdf5": {"path": hdf5s[0], "control_sha256": controls},
            "recording_samples": len(phases), "boundaries": bounds, "takeover": takeover,
            "control_interval_ticks": INTERVAL, "native_steps": native_steps(takeover["control_ticks"], INTERVAL),
            "upstream_accepted": accepted if accepted is not None else True,
            "protocol": "replay recorded per-tick control to failure_end; model observes (not executed), then controls"}


def freeze(member, bundle, task_row, condition):
    task, family, index = member["task"], member["family"], int(member["episode_index"])
    setting = SETTING_OF[family]
    release = RELEASE[setting]
    slot = f"{setting}{index + 1}"
    layout_id = BASE[setting] + index
    raw = Path(member["source_hdf5"]).parent
    paths = {}
    for p in episode_files(raw):
        if p.suffix in {".json", ".npz", ".npy", ".yaml", ".yml"}:
            paths[str(p)] = ("initialization" if any(s in p.name for s in ["initial", "canonical", "reset", "particle"])
                             else "source_manifest")
    for p in (raw / "runtime_layers").glob("**/*") if (raw / "runtime_layers").exists() else []:
        if p.is_file():
            paths[str(p)] = "runtime_layer"
    ipath, field, instruction = instruction_source(bundle, member)
    paths[str(ipath)] = "instruction_source"
    paths[str(simulator_task(task))] = "task_source"
    if setting == "REC" and recovery_report(bundle, member) is not None:
        paths[recovery_report(bundle, member)["path"]] = "rec_recovery_report"
    for filename, role in [("layout.json", "layout"), ("runtime_resolved_config.json", "runtime_config"),
                           ("capture_contract.v3.json", "capture_contract"),
                           ("task_initial_state.json", "initialization"), ("bound_initial_state.json", "initialization")]:
        if episode_file(raw, filename) is not None:
            paths[str(episode_file(raw, filename))] = role
    sm = read_json(episode_file(raw, "scene_manifest.json")) if episode_file(raw, "scene_manifest.json") else {}
    if task == "imitate_sorting_sequence":
        paths.update({value: "public_demonstration" for value in demonstration(raw, sm)})
    if condition:
        # package catalogs give assets relative to the package root and keep evidence as {name, sha256} only
        catalog_sha256 = digest(condition)
        condition = dict(condition, **{k: localize(condition[k], PACKAGE_ROOT[0])
                                       for k in ("config_edits", "stage_ops", "case_borne") if k in condition})
        for row in condition.get("evidence", []):
            if isinstance(row, dict) and "path" in row and Path(row["path"]).is_file():
                paths.setdefault(row["path"], "ood24_condition_evidence")
        for op in condition.get("stage_ops", []):
            for value in path_strings(op):
                candidate = Path(value)
                if candidate.is_file() and candidate.suffix.lower() in {".png", ".jpg", ".jpeg", ".usd", ".usdz",
                                                                        ".usda", ".mdl"}:
                    paths.setdefault(str(candidate), "ood24_condition_asset")
    files = [file_binding(path, role) for path, role in sorted(paths.items(), key=lambda item: binding_order(item[0]))]
    filemap = {f["path"]: f for f in files}
    docs, doc_bindings = {}, {}
    for filename in ["layout.json", "scene_manifest.json", "task_initial_state.json", "bound_initial_state.json",
                     "semantic_assets.json"]:
        p = episode_file(raw, filename)
        if p is not None:
            docs[filename] = read_json(p)
            doc_bindings[filename] = {"path": str(p), "content_sha256": digest(docs[filename]),
                                      "file_sha256": filemap[str(p)]["sha256"]}
    manifest_path = raw / "episode_manifest.json"
    manifest = read_json(manifest_path) if manifest_path.is_file() and manifest_path.stat().st_size < 50_000_000 else {}
    if not manifest_path.is_file() and episode_file(raw, FACTS) is not None:
        # the Hub copy has no manifest for this episode: the package ships the facts read from it
        manifest = read_json(episode_file(raw, FACTS))["facts"]
    facts = {k: manifest[k] for k in ["instruction", "scene_seed", "episode_id", "initial_object_poses",
                                      "task_program"] if k in manifest}
    for case_file in (episode_file(raw, "CASE.json"), episode_file(raw.parent, "CASE.json")):
        if case_file is not None:
            entry = read_json(case_file)
            facts["case_definition"] = {k: entry[k] for k in ["program", "instruction", "task_name", "task", "case_id",
                                                              "asset_domain", "roles", "object_roles",
                                                              "release_stability_policy"] if k in entry}
            paths.setdefault(str(case_file), "source_manifest")
            break
    if episode_file(raw, "fold_program_runtime.json") is not None:
        entry = read_json(episode_file(raw, "fold_program_runtime.json"))
        facts["fold_program"] = {k: entry[k] for k in ["program", "order", "task_program", "operations", "binding"]
                                 if k in entry}
    if episode_file(raw, "view.json") is not None:
        entry = read_json(episode_file(raw, "view.json"))
        facts["conveyor_view"] = {k: entry[k] for k in ["instruction", "scene_seed", "case_id", "category", "base_id",
                                                        "task_name", "initial_state", "timing"] if k in entry}
    if task == "match_and_pick_from_conveyor" and "initial_object_poses" not in facts and "layout.json" in docs:
        # Only the ID/S recordings carry an episode manifest; RoboQuiz's per-episode layout.json declares the belt's
        # object stream for every conveyor episode (labels only; the oracle checks them against the live actors).
        facts["conveyor_inventory"] = {"source": "layout.json", "labels": sorted(
            row["label"] for row in layout_objects({"source_documents": docs})
            if row.get("relative_plane") == "conveyor/conveyor/0")}
    if "case_definition" in facts and str(case_file) not in filemap:
        files = sorted(files + [file_binding(case_file, "source_manifest")], key=lambda f: f["path"])
        filemap = {f["path"]: f for f in files}
    slices = initial_slices(recording_hdf5(task, raw))
    seed = (condition or {}).get("scene_seed")
    if seed is None:
        seed = sm.get("scene_seed", manifest.get("scene_seed"))
    if type(seed) is not int:
        raise ValueError(f"missing scene seed: {task}/{slot} ({raw})")
    manifest_ref = filemap.get(str(manifest_path)) or filemap[str(ipath)]
    layout_ref = filemap.get(str(episode_file(raw, "layout.json")))
    case_id = f"{release}/{task}/{slot}"
    row = {"task_name": task, "case_id": case_id, "split": SPLIT[release], "layout_id": layout_id,
           "case_label": slot, "source_directory": str(raw), "payload_directory": str(raw),
           "source_episode_id": manifest.get("episode_id") or member["source_episode_id"], "scene_seed": seed,
           "semantic_task_name": task_row["semantic_task_name"],
           "instruction": {"text": instruction, "source_path": str(ipath), "field": field,
                           "sha256": hashlib.sha256(instruction.encode()).hexdigest(),
                           "raw_episode_instruction": manifest.get("instruction")},
           "files": files, "initial_state_slices": slices,
           "manifest_sha256": manifest_ref["sha256"], "manifest_path": manifest_ref["path"],
           "layout_sha256": layout_ref["sha256"] if layout_ref else None,
           "initialization_sha256": portable_digest({"files": files, "initial_state_slices": slices}),
           "source_documents": docs, "source_document_bindings": doc_bindings, "source_facts": facts,
           "runtime": roboquiz_runtime(task, raw, {k: filemap[str(simulator_task(task))][k] for k in ("path", "sha256")}),
           "scoring": task_scoring(task_row, docs),
           "process_vqa_policy": task_row["process_vqa_policy"], "launch_eligible": False,
           "launch_blockers": ["roboquiz_scene_not_yet_qualified"],
           "source_known_gaps": task_row.get("adapter_gaps", []),
           "roboquiz600": {"bundle": BUNDLE, "subset": member["subset"], "family": family,
                           "bundle_case_id": member["case_id"], "episode_index": index,
                           "source_entry_id": member.get("source_entry_id"),
                           "source_episode_id": member["source_episode_id"],
                           "source_hdf5": member["recorded_hdf5"]}}
    if setting in OOD_FAMILY:
        if condition is None:
            raise ValueError(f"no OOD condition for {case_id}")
        row["ood24"] = {"release": release, "family": OOD_FAMILY[setting], "slot": slot, "axis": condition["axis"],
                        "source_case_label": member["case_id"],
                        "condition": {k: copy.deepcopy(condition[k]) for k in ("config_edits", "stage_ops", "case_borne")},
                        "condition_catalog_case_sha256": catalog_sha256,
                        "eval24": {"leaf": member["subset"], "episode_index": index,
                                   "source_entry_id": member.get("source_entry_id")},
                        "recording": {"pipeline_commit": condition.get("recording_pipeline_commit"),
                                      "robodojo_commit": condition.get("recording_robodojo_commit")}}
    if setting == "REC":
        row["rec24"] = rec_block(member, bundle, ipath, raw, release, slot)
    return row


KINDS = ("Rigid", "Geometry", "Articulation")


def layout_objects(record):
    """Asset rows of the case layout (kind added; conveyor episodes have no layout)."""
    layout = (record.get("source_documents") or {}).get("layout.json") or {}
    rows = []
    for kind in KINDS:
        for group in (layout.get(kind) or {}).values():
            for row in group if isinstance(group, list) else [group]:
                if isinstance(row, dict) and "category" in row and "category_idx" in row:
                    rows.append({**copy.deepcopy(row), "kind": kind})
    return rows


def asset_entry(folder, kind, category, idx, folder_kind):
    from agentbench.storage import fingerprint

    usd = folder / "object.usdz"
    if not usd.is_file():
        usd = folder / "object.usd"
    metadata_path = folder / "metadata.json"
    metadata = read_json(metadata_path)
    vertices = metadata["geometry"]["aligned_bbox"]["vertices"]
    description = folder / "description.json"
    entry = {
        "articulation_current_bounds_verified": False,
        "asset_path": str(usd), "asset_sha256": sha256(usd), "asset_size_bytes": usd.stat().st_size,
        "bound_source_metadata_sha256": [], "bound_source_usd_sha256": None,
        "category": category, "category_idx": idx, "kind": kind,
        "description_source": ({"document": read_json(description), "path": str(description), "present": True,
                                "sha256": sha256(description)} if description.is_file()
                               else {"path": str(description), "present": False}),
        "local_bbox_min": [min(v[i] for v in vertices) for i in range(3)],
        "local_bbox_max": [max(v[i] for v in vertices) for i in range(3)],
        "metadata": metadata, "metadata_fingerprint": fingerprint(metadata),
        "metadata_path": str(metadata_path), "metadata_sha256": sha256(metadata_path),
        "status": "official_metadata_aligned_bbox",
    }
    if folder_kind != kind:
        entry["folder_kind"] = folder_kind
    key = fingerprint({k: entry[k] for k in ("kind", "category", "category_idx", "asset_sha256", "metadata_sha256")}
                      | {"folder_kind": folder_kind})
    return key, entry, usd, metadata_path, description


def asset_table(manifest, manifest_path, assets_root, simulator):
    """Asset-geometry table of one release: every layout asset resolved under the simulator's asset root."""
    from agentbench.storage import case_digest, manifest_digest

    assets_root = Path(assets_root)
    table = {"schema": "agentbench.id24.asset-geometry.v1", "release": manifest["name"],
             "manifest_sha256": manifest_digest(manifest), "assets": {}, "cases": [],
             "provenance": {"method": "case layout rows resolved under the RoboQuiz simulator asset root "
                                      "($ROBOQUIZ_ASSETS_DIR); official metadata aligned bbox."}}
    for record in manifest["cases"]:
        rows, assets, seen = layout_objects(record), [], set()
        for row in rows:
            key3 = (row["kind"], row["category"], int(row["category_idx"]))
            if key3 in seen:
                continue
            seen.add(key3)
            folder_kind = "Clutter" if row.get("type") == "cluttered" else key3[0]
            folder = assets_root / "Object/RoboDojo" / folder_kind / key3[1] / f"{key3[2]:05d}"
            asset_id, asset, usd, metadata_path, description = asset_entry(folder, *key3, folder_kind)
            table["assets"][asset_id] = asset
            assets.append({"asset_id": asset_id, "asset_path": str(usd), "metadata_path": str(metadata_path),
                           "description_path": str(description)})
        table["cases"].append({"asset_root": str(assets_root), "native_root": str(simulator),
                               "case_id": record["case_id"], "case_contract_sha256": case_digest(record),
                               "objects": rows, "assets": sorted(assets, key=lambda a: a["asset_path"])})
    table["provenance"].update(case_count=len(table["cases"]), asset_count=len(table["assets"]))
    return table


def write_new(path, value):
    with open(path, "x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=1, sort_keys=True)
        stream.write("\n")


def main():
    from agentbench.datapaths import env, simulator_root

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scene-root", type=Path, default=env("DATA_ROOT"),
                   help="ROBOQUIZ_DATA_ROOT (holds eval_scenes/ or raw/, data/eval/ and track1/)")
    p.add_argument("--assets-root", type=Path, default=env("ASSETS_DIR"),
                   help="ROBOQUIZ_ASSETS_DIR (the simulator's Assets/: Object/RoboDojo/...)")
    p.add_argument("--contracts", type=Path, default=None,
                   help="contracts directory (default: contracts/ of the Track 1 data root, $ROBOQUIZ_DATA_ROOT/track1): "
                        "reads roboquiz600.tasks.v1.json and ood24.conditions.v1.json, writes scenes/ and the "
                        "asset-geometry tables")
    p.add_argument("--registry", type=Path, help="task registry (default: <contracts>/id24.tasks.v1.json)")
    p.add_argument("--conditions", type=Path, help="OOD condition catalog (default: <contracts>/ood24.conditions.v1.json)")
    p.add_argument("--simulator-root", type=Path, default=None,
                   help="RoboQuiz simulator/ (default: $ROBOQUIZ_SIMULATOR_ROOT, simulator_root of the machine "
                        "file, or this checkout's simulator/)")
    p.add_argument("--only", action="append", default=[], help="task names to freeze (debugging)")
    args = p.parse_args()
    if args.contracts is None:
        from agentbench.datapaths import data_root

        args.contracts = data_root() / "contracts"
    SIMULATOR[0] = (args.simulator_root or simulator_root()).resolve()
    if args.scene_root is None or args.assets_root is None:
        p.error("set ROBOQUIZ_DATA_ROOT and ROBOQUIZ_ASSETS_DIR (or pass --scene-root / --assets-root)")
    args.scene_root, args.assets_root = Path(args.scene_root).absolute(), Path(args.assets_root).absolute()
    # the engine's portable digests (case contracts, asset tables) name these roots: bind them to what we build for
    os.environ.update(ROBOQUIZ_DATA_ROOT=str(Path(args.scene_root).absolute()),
                      ROBOQUIZ_ASSETS_DIR=str(Path(args.assets_root).absolute()),
                      ROBOQUIZ_SIMULATOR_ROOT=str(SIMULATOR[0]), E2RUA_DATA=str(args.contracts.parent.absolute()))

    packaged = args.contracts / "roboquiz600.tasks.v1.json"
    args.registry = args.registry or (packaged if packaged.is_file() else args.contracts / "id24.tasks.v1.json")
    PACKAGE_ROOT[0] = args.contracts.parent
    DATA_ROOT[0] = args.scene_root
    # eval_scenes/ (the Hub's copy; download_data.py also links raw -> eval_scenes), unless raw/ is a directory of
    # its own (maintainers building from the recordings); the case records name the directory they were built from
    raw_dir, recordings = DATA_ROOT[0] / "eval_scenes", DATA_ROOT[0] / "raw"
    if recordings.is_dir() and not (raw_dir.is_dir() and recordings.resolve() == raw_dir.resolve()):
        raw_dir = recordings
    REBASE.update(raw=raw_dir, eval_scenes=raw_dir, Assets=Path(args.assets_root).absolute())
    EPISODES[0] = raw_dir
    args.conditions = args.conditions or args.contracts / "ood24.conditions.v1.json"
    output = args.contracts / "scenes"
    bundle = Path(args.scene_root) / BUNDLE
    if not (bundle / "EVALUATION_INDEX.json").is_file() and (Path(args.scene_root) / "data/eval/EVALUATION_INDEX.json").is_file():
        bundle = Path(args.scene_root) / "data/eval"
    index = read_json(bundle / "EVALUATION_INDEX.json")
    registry = {t["task_name"]: t for t in read_json(args.registry)["tasks"]}
    conditions = {(c["task_name"], c["slot"]): c for c in read_json(args.conditions)["cases"]}
    by_release = defaultdict(list)
    for member in index["members"]:
        if args.only and member["task"] not in args.only:
            continue
        directory = raw_dir / episode_relative(member["source_hdf5"]).parent
        if not directory.is_dir():
            raise FileNotFoundError(f"episode of {member['task']}/{member['case_id']} not under {raw_dir}: {directory}")
        member = dict(member, source_hdf5=str(directory / Path(member["source_hdf5"]).name),
                      recorded_hdf5=member["source_hdf5"])
        setting = SETTING_OF[member["family"]]
        slot = f"{setting}{int(member['episode_index']) + 1}"
        condition = conditions.get((member["task"], slot)) if setting in OOD_FAMILY else None
        row = freeze(member, bundle, registry[member["task"]], condition)
        by_release[RELEASE[setting]].append(row)
        print(f"{row['case_id']:70s} {Path(row['source_directory']).relative_to(args.scene_root)}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    built = []
    for release, rows in sorted(by_release.items()):
        rows.sort(key=lambda r: (r["task_name"], r["layout_id"]))
        tasks = {}
        for row in rows:
            t = tasks.setdefault(row["task_name"], {"semantic_task_name": row["semantic_task_name"],
                                                    "process_vqa_policy": row["process_vqa_policy"],
                                                    "native_score_kind": row["scoring"]["score_kind"], "case_ids": []})
            t["case_ids"].append(row["case_id"])
        value = {"schema": "agentbench.id24.scenes.v1", "name": release, "split": SPLIT[release],
                 "revision": "roboquiz600", "evaluation_bundle": BUNDLE,
                 "evaluation_index_sha256": file_binding(bundle / "EVALUATION_INDEX.json", "index")["sha256"],
                 "task_count": len(tasks), "case_count": len(rows), "scene_count": len(rows),
                 "tasks": tasks,
                 "identity_policy": "ID1-5/V1-5/S1-5/B1-5/REC1-5 are the bundle's episodes 0-4 of each task and "
                                    "condition, in bundle order.",
                 "private_evaluator_input": True, "cases": rows}
        path = output / f"{release}.json"
        with open(path, "x") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=1)
            stream.write("\n")
        geometry = args.contracts / f"{release.split('-')[1]}.asset-geometry.v1.json"
        table = asset_table(value, path, args.assets_root, SIMULATOR[0])
        write_new(geometry, table)
        print(json.dumps({"output": str(path), "cases": len(rows),
                          "per_setting": Counter(r["case_label"].rstrip("12345") for r in rows),
                          "asset_geometry": str(geometry), "assets": len(table["assets"])}))
        built += [path, geometry]
    register(args.contracts.parent, built)


def register(root, paths):
    """Add the locally built tables to the package's MANIFEST.json (the engine checks its tables against it)."""
    manifest = Path(root) / "MANIFEST.json"
    value = read_json(manifest) if manifest.is_file() else {"schema": "e2rua.data-manifest.v1", "files": {}}
    for path in paths:
        value["files"][Path(path).relative_to(root).as_posix()] = {"sha256": sha256(path),
                                                                    "bytes": Path(path).stat().st_size}
    manifest.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"manifest": str(manifest), "registered": len(paths)}))


if __name__ == "__main__":
    main()
