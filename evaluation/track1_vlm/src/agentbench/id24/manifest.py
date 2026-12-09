"""Identity and offline validation for the source-bound ID24 scene release.

The manifest is private evaluator input. It contains task truth and production
bindings; it is never itself a policy observation. Admission to a simulator is
separate from loading a manifest or resolving its logical Case identities.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from agentbench.contracts import Case
from agentbench.datapaths import portable

SCHEMA = "agentbench.id24.scenes.v1"
RELEASE = "unibench-id24-v1"
OOD_RELEASE = "unibench-ood24-v1"
# Failure recovery: the recorded episode is replayed up to its failure end,
# then the model takes over (REC1..REC5, layout_id 40-44). The shared RoboQuiz
# evaluation set records failures for all 24 tasks (conveyor included).
REC_RELEASE = "unibench-rec24-v1"
REC_TASKS_EXCLUDED = frozenset()
SOURCE = "unibench_id24"
# Both releases share the source-bound record schema and runtime backends. OOD
# slots are V1..V5 / S1..S5 / B1..B5 at layout_id 10-14 / 20-24 / 30-34.
RELEASES = {
    RELEASE: dict(split="id", cases=120, per_task=5, layout_ids=tuple(range(5))),
    OOD_RELEASE: dict(split="ood", cases=360, per_task=15,
                      layout_ids=tuple(range(10, 15)) + tuple(range(20, 25)) + tuple(range(30, 35))),
    REC_RELEASE: dict(split="rec", cases=120, per_task=5, layout_ids=tuple(range(40, 45))),
}
OOD_FAMILIES = {1: ("V", "visual"), 2: ("S", "semantic"), 3: ("B", "behavior")}
EXPECTED_TASKS = frozenset({
    "arrange_largest_number", "build_tower", "classify_objects_by_language",
    "clear_keyboard_then_close_laptop", "cover_blocks", "find_category_outlier",
    "fold_clothes", "hang_mugs", "hold_button_until_cue", "hold_water_mug",
    "imitate_sorting_sequence", "insert_key", "match_and_pick_from_conveyor",
    "mirror_pair_layout", "pack_mixed_objects_into_box_v1", "place_between_references",
    "play_stacking_toy", "pour_liquid_into_cup", "press_by_number", "push_T",
    "set_button_colors", "solve_equation", "stack_bowls", "store_tools_in_toolbox",
})
_SHA = re.compile(r"^[0-9a-f]{64}$")


class ManifestError(ValueError):
    """A frozen input changed, or an ID24 manifest is malformed."""


def slot_label(release: str, layout_id: int) -> str:
    """ID1..ID5 for ID24; V1..V5/S1..S5/B1..B5 for OOD24."""
    if release == RELEASE:
        return f"ID{layout_id + 1}"
    if release == OOD_RELEASE and layout_id in RELEASES[OOD_RELEASE]["layout_ids"]:
        return f"{OOD_FAMILIES[layout_id // 10][0]}{layout_id % 10 + 1}"
    if release == REC_RELEASE and layout_id in RELEASES[REC_RELEASE]["layout_ids"]:
        return f"REC{layout_id - 39}"
    raise ManifestError(f"Invalid layout id {layout_id} for {release}")


def case_key(release: str, task: str, layout_id: int) -> str:
    return f"{release}/{task}/{slot_label(release, layout_id)}"


def release_of(value) -> str:
    """Release of a record, Case or case_id string."""
    case_id = value if isinstance(value, str) else (
        value.get("case_id") if isinstance(value, dict) else (getattr(value, "id24_record", None) or {}).get("case_id"))
    if not isinstance(case_id, str):
        raise ManifestError("Case identity required")
    release = case_id.split("/", 1)[0]
    if release not in RELEASES:
        raise ManifestError("Unknown scene release: " + release)
    return release


def is_ood(value) -> bool:
    return release_of(value) == OOD_RELEASE


def source_manifest_path(row: dict) -> str:
    """Bound episode manifest (OOD cases without one bind their instruction view)."""
    return row.get("manifest_path") or str(Path(row["payload_directory"]) / "episode_manifest.json")


def resolve_field(document, field: str):
    actual = document
    for part in field.strip("/").split("/"):
        actual = actual[int(part)] if isinstance(actual, list) else actual[part]
    return actual


def canonical_sha(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":")).encode()).hexdigest()


def file_sha(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha(value: Any, label: str) -> None:
    if not isinstance(value, str) or not _SHA.fullmatch(value):
        raise ManifestError(f"Invalid SHA256: {label}")


def _array_digest(array) -> str:
    """Hash numeric HDF5 slice bytes with dtype and shape bound explicitly."""
    header = json.dumps({"dtype": str(array.dtype), "shape": list(array.shape)},
                        sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(header + b"\0" + array.tobytes(order="C")).hexdigest()


def verify_initial_slices(records: list[dict]) -> None:
    if not records:
        return
    try:
        import h5py
    except ImportError as exc:
        raise ManifestError("h5py is required to verify frozen HDF5 initial slices") from exc
    for item in records:
        with h5py.File(item["path"], "r") as handle:
            for bound in item["datasets"]:
                ds = handle[bound["dataset"]]
                # a Track 1 package cut holds frame 0 only and keeps the recording's full shape as an attribute
                shape = [int(n) for n in ds.attrs["source_shape"]] if "source_shape" in ds.attrs else list(ds.shape)
                if shape != bound["source_shape"] or str(ds.dtype) != bound["dtype"]:
                    raise ManifestError(f"Changed initial dataset shape/dtype: {item['path']}:{ds.name}")
                selection = bound["selection"]
                fixed = {"bbox", "native_vertex_indexing/authored_to_physics",
                         "native_vertex_indexing/physics_to_authored_representative"}
                if selection not in {"0:1", "all"} or (
                    selection == "all" and ds.shape and bound["dataset"] not in fixed
                ):
                    raise ManifestError(f"Unsafe initial slice selection: {item['path']}:{ds.name}")
                value = ds[0:1] if selection == "0:1" else ds[()]
                if _array_digest(value) != bound["sha256"]:
                    raise ManifestError(f"Changed initial dataset: {item['path']}:{ds.name}")


def validate_manifest(value: dict, *, verify_files: bool = False, case_ids: set[str] | None = None) -> None:
    release = value.get("name")
    spec = RELEASES.get(release)
    if value.get("schema") != SCHEMA or spec is None or value.get("split") != spec["split"]:
        raise ManifestError("Expected the unibench-id24-v1 or unibench-ood24-v1 manifest")
    records = value.get("cases")
    if not isinstance(records, list) or len(records) != spec["cases"]:
        raise ManifestError(f"{release} requires exactly {spec['cases']} cases")
    counts = Counter(row.get("task_name") for row in records)
    tasks = EXPECTED_TASKS - REC_TASKS_EXCLUDED if release == REC_RELEASE else EXPECTED_TASKS
    if set(counts) != tasks or any(n != spec["per_task"] for n in counts.values()):
        raise ManifestError(f"{release} requires exactly 24 tasks with {spec['per_task']} cases each")
    if case_ids is not None and not set(case_ids).issubset({row.get("case_id") for row in records}):
        raise ManifestError("Selected case outside the frozen release")
    seen: set[str] = set()
    verified: dict[str, str] = {}
    for row in records:
        task, index = row.get("task_name"), row.get("layout_id")
        if not isinstance(task, str) or not re.fullmatch(r"[A-Za-z0-9_]+", task):
            raise ManifestError("Invalid task identity")
        if type(index) is not int or index not in spec["layout_ids"]:
            raise ManifestError(f"Invalid case index for {task}")
        key = case_key(release, task, index)
        if row.get("case_id") != key or key in seen:
            raise ManifestError(f"Duplicate or invalid case ID: {key}")
        seen.add(key)
        verify_row_files = verify_files and (case_ids is None or key in case_ids)
        if row.get("split") != spec["split"]:
            raise ManifestError(f"Case split differs from its release: {key}")
        if release == OOD_RELEASE:
            ood = row.get("ood24") or {}
            family = OOD_FAMILIES[index // 10][1]
            if (ood.get("release") != OOD_RELEASE or ood.get("family") != family
                    or ood.get("slot") != slot_label(release, index) or not isinstance(ood.get("condition"), dict)):
                raise ManifestError(f"OOD condition identity invalid: {key}")
        if release == REC_RELEASE:
            rec = row.get("rec24") or {}
            takeover = rec.get("takeover") or {}
            if (rec.get("release") != REC_RELEASE or rec.get("slot") != slot_label(release, index)
                    or type(takeover.get("sample")) is not int or type(takeover.get("control_ticks")) is not int
                    or takeover["control_ticks"] <= 0):
                raise ManifestError(f"Failure takeover identity invalid: {key}")
        for field in ("source_directory", "payload_directory"):
            if not isinstance(row.get(field), str) or not Path(row[field]).is_absolute():
                raise ManifestError(f"Absolute {field} required: {key}")
        instruction = row.get("instruction", {})
        if not isinstance(instruction.get("text"), str) or not instruction["text"].strip():
            raise ManifestError(f"Missing instruction: {key}")
        _sha(instruction.get("sha256"), f"{key}/instruction")
        if hashlib.sha256(instruction["text"].encode()).hexdigest() != instruction["sha256"]:
            raise ManifestError(f"Instruction digest mismatch: {key}")
        files = row.get("files", [])
        if not files:
            raise ManifestError(f"Missing dependency bindings: {key}")
        file_paths: dict[str, dict] = {}
        for entry in files:
            path = entry.get("path")
            if not isinstance(path, str) or not Path(path).is_absolute() or path in file_paths:
                raise ManifestError(f"Invalid/duplicate dependency path: {key}")
            _sha(entry.get("sha256"), f"{key}/{path}")
            if not entry.get("role"):
                raise ManifestError(f"Missing dependency role: {path}")
            file_paths[path] = entry
            if verify_row_files:
                try:
                    actual = verified.setdefault(path, file_sha(path)) if path not in verified else verified[path]
                except OSError as exc:
                    raise ManifestError(f"Missing frozen dependency: {path}") from exc
                if actual != entry["sha256"]:
                    raise ManifestError(f"Changed frozen dependency: {path}")
        if instruction.get("source_path") not in file_paths:
            raise ManifestError(f"Instruction source is not frozen: {key}")
        runtime = row.get("runtime", {})
        for dependency in runtime.get("source_files", []):
            frozen_file = file_paths.get(dependency.get("path"))
            if frozen_file is None or frozen_file["sha256"] != dependency.get("sha256"):
                raise ManifestError(f"Runtime dependency is not bound: {key}")
        if runtime.get("task_source") is not None:
            task_source = runtime["task_source"]
            frozen_file = file_paths.get(task_source.get("path"))
            if frozen_file is None or frozen_file["sha256"] != task_source.get("sha256"):
                raise ManifestError(f"Runtime task source is not bound: {key}")
        source_manifest = file_paths.get(source_manifest_path(row))
        if source_manifest is None or row.get("manifest_sha256") != source_manifest["sha256"]:
            raise ManifestError(f"Source manifest identity is not bound: {key}")
        if row.get("layout_sha256") is not None:
            layout = file_paths.get(str(Path(row["payload_directory"]) / "layout.json"))
            if layout is None or row["layout_sha256"] != layout["sha256"]:
                raise ManifestError(f"Layout identity is not bound: {key}")
        for item in row.get("initial_state_slices", []):
            if not Path(item.get("path", "")).is_absolute() or item.get("method") != "hdf5_initial_slice_v1":
                raise ManifestError(f"Invalid initial HDF5 binding: {key}")
            for bound in item.get("datasets", []):
                _sha(bound.get("sha256"), f"{key}/{bound.get('dataset')}")
                if bound.get("selection") not in {"0:1", "all"}:
                    raise ManifestError(f"Invalid initial HDF5 slice: {key}")
        for document_name, document in row.get("source_documents", {}).items():
            binding = row.get("source_document_bindings", {}).get(document_name, {})
            if binding.get("path") not in file_paths or binding.get("content_sha256") != canonical_sha(document):
                raise ManifestError(f"Unbound private source document: {key}/{document_name}")
            if binding.get("file_sha256") != file_paths[binding["path"]]["sha256"]:
                raise ManifestError(f"Source document file binding differs: {key}/{document_name}")
            if verify_row_files:
                actual_doc = json.loads(Path(binding["path"]).read_text())
                if canonical_sha(actual_doc) != binding["content_sha256"]:
                    raise ManifestError(f"Source document differs from frozen file: {key}/{document_name}")
        _sha(row.get("manifest_sha256"), f"{key}/source manifest")
        _sha(row.get("initialization_sha256"), f"{key}/initialization")
        # over the portable form (roots as tokens), so the digest is the same on every machine with the same data
        expected = canonical_sha(portable({"files": files, "initial_state_slices": row.get("initial_state_slices", [])}))
        if row["initialization_sha256"] != expected:
            raise ManifestError(f"Initialization digest mismatch: {key}")
        if row.get("launch_eligible") is not False:
            raise ManifestError(f"This source freeze has no simulator qualification: {key}")
        if verify_row_files:
            source = json.loads(Path(instruction["source_path"]).read_text())
            if resolve_field(source, instruction["field"]) != instruction["text"]:
                raise ManifestError(f"Instruction differs from authority: {key}")
            verify_initial_slices(row.get("initial_state_slices", []))


def load_manifest(path: str | Path, verify_files: bool = False) -> dict:
    """Load/validate the private release; optional verification reads source files.

    ``verify_files=False`` validates the complete schema and internal identity
    links without assuming this machine mounts the source directories.
    It does not assert that a simulator can restore these scenes.
    """
    path = Path(path)
    value = json.loads(path.read_text())
    validate_manifest(value, verify_files=verify_files)
    return dict(value, sha256=file_sha(path))


def resolve_cases(manifest: dict) -> list[Case]:
    """Resolve logical identities only; legacy native reset is not compatible.

    For Conveyor the initialization digest occupies Case.layout_sha256 because
    there is no layout.json; the ID24 adapter must use the explicit record.
    ``source=unibench_id24`` prevents a caller silently treating these as old ID.
    """
    validate_manifest(manifest)
    return [Case(task_name=row["task_name"], layout_id=row["layout_id"],
                 source_episode_id=row["source_episode_id"], scene_seed=row["scene_seed"],
                 directory=Path(row["payload_directory"]),
                 manifest_sha256=row["manifest_sha256"],
                 layout_sha256=row.get("layout_sha256") or row["initialization_sha256"],
                 source=SOURCE, native_seed=row["scene_seed"], id24_record=row)
            for row in manifest["cases"]]
