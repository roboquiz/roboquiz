"""Case-bound ID24 physical assets; independent of the legacy geometry pack.

The frozen table establishes asset identity and authored, unscaled bounds.
It is not a reset/visibility/semantic qualification. In particular an articulated
asset's authored bbox cannot establish its current articulated center.
"""

from __future__ import annotations

import copy
from functools import lru_cache
from pathlib import Path
import posixpath

from ..datapaths import contract
from ..geometry import vector
from ..storage import file_sha, fingerprint, read_json, case_digest, table_digest

PATH = contract("id24.asset-geometry.v1.json")
OOD_PATH = contract("ood24.asset-geometry.v1.json")
REC_PATH = contract("rec24.asset-geometry.v1.json")
SCHEMA = "agentbench.id24.asset-geometry.v1"


def registry_path(record_or_case_id):
    """The frozen asset table of the record's release (ID24 or OOD24), or the
    evaluation24 v3 supplement of a re-membered ID case."""
    from .eval24_v3 import supplement_path
    from .manifest import ManifestError, OOD_RELEASE, REC_RELEASE, release_of
    try:
        release = release_of(record_or_case_id)
    except ManifestError:
        return PATH
    if release == OOD_RELEASE:
        return OOD_PATH
    if release == REC_RELEASE:
        return REC_PATH
    return supplement_path("asset_geometry", record_or_case_id) or PATH
KINDS = {"Rigid", "Geometry", "Articulation"}


@lru_cache(maxsize=2)
def _load(path):
    value = read_json(Path(path))
    if value.get("schema") != SCHEMA:
        raise ValueError("id24_asset_registry_schema_invalid")
    return value


def _registry():
    """The frozen ID24 table."""
    return _load(str(PATH))


def _registry_for(record_or_case_id):
    path = registry_path(record_or_case_id)
    return _registry() if path == PATH else _load(str(path))


def validate_registry_path(path):
    """An external path may mirror a frozen table, never substitute old gold."""
    from .eval24_v3 import SUPPLEMENTS
    supplement = contract(SUPPLEMENTS["asset_geometry"])
    frozen = {PATH, OOD_PATH, REC_PATH, supplement}
    if file_sha(Path(path)) not in {file_sha(p) for p in frozen if p.is_file()}:
        raise ValueError("id24_asset_registry_must_match_frozen_id24_table")


def _case(record):
    matches = [c for c in _registry_for(record)["cases"] if c["case_id"] == record["case_id"]]
    if len(matches) != 1 or matches[0]["case_contract_sha256"] != case_digest(record):
        raise ValueError("id24_asset_case_contract_changed")
    case = matches[0]
    declared = (record.get("runtime", {}).get("production_episode_binding") or {}).get("asset_root")
    if declared is not None and declared != case["asset_root"]:
        raise ValueError("id24_asset_root_changed")
    return case


def _asset(asset_id, record=None):
    asset = (_registry() if record is None else _registry_for(record))["assets"][asset_id]
    if fingerprint(asset["metadata"]) != asset["metadata_fingerprint"]:
        raise ValueError("id24_asset_metadata_registry_corrupt")
    vertices = asset["metadata"]["geometry"]["aligned_bbox"]["vertices"]
    if not isinstance(vertices, list) or len(vertices) != 8:
        raise ValueError("id24_asset_bbox_invalid")
    points = [vector(v, 3) for v in vertices]
    lo = [min(p[i] for p in points) for i in range(3)]
    hi = [max(p[i] for p in points) for i in range(3)]
    if (lo != asset["local_bbox_min"] or hi != asset["local_bbox_max"]
        or any(a > b for a, b in zip(lo, hi))):
        raise ValueError("id24_asset_bbox_registry_corrupt")
    return asset


def _receipt(case, *, verified):
    cid = case["case_id"]
    return {
        "schema": "agentbench.id24.case-assets.v1",
        "case_id": cid,
        "case_contract_sha256": case["case_contract_sha256"],
        "registry_sha256": table_digest(registry_path(cid)),
        "asset_root": case["asset_root"],
        "files_verified": verified,
        "assets": [{
            "asset_id": row["asset_id"], "asset_path": row["asset_path"],
            "metadata_path": row["metadata_path"],
            "asset_sha256": _asset(row["asset_id"], cid)["asset_sha256"],
            "metadata_sha256": _asset(row["asset_id"], cid)["metadata_sha256"],
            "description_path": row["description_path"],
            "description_sha256": _asset(row["asset_id"], cid)["description_source"].get("sha256"),
        } for row in case["assets"]],
    }


def verify_case_assets(record):
    """Read the exact case's live source bytes before starting its simulator.

    Uses the production asset-root receipt for new tasks, the pinned native
    root for other tasks, and no environment-dependent or legacy fallback.
    Call with the original frozen record, before adding execution-lock fields.
    """
    case = _case(record)
    for row in case["assets"]:
        asset = _asset(row["asset_id"], record)
        # Native layout rows of type "cluttered" keep their kind but load from
        # the official Clutter folder (env/scene_manager/layout_manager.py).
        folder_kind = asset.get("folder_kind", asset["kind"])
        folder = Path(case["asset_root"]) / "Object/RoboDojo" / folder_kind / asset["category"] / f'{asset["category_idx"]:05d}'
        # Match native loading preference: a newly added usdz cannot shadow a
        # previously frozen usd even when that usd's bytes remain unchanged.
        loaded = folder / "object.usdz"
        if not loaded.is_file():
            loaded = folder / "object.usd"
        if str(loaded) != row["asset_path"]:
            raise ValueError("id24_asset_load_path_changed")
        for path_key, digest_key in (("asset_path", "asset_sha256"), ("metadata_path", "metadata_sha256")):
            if file_sha(Path(row[path_key])) != asset[digest_key]:
                raise ValueError("id24_asset_source_bytes_changed:" + path_key)
        description = asset["description_source"]
        path = Path(row["description_path"])
        if path.is_file() != description["present"] or description["present"] and file_sha(path) != description["sha256"]:
            raise ValueError("id24_asset_description_changed")
    return _receipt(case, verified=True)


def compile_case_geometry(record, *, verify_files=False):
    """Return geometry.py-compatible bounds and their case-scoped receipt."""
    case = _case(record)
    receipt = verify_case_assets(record) if verify_files else _receipt(case, verified=False)
    assets = []
    for row in case["assets"]:
        asset = _asset(row["asset_id"], record)
        assets.append({k: copy.deepcopy(asset[k]) for k in (
            "kind", "category", "category_idx", "asset_sha256", "metadata_sha256",
            "local_bbox_min", "local_bbox_max", "status",
        )} | {"asset_path": row["asset_path"], "metadata_path": row["metadata_path"]})
    if len({(a["kind"], a["category"], a["category_idx"]) for a in assets}) != len(assets):
        raise ValueError("id24_case_asset_key_not_unique")
    return {"assets": assets, "receipt": receipt}


def bind_snapshot_assets(record, object_metadata, *, verified_receipt):
    """Match actual frame-0 loaded config/metadata to verified physical files.

    Native metadata normalizes missing active/passive to {} and adds model_id
    and description. We compare these source fields explicitly; instance
    poses and state-dependent visual attributes are not substituted here.
    """
    case = _case(record)
    if verified_receipt != _receipt(case, verified=True):
        raise ValueError("id24_snapshot_asset_verification_receipt_invalid")
    index = {(_asset(r["asset_id"], record)["kind"], _asset(r["asset_id"], record)["category"], _asset(r["asset_id"], record)["category_idx"]): r for r in case["assets"]}
    expected = {o["label"]: o for o in case["objects"] if o["kind"] in KINDS}
    if set(expected) - set(object_metadata):
        raise ValueError("id24_snapshot_asset_inventory_incomplete")
    bound = {}
    for label, actual in object_metadata.items():
        if actual["kind"] not in KINDS:
            continue
        config, metadata = actual["instance_config"], actual["metadata"]
        key = actual["kind"], config["category"], config["category_idx"]
        row = index.get(key)
        if row is None:
            raise ValueError("id24_snapshot_asset_not_in_case:" + label)
        source = expected.get(label)
        if source is None and record["task_name"] != "match_and_pick_from_conveyor":
            raise ValueError("id24_snapshot_unexpected_object:" + label)
        if source and (key != (source["kind"], source["category"], source["category_idx"])
                       or vector(config.get("scale", [1, 1, 1]), 3) != vector(source.get("scale", [1, 1, 1]), 3)):
            raise ValueError("id24_snapshot_asset_or_scale_changed:" + label)
        # The native loader preserves ROOT_DIR's ``env/..`` segment. Compare
        # absolute POSIX paths lexically, without resolving asset-root aliases
        # or accepting a different source file with the same basename/hash.
        loaded_path = config.get("usd_path")
        if (not isinstance(loaded_path, str) or not posixpath.isabs(loaded_path)
            or posixpath.normpath(loaded_path) != posixpath.normpath(row["asset_path"])):
            raise ValueError("id24_snapshot_loaded_usd_changed:" + label)
        asset = _asset(row["asset_id"], record)
        for field in ("geometry", "active", "passive"):
            if metadata.get(field, {}) != asset["metadata"].get(field, {}):
                raise ValueError("id24_snapshot_asset_metadata_changed:" + label + ":" + field)
        if metadata.get("model_id") != key[2]:
            raise ValueError("id24_snapshot_asset_model_id_changed:" + label)
        desc = asset["description_source"]
        if desc["present"]:
            expected_desc = desc["document"].get("description", [])
            if isinstance(expected_desc, str):
                expected_desc = [expected_desc] if expected_desc else []
            if metadata.get("description") != expected_desc:
                raise ValueError("id24_snapshot_asset_description_changed:" + label)
        elif "description" in metadata:
            raise ValueError("id24_snapshot_asset_description_unbound:" + label)
        bound[label] = {
            "kind": key[0], "category": key[1], "category_idx": key[2],
            "asset_id": row["asset_id"], "asset_sha256": asset["asset_sha256"],
            "metadata_sha256": asset["metadata_sha256"],
            "description_sha256": desc.get("sha256"),
            "captured_metadata_sha256": fingerprint(metadata),
            "captured_config_sha256": fingerprint(config),
        }
    return {"schema": "agentbench.id24.snapshot-assets.v1", "case_id": case["case_id"],
            "case_contract_sha256": case_digest(record), "registry_sha256": table_digest(registry_path(record)),
            "files_verified": True, "objects": bound}


def _variant_assets(case):
    # These are the same category roles as SceneFacts, not additional aliases.
    # The only v3 task with per-USD identity names is imitate_sorting_sequence.
    if "/imitate_sorting_sequence/" not in case["case_id"]:
        return {}
    values = {}
    for row in case["assets"]:
        asset = _asset(row["asset_id"], case["case_id"])
        term = {"garage": "figurine", "toy_car": "toy_car"}.get(asset["category"])
        if term is not None:
            if term in values and values[term] != asset["asset_sha256"]:
                raise ValueError("id24_asset_variant_role_ambiguous")
            values[term] = asset["asset_sha256"]
    return values


def build_asset_context(record, snapshot_assets, *, snapshot_sha256, bindings_sha256):
    """Bind existing reviewed v3 USD aliases to this actual reset only."""
    case = _case(record)
    if (snapshot_assets.get("case_contract_sha256") != case_digest(record)
        or snapshot_assets.get("registry_sha256") != table_digest(registry_path(record))
        or snapshot_assets.get("files_verified") is not True):
        raise ValueError("id24_asset_context_actual_binding_required")
    assets = _variant_assets(case)
    actual_hashes = {o["asset_sha256"] for o in snapshot_assets["objects"].values()}
    if not set(assets.values()) <= actual_hashes:
        raise ValueError("id24_asset_context_variant_not_loaded")
    return {"schema": "agentbench.id24.grading-asset-context.v1", "case_id": case["case_id"],
            "case_contract_sha256": case_digest(record), "registry_sha256": table_digest(registry_path(record)),
            "snapshot_sha256": snapshot_sha256, "bindings_sha256": bindings_sha256,
            "snapshot_assets_sha256": fingerprint(snapshot_assets), "assets": assets}


def verified_asset_context(item):
    """Pure score-time check. Publication additionally rechecks sealed capture.

    This never creates synonyms. Only existing v3 aliases for the same reviewed
    USD SHA become available, scoped to an ID24 private runtime reference.
    """
    provenance = item.get("initial_truth_provenance") or {}
    proof = provenance.get("id24_asset_context")
    if not isinstance(proof, dict) or proof.get("schema") != "agentbench.id24.grading-asset-context.v1":
        return None
    from .manifest import ManifestError, case_key, release_of
    try:
        release = release_of(proof.get("case_id") or "")
        expected_id = case_key(release, item.get("task_name"), item.get("layout_id", -1))
    except ManifestError:
        return None
    cases = [c for c in _registry_for(expected_id)["cases"] if c["case_id"] == proof.get("case_id")]
    if len(cases) != 1:
        return None
    case = cases[0]
    if (case["case_id"] != expected_id or proof.get("case_contract_sha256") != case["case_contract_sha256"]
        or proof.get("registry_sha256") != table_digest(registry_path(expected_id))
        or proof.get("snapshot_sha256") != provenance.get("snapshot_sha256")
        or proof.get("bindings_sha256") != provenance.get("bindings_sha256")
        or proof.get("case_contract_sha256") != item.get("provenance", {}).get("case_contract_sha256")
        or proof.get("assets") != _variant_assets(case)
        or not isinstance(proof.get("snapshot_assets_sha256"), str) or len(proof["snapshot_assets_sha256"]) != 64):
        return None
    return copy.deepcopy(proof)
