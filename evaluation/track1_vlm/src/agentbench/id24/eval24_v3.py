"""evaluation24 v3 (2026-10-29): model wording and classify ID membership.

The upstream v3 bundle
(``evaluation24_sdk_ee20_25hz_episode_mp4_instruction_20261029_v3``) keeps
every episode, frame, action and native success rule. It changes two things
the evaluator must follow:

* Model-facing wording of eight scenes (ID and OOD) plus the Play and
  Classify ID object names. The model sees the v3 text; scene/program files,
  the native state machine and success logic keep the recording's own text.
  The pinned table binds each row to the current case contract and the v3
  source mapping, so a case never silently changes wording.
* Classify ID1..ID5 are the evaluation24 ``eval25_max8_20261026_v1`` episodes
  (the first ID24 freeze used the retired ``legacy_curated`` set). Those five
  records resolve to small supplementary asset, execution-lock and
  calibration tables; every other case keeps its frozen v1 table, so earlier
  results on unchanged cases stay valid.

A sealed result counts for a case only when it was produced for the current
case contract with the current model wording (``counts_for_case``).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from ..datapaths import contract, manifest_sha256, pinned_file
from ..storage import fingerprint, read_json, case_digest

INSTRUCTIONS = contract("eval24.instruction-revision.v3.json")
# Supplementary per-case tables for the re-membered classify ID cases (same schema as the release tables they
# extend). Every table must match the data package's MANIFEST.json.
SUPPLEMENTS = {
    "asset_geometry": "id24.asset-geometry.v3-classify.json",
    "execution_locks": "id24.execution-locks.v3-classify.json",
    "case_calibration": "id24.case-calibration.v3-classify.json",
}
RULE = "evaluation24_v3_instruction_revision"


class Eval24V3Error(ValueError):
    """A v3 table changed or does not bind the current case."""


@lru_cache(maxsize=4)
def _load(path, modified_ns, size):
    return read_json(Path(path))


def _pinned(path):
    """The table at ``path`` (None without a data package); a changed or missing table is an error."""
    if not path.is_file():
        if manifest_sha256(path) is not None:
            raise Eval24V3Error("eval24_v3_table_missing: " + path.name)
        return None
    if not pinned_file(path):
        raise Eval24V3Error("eval24_v3_table_changed: " + path.name)
    stat = path.stat()
    return _load(str(path), stat.st_mtime_ns, stat.st_size)


def instruction_table():
    return _pinned(INSTRUCTIONS)


def revised_instruction(case):
    """The v3 row for ``case``, or None when its wording did not change."""
    table = instruction_table()
    if table is None:
        return None
    row = table["cases"].get(case.get("case_id"))
    # A row is authority only for the exact frozen case. Any other record
    # (an edited or synthetic case) is not that case; the contract-bound
    # calibration, asset and lock tables reject it before it can run.
    if row is None or row["case_contract_sha256"] != case_digest(case):
        return None
    if row["scene_instruction"] != (case.get("instruction") or {}).get("text"):
        raise Eval24V3Error("eval24_v3_instruction_case_changed")
    return row


def supplement_path(kind, record_or_case_id):
    """Supplementary table for a re-membered case, else None.

    A record must match the frozen contract in the supplement; a bare case id
    (release-level routing) only needs membership.
    """
    path = contract(SUPPLEMENTS[kind])
    table = _pinned(path)
    if table is None:
        return None
    case_id = record_or_case_id if isinstance(record_or_case_id, str) else (record_or_case_id or {}).get("case_id")
    members = table.get("v3_members") or {}
    if case_id not in members:
        return None
    if not isinstance(record_or_case_id, str) and members[case_id] != fingerprint(record_or_case_id):
        raise Eval24V3Error("eval24_v3_supplement_case_changed")
    return path


def is_supplement(path):
    return Path(path).name in SUPPLEMENTS.values()


def supplement_digest(path):
    """The MANIFEST.json sha256 of a supplementary table, else None."""
    return manifest_sha256(path) if is_supplement(path) else None


def counts_for_case(case, result):
    """Whether a sealed result.json represents ``case`` under v3."""
    from .instructions import model_instruction
    receipt = (result or {}).get("instruction") or {}
    if receipt.get("case_contract_sha256") not in (None, case_digest(case)):
        return False
    return receipt.get("model_facing") == model_instruction(case)["text"]


def reuse_counts_for_case(case, row):
    """A reused robodojo17 row (its own robodojo17 episode) counts only while
    the ID case keeps its original member and wording."""
    return "eval24_v3_member" not in case and revised_instruction(case) is None
