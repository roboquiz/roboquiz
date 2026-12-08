"""Upgrade only VQA compilation of sealed ID24 pixels; never reset a simulator."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import re
import subprocess
import sys
from collections import Counter

from ..contracts import InitialSnapshot
from ..native16.archive import _source, _json
from ..providers import validate_initial_request_scope
from ..qualification import fullsnapshot_binding, validate_initial_review
from ..storage import file_sha, fingerprint, read_json, seal_directory, verify_directory, write_new
from .asset_geometry import PATH as ASSET_PATH
from .manifest import load_manifest, validate_manifest
from .oracle import ID24SnapshotOracle
from .visual_audit import _disjoint, _require


def _binding_files(checkout, bindings, *, data_package=False):
    """Every executable compiler/registry file named by the old report is pinned.

    With ``data_package`` (the current checkout), ``data/<name>`` tables that moved to the data package are read
    from its ``contracts/`` directory.
    """
    from ..datapaths import contracts_dir

    rows = {}
    for group in ("compiler_files", "id24_compiler_files", "registries"):
        _require(isinstance(bindings.get(group), dict) and bindings[group], "old_compiler_files_missing")
        for name, digest in bindings[group].items():
            relative = Path(name)
            _require(not relative.is_absolute() and ".." not in relative.parts, "compiler_path_invalid")
            path, root = checkout / "src/agentbench" / relative, checkout
            if data_package and not path.exists() and relative.parts[0] == "data":
                path, root = contracts_dir() / Path(*relative.parts[1:]), contracts_dir().resolve()
            _require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(root), "compiler_file_missing")
            _require(file_sha(path) == digest, "old_compiler_file_changed:" + name)
            rows[name] = digest
    return rows


def _verify_checkout(checkout, expected_commit, bindings):
    _require(isinstance(expected_commit, str) and re.fullmatch(r"[0-9a-f]{7,40}", expected_commit), "explicit_old_commit_required")
    def git(*args):
        return subprocess.check_output(["git", "-C", str(checkout), *args], text=True).strip()
    head = git("rev-parse", "HEAD")
    _require(head == git("rev-parse", expected_commit + "^{commit}"), "old_checkout_commit_changed")
    _require(not git("status", "--porcelain", "--untracked-files=all"), "old_checkout_must_be_clean")
    files = _binding_files(checkout, bindings)
    # The migration invokes this exact existing strict verifier, not a
    # caller-supplied script or an unpinned replacement audit implementation.
    helper = checkout / "src/agentbench/id24/visual_audit.py"
    _require(file_sha(helper) == file_sha(Path(__file__).with_name("visual_audit.py")), "old_baseline_verifier_changed")
    return {"checkout": str(checkout), "commit": head, "compiler_files": files,
            "baseline_verifier_sha256": file_sha(helper)}


def _reproduce_old(checkout, capture, manifest, destination):
    code = ("import sys;sys.path.insert(0,sys.argv[1]);"
            "from agentbench.id24.visual_audit import audit_capture;"
            "audit_capture(sys.argv[2],sys.argv[3],sys.argv[4])")
    # -I ignores ambient PYTHONPATH/user-site; -B prevents writes to the frozen
    # old checkout. Only the new audit output is writable by the old compiler.
    subprocess.run([sys.executable, "-I", "-B", "-c", code, str(checkout / "src"),
                    str(capture), str(manifest), str(destination)], check=True, cwd=checkout,
                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def upgrade_capture(capture, manifest, destination, *, old_checkout, old_commit, review=None,
                    assets=ASSET_PATH, question_revision=None):
    """Produce a sealed new truth derivative after strict old-code reproduction.

    A review, if supplied, must use the ORIGINAL capture template and images.
    Only observations/traits are rebound; eligibility overrides and direct
    gold are rejected. Source, assets, instruction and question contracts must
    be identical. An explicit, allowlisted question_revision permits only the
    three proven wording corrections and emits v2; the default remains v1.
    No final-store write is performed by a compiler migration.
    """
    root, entries = _source(capture)
    seal = "manifest.json" if (root / "manifest.json").is_file() else "EVIDENCE_MANIFEST.json"
    verify_directory(root, seal)
    output, old = Path(destination).resolve(), Path(old_checkout).resolve(strict=True)
    _require(not output.exists() and not Path(destination).is_symlink() and _disjoint(root, output)
             and _disjoint(old, output), "new_separate_output_required")
    manifest_path = Path(manifest).resolve(strict=True)
    scenes = load_manifest(manifest_path); validate_manifest(scenes)
    result = _json(root, "check_result.json", entries)
    _require(result.get("status") == "initialization_captured" and result.get("model_calls") == 0, "successful_zero_model_capture_required")
    matches = [c for c in scenes["cases"] if c["case_id"] == result.get("case_id")]
    _require(len(matches) == 1, "capture_case_outside_manifest")
    case = matches[0]
    native = _json(root, "private/native_case.json", entries)
    _require(native.get("source") == "unibench_id24" and native.get("id24_record") == case, "captured_case_changed")
    original = _json(root, "private/initial_dynamic_truth.json", entries)
    old_items = _json(root, "private/grading_manifest.json", entries)["items"]
    old_bindings = original["bindings"]
    old_proof = _verify_checkout(old, old_commit, old_bindings)
    snapshot = InitialSnapshot(result["episode_id"], case["task_name"], case["layout_id"], root / "public",
        _json(root, "public/initial_snapshot.json", entries), _json(root, "private/initial_truth.json", entries),
        _json(root, "private/initial_provenance.json", entries))
    selected = read_json(review) if isinstance(review, (str, Path)) else copy.deepcopy(review)
    if selected is not None:
        selected = validate_initial_review(selected, snapshot, old_items, bindings=old_bindings)
        _require(all("eligibility" not in annotation for annotation in selected["questions"].values()), "upgrade_observations_only_no_eligibility_override")
    source_seal_sha = file_sha(root / seal)
    baseline = output / "original-compiler-audit"
    _reproduce_old(old, root, manifest_path, baseline)
    verify_directory(baseline)
    old_summary = read_json(baseline / "summary.json")
    _require(old_summary["source_manifest_sha256"] == source_seal_sha
             and old_summary["snapshot_sha256"] == fullsnapshot_binding(snapshot), "old_reproduction_source_changed")
    _require(read_json(baseline / "private/initial_dynamic_truth.json") == original
             and read_json(baseline / "private/grading_manifest.json")["items"] == old_items
             and read_json(baseline / "public/questions.json") == _json(root, "public/questions.json", entries),
             "old_reproduction_not_identical")
    adapter = ID24SnapshotOracle(scenes, assets, wait_seconds=0)
    questions, items = adapter.build(snapshot)
    new_bindings = copy.deepcopy(adapter.last_report["bindings"])
    current_checkout = Path(__file__).resolve().parents[3]
    _binding_files(current_checkout, new_bindings, data_package=True)
    mutable = {"compiler_files", "compiler_sha256", "id24_compiler_files", "id24_compiler_sha256"}
    revision_proof, revision_evidence = None, {}
    if question_revision is not None:
        from .question_revision import verify_revision
        revision_proof, revision_evidence = verify_revision(version=question_revision, case=case,
            old_checkout=old, new_checkout=current_checkout, old_bindings=old_bindings, new_bindings=new_bindings,
            old_public=_json(root, "public/questions.json", entries), old_items=old_items,
            new_public=questions, new_items=items)
        mutable.add("question_contract_sha256")
    _require({k: v for k, v in old_bindings.items() if k not in mutable}
             == {k: v for k, v in new_bindings.items() if k not in mutable}, "upgrade_changed_source_assets_or_question_contract")
    rebound = None
    if selected is not None:
        rebound = adapter.qualification_template(snapshot, items)
        rebound.update(reviewer=copy.deepcopy(selected["reviewer"]), questions=copy.deepcopy(selected["questions"]))
        rebound = validate_initial_review(rebound, snapshot, items, bindings=new_bindings)
        questions, items = adapter.build(snapshot, qualification=rebound)
        _require(adapter.last_report["bindings"] == new_bindings, "upgrade_review_changed_bindings")
    request_proof = validate_initial_request_scope([q for q, i in zip(questions, items)
        if i["eligibility"]["status"] == "eligible"], snapshot.public_root)
    changed = {group: {name: {"old": old_bindings[group].get(name), "new": new_bindings[group].get(name)}
        for name in sorted(set(old_bindings[group]) | set(new_bindings[group]))
        if old_bindings[group].get(name) != new_bindings[group].get(name)}
        for group in ("compiler_files", "id24_compiler_files")}
    summary = {"schema": "agentbench.id24.compiler-upgrade.v1", "case_id": case["case_id"],
        "episode_id": snapshot.episode_id, "source_capture": str(root), "source_public_root": str(snapshot.public_root),
        "source_manifest_sha256": source_seal_sha, "snapshot_sha256": fullsnapshot_binding(snapshot),
        "status": "qualified" if adapter.last_report["dispatch_ready"] else "pending",
        "dispatch_ready": adapter.last_report["dispatch_ready"], "counts": dict(Counter(i["eligibility"]["status"] for i in items)),
        "old_compiler": old_proof, "old_baseline_manifest_sha256": file_sha(baseline / "EVIDENCE_MANIFEST.json"),
        "old_bindings_sha256": fingerprint(old_bindings), "new_bindings_sha256": fingerprint(new_bindings),
        "old_compiler_sha256": {k: old_bindings[k] for k in ("compiler_sha256", "id24_compiler_sha256")},
        "new_compiler_sha256": {k: new_bindings[k] for k in ("compiler_sha256", "id24_compiler_sha256")},
        "changed_files": changed, "original_review_sha256": fingerprint(selected) if selected else None,
        "rebound_review_sha256": fingerprint(rebound) if rebound else None, "model_calls": 0,
        "reset_calls": 0, "physical_steps": 0, "implementation_sha256": file_sha(Path(__file__))}
    if revision_proof is not None:
        summary.update(schema="agentbench.id24.compiler-upgrade.v2", question_revision=revision_proof)
    (output / "private").mkdir(mode=0o700)
    for name, value in (("summary.json", summary), ("private/original_bindings.json", old_bindings),
        ("private/initial_dynamic_truth.json", adapter.last_report), ("private/grading_manifest.json", {"items": items}),
        ("public/questions.json", {"items": questions}), ("private/initial_request_validation.json", request_proof),
        ("private/initial_visual_review_template.json", adapter.qualification_template(snapshot, items))):
        write_new(output / name, value)
    for name, value in revision_evidence.items():
        write_new(output / name, value)
    if rebound is not None:
        write_new(output / "private/initial_visual_review.json", rebound)
        write_new(output / "private/original_visual_review.json", selected)
    _binding_files(old, old_bindings)
    _binding_files(current_checkout, new_bindings, data_package=True)
    verify_directory(root, seal)
    _require(file_sha(root / seal) == source_seal_sha, "source_capture_changed_during_upgrade")
    seal_directory(output)
    return summary
