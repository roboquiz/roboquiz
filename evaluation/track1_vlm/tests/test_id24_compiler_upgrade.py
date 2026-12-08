"""Compiler migration preserves original pixels and requires old-code proof."""
import copy
from pathlib import Path
import shutil
import subprocess

import pytest

from agentbench import datapaths
from agentbench.id24 import compiler_upgrade as subject, visual_audit, oracle
from agentbench.storage import encoded, file_sha, read_json, seal_directory, verify_directory, write_new
from test_id24_visual_audit import capture, complete_review, manifest

ROOT = Path(__file__).parents[1]
pytestmark = pytest.mark.needs_data


def package_file(name):
    """A compiler input by its package-relative name; tables of the data package keep their data/<name> key."""
    path = ROOT / "src/agentbench" / name
    return path if path.is_file() or not name.startswith("data/") else datapaths.contract(name[len("data/"):])


@pytest.fixture
def setup(capture, manifest, tmp_path, monkeypatch):
    source, _, _ = capture
    checkout = tmp_path / "old-checkout"
    bindings = read_json(source / "private/initial_dynamic_truth.json")["bindings"]
    names = {name for group in ("compiler_files", "id24_compiler_files", "registries") for name in bindings[group]}
    names.add("id24/visual_audit.py")
    for name in names:
        dest = checkout / "src/agentbench" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(package_file(name), dest)
    def git(*args):
        return subprocess.check_output(["git", "-C", str(checkout), *args], text=True).strip()
    git("init", "-q"); git("add", ".")
    git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "-c", "commit.gpgsign=false", "commit", "-qm", "frozen compiler fixture")
    scenes = tmp_path / "manifest.json"; write_new(scenes, manifest)
    monkeypatch.setattr(subject, "ID24SnapshotOracle", visual_audit.ID24SnapshotOracle)
    monkeypatch.setattr(subject, "_reproduce_old", lambda old, root, mf, out: visual_audit.audit_capture(root, mf, out))
    return {"capture": source, "manifest": scenes, "old_checkout": checkout, "old_commit": git("rev-parse", "HEAD")}


def test_strict_baseline_and_review_rebound_preserve_every_source_byte(setup, capture, tmp_path):
    original = file_sha(setup["capture"] / "EVIDENCE_MANIFEST.json")
    result = subject.upgrade_capture(**setup, destination=tmp_path / "derived", review=complete_review(capture))
    assert result["status"] == "qualified" and result["counts"] == {"eligible": 5}
    assert result["model_calls"] == result["reset_calls"] == result["physical_steps"] == 0
    assert result["source_manifest_sha256"] == original == file_sha(setup["capture"] / "EVIDENCE_MANIFEST.json")
    assert read_json(tmp_path / "derived/private/original_visual_review.json") == complete_review(capture)
    assert result["original_review_sha256"] == result["rebound_review_sha256"]
    verify_directory(tmp_path / "derived"); verify_directory(setup["capture"])


def test_no_review_remains_pending_and_no_store_is_written(setup, tmp_path):
    result = subject.upgrade_capture(**setup, destination=tmp_path / "pending")
    assert result["status"] == "pending" and result["counts"]["pending"] > 0
    assert result["rebound_review_sha256"] is None
    assert not (tmp_path / "pending/private/initial_visual_review.json").exists()


def test_real_old_compiler_bytes_change_and_review_rebinds_without_changing_pixels(setup, capture, manifest, tmp_path, monkeypatch):
    """An isolated historical file has different bytes, replayed by the real oracle.

    Scene reads alone use the shared CPU fixture. Both old and current builds
    retain actual compiler hashing, qualification, and structured grading.
    """
    import json
    from agentbench.structured_scoring import grade_structured_item
    from test_id24_questions import _answer
    source, snap, _ = capture
    old = setup["old_checkout"]
    old_oracle = old / "src/agentbench/id24/oracle.py"
    old_oracle.write_text(old_oracle.read_text() + "\n# historical compiler fixture\n")
    subprocess.check_call(["git", "-C", str(old), "add", "."])
    subprocess.check_call(["git", "-C", str(old), "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
        "-c", "commit.gpgsign=false", "commit", "-qm", "distinct historical compiler bytes"])
    setup["old_commit"] = subprocess.check_output(["git", "-C", str(old), "rev-parse", "HEAD"], text=True).strip()
    def old_environment(context):
        context.setattr(oracle, "__file__", str(old_oracle))
        context.setattr(oracle, "ASSET_PATH", old / "src/agentbench/data/id24.asset-geometry.v1.json")
        context.setattr(oracle, "BANK_PATH", old / "src/agentbench/data/id24.questions.v1.json")
    with monkeypatch.context() as context:
        old_environment(context)
        adapter = visual_audit.ID24SnapshotOracle(manifest, [])
        questions, items = adapter.build(snap)
        old_report = copy.deepcopy(adapter.last_report)
        template = adapter.qualification_template(snap, items)
    # Construct the historical test capture before beginning migration.
    for name, value in [("private/initial_dynamic_truth.json", old_report),
        ("private/grading_manifest.json", {"items": items}), ("public/questions.json", {"items": questions}),
        ("private/initial_visual_review_template.json", template)]:
        (source / name).write_bytes(encoded(value))
    (source / "EVIDENCE_MANIFEST.json").unlink(); seal_directory(source)
    def reproduce(old_checkout, root, mf, output):
        with monkeypatch.context() as context:
            old_environment(context)
            visual_audit.audit_capture(root, mf, output)
    monkeypatch.setattr(subject, "_reproduce_old", reproduce)
    review = complete_review(capture)
    result = subject.upgrade_capture(**setup, destination=tmp_path / "real-change", review=review)
    assert result["status"] == "qualified"
    assert result["old_compiler_sha256"] != result["new_compiler_sha256"]
    assert result["changed_files"]["id24_compiler_files"]["id24/oracle.py"] == {
        "old": file_sha(old_oracle), "new": file_sha(ROOT / "src/agentbench/id24/oracle.py")}
    rebound = read_json(tmp_path / "real-change/private/initial_visual_review.json")
    assert rebound["content_sha256"] != review["content_sha256"]
    assert rebound["questions"] == review["questions"] and rebound["reviewer"] == review["reviewer"]
    for item in read_json(tmp_path / "real-change/private/grading_manifest.json")["items"]:
        answer = {"count": item["reference"]["value"]} if item["scoring_type"] == "scalar_exact" else _answer(item)
        grade = grade_structured_item(item, {"instance_id": item["instance_id"], "status": "normal", "answer_text": json.dumps(answer)})
        assert grade["score"] == 1 and grade["format_compliant"]
    verify_directory(source); verify_directory(tmp_path / "real-change")


@pytest.mark.parametrize("mutation,match", [("snapshot", "another snapshot"), ("image", "actual images"), ("answer", "cannot replace reference"), ("eligibility", "observations_only")])
def test_review_must_refer_to_original_pixels_and_cannot_write_gold(setup, capture, tmp_path, mutation, match):
    review = complete_review(capture)
    if mutation == "snapshot": review["content_sha256"] = "0" * 64
    if mutation == "image": review["reviewer"]["evidence"][0]["sha256"] = "0" * 64
    if mutation == "answer": next(iter(review["questions"].values()))["reference"] = {"value": 2}
    if mutation == "eligibility": next(iter(review["questions"].values()))["eligibility"] = {"status": "eligible", "reason": "override"}
    with pytest.raises(ValueError, match=match):
        subject.upgrade_capture(**setup, destination=tmp_path / "invalid", review=review)
    assert not (tmp_path / "invalid").exists()


def test_wrong_commit_dirty_checkout_and_changed_pinned_file_fail(setup, tmp_path):
    with pytest.raises((ValueError, subprocess.CalledProcessError)):
        subject.upgrade_capture(**(setup | {"old_commit": "0" * 40}), destination=tmp_path / "wrong-commit")
    old = setup["old_checkout"] / "src/agentbench/id24/questions.py"
    old.write_text(old.read_text() + "\n# changed\n")
    with pytest.raises(ValueError, match="must_be_clean"):
        subject.upgrade_capture(**setup, destination=tmp_path / "dirty")
    bindings = read_json(setup["capture"] / "private/initial_dynamic_truth.json")["bindings"]
    with pytest.raises(ValueError, match="file_changed"):
        subject._binding_files(setup["old_checkout"], bindings)


@pytest.mark.parametrize("field", ["scene_facts_sha256", "question_contract_sha256", "asset_geometry_sha256", "registry_sha256"])
def test_source_change_rejected_even_after_valid_old_reproduction(setup, tmp_path, monkeypatch, field):
    factory = subject.ID24SnapshotOracle
    def changed(*args, **kwargs):
        adapter = factory(*args, **kwargs); build = adapter.build
        def replace(*a, **kw):
            result = build(*a, **kw)
            adapter.last_report["bindings"][field] = "0" * 64
            return result
        adapter.build = replace
        return adapter
    monkeypatch.setattr(subject, "ID24SnapshotOracle", changed)
    with pytest.raises(ValueError, match="changed_source_assets_or_question_contract"):
        subject.upgrade_capture(**setup, destination=tmp_path / "source-change")
    assert not (tmp_path / "source-change/EVIDENCE_MANIFEST.json").exists()


def test_resealed_capture_from_different_case_rejected(setup, tmp_path):
    path = setup["capture"] / "private/native_case.json"
    native = read_json(path); native["id24_record"]["layout_id"] = 4
    path.write_bytes(encoded(native))
    (setup["capture"] / "EVIDENCE_MANIFEST.json").unlink(); seal_directory(setup["capture"])
    with pytest.raises(ValueError, match="captured_case_changed"):
        subject.upgrade_capture(**setup, destination=tmp_path / "wrong-case")
    assert not (tmp_path / "wrong-case").exists()


def test_fake_baseline_cannot_substitute_new_gold(setup, tmp_path, monkeypatch):
    original_reproduce = subject._reproduce_old
    def forged(*args):
        original_reproduce(*args)
        output = args[-1]
        data = read_json(output / "private/grading_manifest.json")
        data["items"][0]["reference"] = {"value": 999}
        (output / "private/grading_manifest.json").write_bytes(encoded(data))
        (output / "EVIDENCE_MANIFEST.json").unlink(); seal_directory(output)
    monkeypatch.setattr(subject, "_reproduce_old", forged)
    with pytest.raises(ValueError, match="not_identical"):
        subject.upgrade_capture(**setup, destination=tmp_path / "forged")


def test_subprocess_uses_isolated_python_and_explicit_old_import_path(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(subject.subprocess, "run", lambda args, **kwargs: calls.append((args, kwargs)))
    subject._reproduce_old(tmp_path / "old", tmp_path / "capture", tmp_path / "manifest", tmp_path / "output")
    args, options = calls[0]
    assert args[1:4] == ["-I", "-B", "-c"]
    assert args[5:] == [str(tmp_path / n) for n in ("old/src", "capture", "manifest", "output")]
    assert options["check"] and options["cwd"] == tmp_path / "old"
