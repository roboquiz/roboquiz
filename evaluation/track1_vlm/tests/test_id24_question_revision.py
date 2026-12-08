"""The explicit v2 migration admits three exact texts and no wider contract change."""
import copy
import json
from pathlib import Path
import subprocess
import shutil

import pytest

from agentbench import datapaths
from agentbench.id24 import question_revision as revision, questions, oracle, visual_audit, compiler_upgrade
from agentbench.storage import encoded, file_sha, fingerprint, read_json, seal_directory, verify_directory
import test_id24_compiler_upgrade as upgrade_tests
from test_id24_compiler_upgrade import setup
from test_id24_visual_audit import capture, complete_review, manifest

ROOT = Path(__file__).parents[1]
# This migration predates the metrics contract. Its exact, reviewed checkpoint
# is a test input, not the production bank that intentionally evolves later.
BANK = ROOT / "tests/fixtures/id24-question-wording-checkpoint.v1.json"
CHECKPOINT_SHA256 = "33565cc01a79e37a96f0731167a15a944139e085b0e407d65f65a8b2ddf375bd"
pytestmark = pytest.mark.needs_data


@pytest.fixture(scope="module")
def isolated_new_checkout(tmp_path_factory):
    checkout = tmp_path_factory.mktemp("wording-checkpoint")
    package = checkout / "src/agentbench"
    shutil.copytree(ROOT / "src/agentbench", package, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copyfile(datapaths.contract("id24.asset-geometry.v1.json"), package / "data/id24.asset-geometry.v1.json")
    assert file_sha(BANK) == CHECKPOINT_SHA256
    (package / revision.BANK_RELATIVE).write_bytes(BANK.read_bytes())
    return checkout


@pytest.fixture(autouse=True)
def historical_bank_environment(isolated_new_checkout, monkeypatch):
    """Exercise real guards against isolated file bytes, without Git history.

    The only synthetic source change is the pinned bank fixture. All compiler,
    registry and helper bytes are copied from the tested code, and both old and
    new binding checks remain enabled. The shared capture/setup fixtures use
    this same tree so they cannot accidentally copy the evolving live bank.
    """
    package = isolated_new_checkout / "src/agentbench"
    monkeypatch.setattr(questions, "BANK_PATH", package / revision.BANK_RELATIVE)
    monkeypatch.setattr(oracle, "BANK_PATH", package / revision.BANK_RELATIVE)
    monkeypatch.setattr(oracle, "ASSET_PATH", package / "data/id24.asset-geometry.v1.json")
    monkeypatch.setattr(oracle, "__file__", str(package / "id24/oracle.py"))
    monkeypatch.setattr(compiler_upgrade, "__file__", str(package / "id24/compiler_upgrade.py"))
    monkeypatch.setattr(upgrade_tests, "ROOT", isolated_new_checkout)



@pytest.fixture
def old_bank(tmp_path):
    path = tmp_path / "old/src/agentbench" / revision.BANK_RELATIVE
    path.parent.mkdir(parents=True)
    original = read_json(BANK)
    for task in original["tasks"].values():
        task["questions"] = revision.rewrite_rows(task["questions"], reverse=True)
    path.write_text(json.dumps(original, ensure_ascii=False, indent=2) + "\n")
    assert file_sha(path) == revision.OLD_BANK_SHA256
    return path


@pytest.fixture
def proof_args(old_bank, manifest, monkeypatch, isolated_new_checkout):
    def build(task):
        case = next(c for c in manifest["cases"] if c["task_name"] == task)
        new = questions.build_questions(case)
        with monkeypatch.context() as context:
            context.setattr(questions, "BANK_PATH", old_bank)
            old = questions.build_questions(case)
        def bindings(compiled, bank):
            return {"id24_compiler_files": {revision.BANK_RELATIVE: file_sha(bank),
                     "id24/question_revision.py": file_sha(Path(revision.__file__))},
                    "question_contract_sha256": fingerprint({"headers": revision.headers(compiled["private_items"]),
                                                              "public": compiled["public_questions"]})}
        return dict(version=revision.VERSION, case=case, old_checkout=old_bank.parents[3], new_checkout=isolated_new_checkout,
                    old_bindings=bindings(old, old_bank), new_bindings=bindings(new, BANK),
                    old_public={"items": old["public_questions"]}, old_items=old["private_items"],
                    new_public=new["public_questions"], new_items=new["private_items"])
    return build


@pytest.mark.parametrize("task,count", [("build_tower", 1), ("hang_mugs", 2), ("set_button_colors", 0)])
def test_exact_wording_proof_and_independent_pre_review_evidence(proof_args, task, count):
    args = proof_args(task)
    proof, evidence = revision.verify_revision(**args)
    assert len(proof["applied_changes"]) == count
    assert proof["old_bank_sha256"] == revision.OLD_BANK_SHA256
    assert proof["new_bank_sha256"] == file_sha(BANK)
    assert proof["old_question_contract_sha256"] == args["old_bindings"]["question_contract_sha256"]
    assert len(evidence) == 4
    for name, value in evidence.items():
        assert proof["evidence"][name]["content_sha256"] == fingerprint(value)
    assert evidence["private/question_revision/old_pre_review.json"]["public"] == args["old_public"]


def test_complete_120_case_static_contracts_allow_only_three_task_texts(old_bank, manifest, monkeypatch):
    assert len(manifest["cases"]) == 120
    changed = 0
    for case in manifest["cases"]:
        new = questions.build_questions(case)
        with monkeypatch.context() as context:
            context.setattr(questions, "BANK_PATH", old_bank)
            old = questions.build_questions(case)
        assert revision.rewrite_rows(old["public_questions"]) == new["public_questions"]
        assert revision.rewrite_rows(revision.headers(old["private_items"])) == revision.headers(new["private_items"])
        changed += sum(a != b for a, b in zip(old["public_questions"], new["public_questions"]))
    assert changed == 15


@pytest.mark.parametrize("mutation", ["text", "qid", "schema", "reference_builder", "added_parameter", "unknown_question", "group"])
def test_entire_bank_rejects_any_non_allowlisted_edit(old_bank, tmp_path, mutation):
    data = read_json(BANK)
    row = data["tasks"]["build_tower"]["questions"][0]
    if mutation == "text": row["question_en"] += " Extra."
    elif mutation == "qid": row["question_id"] += ".other"
    elif mutation == "group": row["aggregation_group"] = "A3"
    elif mutation == "schema": data["schema"] += ".other"
    elif mutation == "reference_builder": row["reference_builder"] = "different_selector"
    elif mutation == "added_parameter": row["reference_parameters"] = {"tolerance": 1}
    elif mutation == "unknown_question": data["tasks"]["press_by_number"]["questions"][0]["question_en"] += " Extra."
    path = tmp_path / "changed.json"; path.write_bytes(encoded(data))
    with pytest.raises(ValueError, match="bank_changed_beyond_exact_wording"):
        revision.verify_bank_revision(old_bank, path)


def test_semantically_same_but_unpinned_old_bank_is_rejected(old_bank):
    old_bank.write_bytes(old_bank.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="old_bank_not_frozen"):
        revision.verify_bank_revision(old_bank, BANK)


@pytest.mark.parametrize("field,value", [("question_en", "different question"), ("question_id", "different.id"),
    ("answer_schema", {"type": "array"}), ("template_parameters", {"selector": "leftmost"}),
    ("input_kind", "new_input"), ("images", ["different image"]), ("response_contract", {})])
def test_unreviewed_public_is_full_dictionary_checked(proof_args, field, value):
    args = proof_args("build_tower")
    args["new_public"][0][field] = value
    with pytest.raises(ValueError, match="unreviewed_contract_changed"):
        revision.verify_revision(**args)


@pytest.mark.parametrize("field,value", [("aggregation_group", "C"), ("scoring_type", "different"),
    ("instance_id", "another instance"), ("answer_schema", {"extra": True})])
def test_unreviewed_item_headers_are_checked(proof_args, field, value):
    args = proof_args("hang_mugs")
    args["new_items"][0][field] = value
    with pytest.raises(ValueError, match="unreviewed_contract_changed"):
        revision.verify_revision(**args)


@pytest.mark.parametrize("target", ["old", "new"])
def test_both_static_contract_fingerprints_must_match_original_bindings(proof_args, target):
    args = proof_args("build_tower"); args[target + "_bindings"]["question_contract_sha256"] = "0" * 64
    with pytest.raises(ValueError, match=target + "_static_contract_not_identical"):
        revision.verify_revision(**args)


def test_unknown_revision_or_unbound_module_is_rejected(proof_args):
    args = proof_args("set_button_colors")
    with pytest.raises(ValueError, match="unknown_revision"):
        revision.verify_revision(**(args | {"version": True}))
    args["new_bindings"]["id24_compiler_files"].pop("id24/question_revision.py")
    with pytest.raises(ValueError, match="revision_module_not_bound"):
        revision.verify_revision(**args)


@pytest.fixture
def historical_setup(setup, capture, manifest, old_bank, monkeypatch):
    """Real oracle fixture with the exact historical bank, retained as old evidence."""
    source, snap, _ = capture
    old = setup["old_checkout"]
    (old / "src/agentbench" / revision.BANK_RELATIVE).write_bytes(old_bank.read_bytes())
    subprocess.check_call(["git", "-C", str(old), "add", "."])
    subprocess.check_call(["git", "-C", str(old), "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
        "-c", "commit.gpgsign=false", "commit", "-qm", "exact frozen question bank"])
    setup["old_commit"] = subprocess.check_output(["git", "-C", str(old), "rev-parse", "HEAD"], text=True).strip()
    def environment(context):
        context.setattr(oracle, "__file__", str(old / "src/agentbench/id24/oracle.py"))
        context.setattr(oracle, "ASSET_PATH", old / "src/agentbench/data/id24.asset-geometry.v1.json")
        context.setattr(oracle, "BANK_PATH", old / "src/agentbench" / revision.BANK_RELATIVE)
        context.setattr(questions, "BANK_PATH", old / "src/agentbench" / revision.BANK_RELATIVE)
    with monkeypatch.context() as context:
        environment(context)
        adapter = visual_audit.ID24SnapshotOracle(manifest, [])
        public, items = adapter.build(snap)
        report = copy.deepcopy(adapter.last_report)
        template = adapter.qualification_template(snap, items)
    for name, value in [("private/initial_dynamic_truth.json", report), ("private/grading_manifest.json", {"items": items}),
                        ("public/questions.json", {"items": public}), ("private/initial_visual_review_template.json", template)]:
        (source / name).write_bytes(encoded(value))
    (source / "EVIDENCE_MANIFEST.json").unlink(); seal_directory(source)
    def reproduce(old_checkout, root, mf, output):
        with monkeypatch.context() as context:
            environment(context)
            visual_audit.audit_capture(root, mf, output)
    monkeypatch.setattr(compiler_upgrade, "_reproduce_old", reproduce)
    return setup


def test_explicit_v2_other_task_rebinds_observations_and_seals_proof(historical_setup, capture, tmp_path):
    source = historical_setup["capture"]
    before = file_sha(source / "EVIDENCE_MANIFEST.json")
    out = tmp_path / "v2"
    result = compiler_upgrade.upgrade_capture(**historical_setup, destination=out,
        question_revision=revision.VERSION, review=complete_review(capture))
    assert result["schema"] == "agentbench.id24.compiler-upgrade.v2"
    assert result["question_revision"]["applied_changes"] == []
    assert result["status"] == "qualified" and result["counts"] == {"eligible": 5}
    assert result["model_calls"] == result["reset_calls"] == result["physical_steps"] == 0
    assert file_sha(source / "EVIDENCE_MANIFEST.json") == before
    verify_directory(out); verify_directory(source)
    for path, proof in result["question_revision"]["evidence"].items():
        assert fingerprint(read_json(out / path)) == proof["content_sha256"]


def test_default_remains_v1_without_revision_evidence(setup, tmp_path):
    result = compiler_upgrade.upgrade_capture(**setup, destination=tmp_path / "v1")
    assert result["schema"] == "agentbench.id24.compiler-upgrade.v1"
    assert "question_revision" not in result
    assert not (tmp_path / "v1/private/question_revision").exists()


def test_no_switch_still_rejects_question_contract_change(setup, monkeypatch, tmp_path):
    factory = compiler_upgrade.ID24SnapshotOracle
    def modified(*args, **kwargs):
        adapter = factory(*args, **kwargs); original = adapter.build
        def build(*a, **kw):
            result = original(*a, **kw)
            adapter.last_report["bindings"]["question_contract_sha256"] = "0" * 64
            return result
        adapter.build = build
        return adapter
    monkeypatch.setattr(compiler_upgrade, "ID24SnapshotOracle", modified)
    with pytest.raises(ValueError, match="changed_source_assets_or_question_contract"):
        compiler_upgrade.upgrade_capture(**setup, destination=tmp_path / "no-switch")
