"""Trusted reporting contracts, synthetic sealed evidence, no model or physics."""

import copy
from pathlib import Path

import pytest

from agentbench.id24 import reporting as subject
from agentbench.id24.aggregation import aggregate
from agentbench.id24.manifest import load_manifest
from agentbench.id24.questions import build_questions
from agentbench.id24.instructions import model_instruction
from agentbench.contracts import InitialSnapshot
from agentbench.qualification import fullsnapshot_binding
from agentbench.native16.protocol import load_catalogue
from agentbench.storage import encoded, file_sha, fingerprint, read_json, seal_directory, write_new, case_digest
from agentbench.structured_scoring import grade_structured_item
from test_id24_questions import _answer
from agentbench import datapaths

pytestmark = pytest.mark.needs_data

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def manifest():
    return load_manifest(datapaths.contract("scenes/unibench-id24-v1.json"))


def test_empty_trusted_report_keeps_120_denominators_and_null(manifest, tmp_path):
    report = subject.build_verified_report(manifest, candidate="fixture-model", output=tmp_path / "report")
    assert report["source_verified"] and not report["diagnostic_only"]
    assert report["status"] == "incomplete" and report["metrics"]["Overall"] is None
    assert report["planned_tasks"] == 24 and report["planned_scenes"] == 120
    assert report["model_calls"] == report["physical_steps"] == 0
    assert (tmp_path / "report/EVIDENCE_MANIFEST.json").is_file()


def test_future_candidate_never_requires_historical_files(manifest, monkeypatch):
    legacy = read_json(subject.LEGACY_PATH)
    def forbidden(*args, **kwargs): raise AssertionError("new candidates do not read historical score files")
    monkeypatch.setattr(subject, "_legacy_sources", forbidden)
    report = subject.build_verified_report(manifest, candidate="fixture-model", legacy=legacy)
    assert report["counts"] == {"total": 120, "retained": 0, "to_evaluate": 120}
    assert report["status"] == "incomplete"


def test_future_candidates_publish_identical_question_metric_and_grader_versions(manifest):
    from agentbench.id24.metric_contract import PATH
    a = subject.build_verified_report(manifest, candidate="fixture-model-a")
    b = subject.build_verified_report(manifest, candidate="fixture-model-b")
    assert a["question_bank_sha256"] == b["question_bank_sha256"] == file_sha(subject.BANK_PATH)
    assert a["metric_contract_sha256"] == b["metric_contract_sha256"] == file_sha(PATH)
    assert a["new_initial_grader_revision"] == b["new_initial_grader_revision"] == "agentbench.lenient-matching.v3"
    assert a["metrics"] == b["metrics"]




def test_latest_attempt_is_selected_before_inspecting_scores_and_not_fallback(manifest, tmp_path, monkeypatch):
    case = manifest["cases"][0]
    profile = {"name": "fixture-model", "model": "fixture-model"}
    runs = []
    for name in ("run1", "run2"):
        run = tmp_path / name
        write_new(run / "run.json", {"config": {"model": profile}})
        for number in (1, 2):
            (run / "episodes" / case["task_name"] / str(case["layout_id"]) / f"attempt_{number:02}").mkdir(parents=True)
        runs.append(run)
    report = subject.build_verified_report(manifest, candidate="fixture-model", source_runs=runs, output=tmp_path / "report")
    record = read_json(tmp_path / "report/records.json")[0]
    assert record["source"]["attempt"].endswith("run2/episodes/arrange_largest_number/0/attempt_02")
    assert record["source"]["status"] == "unfinished_or_unsealed"
    assert report["status"] == "incomplete" and report["metrics"]["Overall"] is None


LEGACY_TASK = "build_tower"


def _legacy(tmp_path, monkeypatch):
    # A task evaluation24 v3 left unchanged, so its legacy rows still apply.
    task = next(t for t in load_catalogue()["tasks"] if t["task_name"] == LEGACY_TASK)
    run = tmp_path / "historical"
    native, initial, process, selected = [], [], [], []
    for index in range(5):
        layout = task["layouts"][index]
        attempt = run / "episodes" / task["task_name"] / str(layout["layout_id"]) / "attempt_01"
        write_new(attempt / "result.json", {"status": "failure", "fixture": index})
        selected.append({"candidate": "deepseek", "task_name": task["task_name"], "slot_index": index,
                         "layout_id": layout["layout_id"], "source_run": str(run), "attempt_path": str(attempt),
                         "result_sha256": file_sha(attempt / "result.json"), "layout_sha256": layout["layout_sha256"],
                         "status": "failure", "original_published_execution": .2})
        common = {"candidate": "deepseek", "task_name": task["task_name"], "layout_id": layout["layout_id"],
                  "source_run": str(run), "attempt_path": str(attempt)}
        native.append(common | {"status": "failure", "mean_progress_value": .2})
        for qid, dimension, score, eligible in (("a", "A", 1 if index == 0 else None, index == 0),
                                               ("b", "A", 0, True), ("c", "B", 1, True), ("d", "C", 1, True)):
            initial.append(common | {"question_id": qid, "dimension": dimension, "group": dimension + "1",
                                      "score": score, "eligible": eligible, "status": "scored" if eligible else "not_graded",
                                      "format_compliant": True})
        for slot in layout["slots"]:
            process.append({k: v for k, v in common.items() if k != "attempt_path"} | {
                "slot_id": slot["slot_id"], "attempt": str(attempt), "status": "not_reached", "C2_score": 0, "C3_score": 0})
    # Preserve one approved historical policy assignment as data, not a new rule.
    process[0].update(status="reached_reference_blocked", score_origin="policy_zero")
    root = tmp_path / "published"
    for name, value in (("initial-questions.json", {"rows": initial}), ("native-cases.json", {"rows": native}),
                        ("process-slots.json", {"rows": process}), ("summary.json", {"initial_grader_revision": "fixture-v3"})):
        write_new(root / name, value)
    selection = {"schema": "agentbench.id24.legacy-selection.v1", "selection_method": "frozen_formal_attempts_no_score_selection",
                 "initial_grader_revision": "fixture-v3", "rows": selected,
                 "source_files": [{"path": str(p), "sha256": file_sha(p)} for p in sorted(root.glob("*.json"))]}
    path = tmp_path / "frozen-legacy.json"
    write_new(path, selection)
    monkeypatch.setattr(subject, "LEGACY_PATH", path)
    return selection, root


def test_legacy_keeps_original_question_and_slot_denominators_without_regrading(manifest, tmp_path, monkeypatch):
    selection, _ = _legacy(tmp_path, monkeypatch)
    def forbidden(*args, **kwargs): raise AssertionError("legacy must never be regraded against ID24 gold")
    monkeypatch.setattr(subject, "grade_structured_item", forbidden)
    report = subject.build_verified_report(manifest, candidate="deepseek", legacy=selection, output=tmp_path / "report")
    task = next(t for t in report["tasks"] if t["task_name"] == LEGACY_TASK)
    assert task["metrics"]["A"] == .5  # Original question means, not mean of scene A (.1).
    assert task["metrics"]["A1"] == .5 and task["metrics"]["A2"] is None
    assert task["initial_source"]["origin"] == "legacy_pinned"
    assert task["initial_aggregation"]["questions"]["a"]["ineligible_cases"] == 4
    assert task["metrics"]["C2"] == task["metrics"]["C3"] == 0
    assert task["metrics"]["Execution"] == .2
    assert report["status"] == "incomplete" and report["metrics"]["Overall"] is None
    records = read_json(tmp_path / "report/records.json")
    assert all(r["process"]["planned_slot_ids"][0].startswith(LEGACY_TASK + "/") for r in records)
    assert records[0]["source"]["process_rows"][0]["score_origin"] == "policy_zero"
    assert not any(r["source"]["grades_recomputed"] for r in records)


def test_legacy_source_tamper_fails_even_when_record_scores_look_valid(manifest, tmp_path, monkeypatch):
    selection, source = _legacy(tmp_path, monkeypatch)
    path = source / "initial-questions.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="historical report changed"):
        subject.build_verified_report(manifest, candidate="deepseek", legacy=selection)


def _initial(root, case, *, automatic=False):
    from agentbench.id24.asset_geometry import compile_case_geometry, bind_snapshot_assets, build_asset_context
    from test_id24_asset_geometry import snapshot_metadata
    compiled = build_questions(case)
    items, public, predictions, graded = compiled["private_items"], compiled["public_questions"], [], []
    image = root / "public/test.png"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"synthetic image fixture, never an actual reset")
    provenance = {"id24_case_id": case["case_id"], "id24_case_contract_sha256": case_digest(case)} if automatic else {}
    snapshot = InitialSnapshot("fixture", case["task_name"], case["layout_id"], root / "public",
        {"images": [{"view": "cam_head", "path": image.name, "sha256": file_sha(image)}]}, {}, provenance)
    if automatic:
        from agentbench.id24.case_calibration import automatic_receipt
        calibration = automatic_receipt(case, snapshot)
    assets = compile_case_geometry(case)
    asset_receipt = assets["receipt"] | {"files_verified": True}
    metadata = snapshot_metadata(case)
    asset_binding = bind_snapshot_assets(case, metadata, verified_receipt=asset_receipt)
    binding = {"case_contract_sha256": case_digest(case), "id24_snapshot_assets_sha256": fingerprint(asset_binding),
               "id24_case_assets_sha256": fingerprint(asset_receipt), "asset_geometry_sha256": fingerprint(assets["assets"])}
    if automatic:
        from agentbench.id24.metric_contract import metric_receipt
        metrics = metric_receipt(case["task_name"])
        binding["id24_metric_contract_sha256"] = fingerprint(metrics)
    context = build_asset_context(case, asset_binding, snapshot_sha256=fullsnapshot_binding(snapshot), bindings_sha256=fingerprint(binding))
    for item, question in zip(items, public):
        eligible = item["dimension"] != "A"
        item["eligibility"] = {"status": "eligible" if eligible else "ineligible", "reason": "synthetic_test_only"}
        item["initial_truth_provenance"] = {"reference_sha256": fingerprint(item["reference"]),
                                             "structured_reference_sha256": fingerprint(item.get("structured_reference")),
                                             "snapshot_sha256": fullsnapshot_binding(snapshot), "bindings_sha256": fingerprint(binding), "id24_asset_context": context}
        item["eligibility_proof"] = {"question_id": item["question_id"], "snapshot_sha256": fullsnapshot_binding(snapshot),
                                    "requirements_sha256": fingerprint(item["requirements"]), "review_sha256": None}
        if automatic:
            for key in ("initial_truth_provenance", "eligibility_proof"):
                item[key]["automatic_calibration_sha256"] = fingerprint(calibration)
                item[key]["metric_contract_sha256"] = fingerprint(metrics)
        question["images"] = snapshot.public["images"]
        prediction = {"instance_id": item["instance_id"], "question_id": item["question_id"],
                      "status": "normal" if eligible else "ineligible", "answer_text": __import__("json").dumps(_answer(item)) if eligible else None,
                      "public_input_sha256": fingerprint(question), "native_step_id": 0}
        predictions.append(prediction)
        graded.append(grade_structured_item(item, prediction))
        write_new(root / "initial/answers" / (fingerprint(item["instance_id"]) + ".json"), prediction)
    for name, value in (("private/grading_manifest.json", {"items": items}), ("public/questions.json", {"items": public}),
                        ("initial/predictions.json", {"predictions": predictions}), ("initial/graded.json", {"items": graded}),
                        ("public/initial_snapshot.json", snapshot.public), ("private/initial_truth.json", snapshot.private),
                        ("private/initial_provenance.json", snapshot.provenance),
                        ("private/process_trace/step-000000.json", {"episode_id": "fixture", "task_name": case["task_name"], "native_step_id": 0, "object_metadata": metadata}),
                        ("private/initial_dynamic_truth.json", {"schema": "agentbench.id24.initial-truth.v1", "case_id": case["case_id"],
                          "episode_id": "fixture", "dispatch_ready": True, "bindings": binding,
                          "asset_verification": asset_receipt, "snapshot_asset_binding": asset_binding,
                          **({"automatic_calibration": calibration, "metrics_contract": metrics} if automatic else {})})):
        write_new(root / name, value)
    seal_directory(root)
    return subject._source(root)


@pytest.mark.legacy_data
def test_automatic_initial_report_regrades_without_a_fresh_human_review(manifest, tmp_path):
    case = next(c for c in manifest["cases"] if c["task_name"] == "set_button_colors")
    root, entries = _initial(tmp_path / "automatic", case, automatic=True)
    scores, rows = subject._new_initial(root, entries, case, {"episode_id": "fixture"})
    assert scores["B"] == scores["C1"] == 1
    assert rows and not (root / "private/initial_visual_review.json").exists()


@pytest.mark.legacy_data
@pytest.mark.parametrize("tamper", ["receipt", "item_binding"])
def test_automatic_initial_report_rejects_changed_calibration_after_resealing(manifest, tmp_path, tamper):
    case = next(c for c in manifest["cases"] if c["task_name"] == "set_button_colors")
    root, _ = _initial(tmp_path / tamper, case, automatic=True)
    if tamper == "receipt":
        path = root / "private/initial_dynamic_truth.json"
        data = read_json(path)
        data["automatic_calibration"]["snapshot_sha256"] = "f" * 64
    else:
        path = root / "private/grading_manifest.json"
        data = read_json(path)
        data["items"][0]["eligibility_proof"].pop("automatic_calibration_sha256")
    path.write_bytes(encoded(data))
    (root / "EVIDENCE_MANIFEST.json").unlink()
    seal_directory(root)
    root, entries = subject._source(root)
    with pytest.raises(subject.ReportInvalid, match="automatic calibration"):
        subject._new_initial(root, entries, case, {"episode_id": "fixture"})


@pytest.mark.legacy_data
@pytest.mark.parametrize("tamper", ["contract", "binding", "eligibility_proof", "initial_truth_provenance"])
def test_automatic_metrics_contract_cannot_be_replaced_by_a_new_seal(manifest, tmp_path, tamper):
    case = next(c for c in manifest["cases"] if c["task_name"] == "set_button_colors")
    root, _ = _initial(tmp_path / tamper, case, automatic=True)
    if tamper in {"contract", "binding"}:
        path = root / "private/initial_dynamic_truth.json"
        value = read_json(path)
        if tamper == "contract": value["metrics_contract"]["questions"][0]["group"] = "A2"
        else: value["bindings"]["id24_metric_contract_sha256"] = "f" * 64
    else:
        path = root / "private/grading_manifest.json"
        value = read_json(path)
        value["items"][0][tamper]["metric_contract_sha256"] = "f" * 64
    path.write_bytes(encoded(value))
    (root / "EVIDENCE_MANIFEST.json").unlink()
    seal_directory(root)
    root, entries = subject._source(root)
    with pytest.raises(subject.ReportInvalid, match="metric contract"):
        subject._new_initial(root, entries, case, {"episode_id": "fixture"})


@pytest.mark.legacy_data
def test_new_initial_recomputes_exact_first_answer_and_rejects_wrong_question(manifest, tmp_path):
    case = next(c for c in manifest["cases"] if c["task_name"] == "set_button_colors")
    root, entries = _initial(tmp_path / "good", case)
    scores, rows = subject._new_initial(root, entries, case, {"episode_id": "fixture"})
    assert scores["B"] == scores["C1"] == 1 and scores["A"] is None
    grade_path = root / "initial/graded.json"
    grades = read_json(grade_path)
    grades["items"][-1]["score"] = 0
    grade_path.write_bytes(encoded(grades))
    with pytest.raises(ValueError):
        subject._new_initial(root, entries, case, {"episode_id": "fixture"})
    # A new seal is not permission to replace a public template with an easier one.
    root, _ = _initial(tmp_path / "question", case)
    path = root / "public/questions.json"
    questions = read_json(path)
    questions["items"][-1]["question_en"] = "Return the answer shown here."
    path.write_bytes(encoded(questions))
    (root / "EVIDENCE_MANIFEST.json").unlink()
    seal_directory(root)
    root, entries = subject._source(root)
    with pytest.raises(subject.ReportInvalid, match="public question"):
        subject._new_initial(root, entries, case, {"episode_id": "fixture"})


@pytest.mark.parametrize("visibility,status", [(False, "ineligible"), (None, "pending"), (True, "eligible")])
def test_real_oracle_mug_public_contract_fallback_is_only_for_qualified_exclusion(manifest, tmp_path, monkeypatch, visibility, status):
    from agentbench.id24 import oracle
    from test_id24_oracle import SceneFixture, snapshot
    case = next(c for c in manifest["cases"] if c["task_name"] == "hang_mugs")
    qid = "hang_mugs.revised.mug_relative_position"
    class MugsScene(SceneFixture):
        mug_color_pair = oracle.ID24SceneFacts.mug_color_pair
        def __init__(self, snap, assets, record):
            super().__init__(snap, assets, record)
            self.case_record = copy.deepcopy(record)
            self.objects = {"mug0": {"semantic": {"color": "purple"}}, "mug1": {"semantic": {"color": "mustard-yellow"}}}
        def labels(self, **kwargs): return list(self.objects)
        def require(self, label): return self.objects[label]
        def machine_visibility(self, label, view="any", trait="visible"): return visibility
        def projected(self, label, view="cam_head"): return [0 if label == "mug0" else 40, 0]
        def trait(self, label, trait):
            self.queried_traits.add((label, trait))
            return self.objects[label]["semantic"][trait]
        def relative(self, a, b, axis="x"): return "left" if a == "mug0" else "right"
    monkeypatch.setattr(oracle, "ID24SceneFacts", MugsScene)
    adapter = oracle.ID24SnapshotOracle({"cases": [case]}, [], question_ids=[qid])
    questions, items = adapter.build(snapshot(tmp_path, case))
    item = items[0]
    assert item["eligibility"]["status"] == status
    observed = {k: v for k, v in questions[0].items() if k != "images"}
    frozen = next(q for q in build_questions(case)["public_questions"] if q["question_id"] == qid)
    if status == "pending":
        assert not adapter.last_report["dispatch_ready"]
        with pytest.raises(subject.ReportInvalid, match="only valid for an ineligible"):
            subject._verify_initial_public_question(item, observed, frozen)
        return
    subject._verify_initial_public_question(item, observed, frozen)
    assert (observed == frozen) == (status == "ineligible")
    # Changing a static or dynamic template is not authorized by exclusion.
    changed = copy.deepcopy(observed); changed["question_en"] = "An easier different question."
    with pytest.raises(subject.ReportInvalid, match="runtime mug"):
        subject._verify_initial_public_question(item, changed, frozen)
    if status == "ineligible":
        relabeled = copy.deepcopy(item); relabeled["eligibility"]["status"] = "eligible"
        with pytest.raises(subject.ReportInvalid, match="only valid for an ineligible"):
            subject._verify_initial_public_question(relabeled, observed, frozen)
    else:
        changed = copy.deepcopy(observed); changed["response_contract"]["extra"] = "unbound"
        with pytest.raises(subject.ReportInvalid, match="frozen protocol"):
            subject._verify_initial_public_question(item, changed, frozen)


@pytest.mark.parametrize("task,success,progress", [("pack_mixed_objects_into_box_v1", False, .25), ("set_button_colors", True, None)])
def test_new_native_partial_failure_and_binary_success_are_source_bound(manifest, tmp_path, monkeypatch, task, success, progress):
    case = copy.deepcopy(next(c for c in manifest["cases"] if c["task_name"] == task))
    run, root = tmp_path / "run", tmp_path / "run/attempt_01"
    source_path = root / "private/native_source_archive/task.py"
    source_path.parent.mkdir(parents=True)
    source_path.write_text("# Synthetic source fixture, never executed.\n")
    case["runtime"]["task_source"]["sha256"] = file_sha(source_path)
    profile = {"name": "fixture-model", "model": "fixture-model", "provider": "openai-compatible", "base_url": "https://example.invalid"}
    write_new(run / "run.json", {"config": {"model": profile}})
    result = {"task_name": task, "layout_id": case["layout_id"], "episode_id": "fixture", "source_episode_id": "fixture-source",
              "model": profile, "status": "success" if success else "failure", "success": success, "progress_score": progress,
              "instruction": {"model_facing": model_instruction(case)["text"]}}
    files = {
        "result.json": result,
        "private/initial_provenance.json": {"id24_case_contract_sha256": case_digest(case), "id24_case_id": case["case_id"], "mode": "live_simulator", "simulator_initialized": True},
        "private/instruction_normalization.json": model_instruction(case) | {"episode_id": "fixture"},
        "private/native_sources.json": {"source_archive": {f"task/RoboDojo/tasks/{task}.py": {"path": "private/native_source_archive/task.py", "sha256": file_sha(source_path)}}},
        "controller/minimax_workspace/worker.json": {"model_profile": profile},
        "sim/evaluation_outcome.json": {"native_control_steps": 3, "native_success": success, "complete": True, "valid_for_success_rate": True,
                                        "evaluation_case": {"source_episode_id": "fixture-source"}},
        "private/sim_trace/step-000003.json": {"native_progress_score": progress},
        "private/native_case.json": {"source": "unibench_id24", "id24_record": case},
    }
    for name, value in files.items(): write_new(root / name, value)
    seal_directory(root)
    monkeypatch.setattr(subject, "_new_initial", lambda *a: ({"A": 1, "B": 1, "C1": 1}, []))
    selected = ({"root": run, "profile": profile, "run_sha256": file_sha(run / "run.json")}, root)
    record = subject._new_record(case, selected, {})
    assert record["outcome"]["native_success"] is success
    assert record["outcome"]["native_process_score_0_100"] == (25 if progress is not None else None)
    result["progress_score"] = .99
    (root / "result.json").write_bytes(encoded(result))
    (root / "EVIDENCE_MANIFEST.json").unlink()
    seal_directory(root)
    with pytest.raises(subject.ReportInvalid, match="progress differs"):
        subject._new_record(case, selected, {})
