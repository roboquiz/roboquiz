"""Trusted ID24 reports from sealed episodes and pinned historical scores.

This module never accepts caller-supplied score records or denominator overrides.
The diagnostic reducer remains separate. Reading, deterministic regrading and
verification do not initialize a simulator or contact a model provider.
"""

from __future__ import annotations

import copy
import re
from pathlib import Path

from ..contracts import InitialSnapshot
from ..native16.archive import _source, _json, _descriptor, _model_identity
from ..native16.protocol import load_catalogue
from ..qualification import fullsnapshot_binding, validate_initial_review
from ..sim.session import read_native_outcome
from ..storage import file_sha, fingerprint, read_json, seal_directory, write_new, case_digest, portable_fingerprint
from ..structured_scoring import grade_structured_item
from .aggregation import aggregate, _score, VerifiedSourcePolicy, verified_initial_sources
from .initial_metrics import summarize_initial
from .instructions import model_instruction
from .manifest import validate_manifest
from .planning import canonical_candidate, make_plan, validate_legacy
from .process import build_process_catalog
from .process_archive import _verify_case_instruction
from .process_scoring import verify_id24_scores
from .questions import BANK_PATH, build_questions, load_question_bank
from .asset_geometry import bind_snapshot_assets, build_asset_context, compile_case_geometry

LEGACY_PATH = Path(__file__).parents[1] / "data/id24.legacy.v1.json"
SCHEMA = "agentbench.id24.verified-report.v1"


class ReportInvalid(ValueError):
    pass


def _require(condition, reason):
    if not condition:
        raise ReportInvalid(reason)


def _initial_metrics(rows):
    """The shared v3 question -> subgroup -> dimension arithmetic, with nulls."""
    return summarize_initial(rows)["metrics"]


def _policies(manifest):
    bank = load_question_bank()
    from .metric_contract import verify_bank
    verify_bank(bank)
    return {c["task_name"]: {
        "process_applicable": bank["tasks"][c["task_name"]]["process_vqa"] == "case_program_native",
        "partial_score_available": bool(c["scoring"]["native_partial_score"]),
        "initial_questions": [{"question_id": question["question_id"], "dimension": question["dimension"],
                               "group": question["aggregation_group"]}
                              for question in bank["tasks"][c["task_name"]]["questions"]],
    } for c in manifest["cases"]}


def _legacy_sources(selection):
    # A caller cannot create a new purported historical source by supplying
    # self-selected hashes. Only the checked-in, reviewed selection is admitted.
    _require(selection == read_json(LEGACY_PATH), "legacy selection differs from frozen release")
    validate_legacy(selection, verify_files=True)
    paths = {Path(r["path"]).name: Path(r["path"]) for r in selection["source_files"]}
    _require(len(paths) == len(selection["source_files"]), "duplicate legacy source basename")
    required = {"initial-questions.json", "native-cases.json", "process-slots.json", "summary.json"}
    _require(required <= paths.keys(), "frozen legacy score source missing")
    data = {name: read_json(paths[name]) for name in required}
    _require(data["summary.json"]["initial_grader_revision"] == selection["initial_grader_revision"], "legacy grader identity mismatch")
    data["source_sha256"] = fingerprint(selection["source_files"])
    return data


def _legacy_record(case, planrow, sources):
    old = planrow["legacy"]
    def matches(row):
        return (row.get("candidate") == old["candidate"] and row.get("task_name") == old["task_name"]
                and row.get("layout_id") == old["layout_id"])
    initial = [copy.deepcopy(r) for r in sources["initial-questions.json"]["rows"] if matches(r)]
    native = [r for r in sources["native-cases.json"]["rows"] if matches(r)]
    slots = [copy.deepcopy(r) for r in sources["process-slots.json"]["rows"] if matches(r)]
    _require(initial and len(native) == 1, "legacy retained case absent from pinned score source")
    _require(len({r["question_id"] for r in initial}) == len(initial), "duplicate legacy question")
    for row in [*initial, *native]:
        _require(row["source_run"] == old["source_run"] and row["attempt_path"] == old["attempt_path"], "legacy attempt source mismatch")
    catalogue = load_catalogue()
    task = next(t for t in catalogue["tasks"] if t["task_name"] == old["task_name"])
    layout = next(l for l in task["layouts"] if l["layout_id"] == old["layout_id"])
    expected = [r["slot_id"] for r in layout["slots"]]
    _require(len({r["slot_id"] for r in slots}) == len(slots) and {r["slot_id"] for r in slots} == set(expected), "legacy fixed slot denominator changed")
    public_slots = []
    for row in slots:
        attempt = Path(row["attempt"])
        attempt = attempt if attempt.is_absolute() else Path(row["source_run"]) / attempt
        _require(row["source_run"] == old["source_run"] and str(attempt) == old["attempt_path"], "legacy process attempt mismatch")
        # These two historical policy assignments were explicitly approved by
        # the user and are part of the frozen source. Never apply them to ID24.
        status = "scored" if row.get("score_origin") == "policy_zero" else row["status"]
        _require(status in {"scored", "not_reached"}, "legacy process source unresolved")
        public_slots.append({"slot_id": row["slot_id"], "status": status,
                             "C2": row["C2_score"], "C3": row["C3_score"]})
    execution = _score(native[0]["mean_progress_value"], "legacy published execution")
    _require(execution == old["original_published_execution"] and native[0]["status"] == old["status"], "legacy native publication changed")
    return {
        "case_id": case["case_id"], "initial": _initial_metrics(initial),
        "process": {"planned_slot_ids": expected, "slots": public_slots},
        "outcome": {"environment_valid": True, "status": old["status"], "native_success": old["status"] == "success",
                    "native_process_score_0_100": 100 * execution},
        "source": {"protocol": "robodojo17-v1", "attempt": old["attempt_path"], "source_run": old["source_run"],
                   "source_case_id": planrow["source_case_id"], "source_sha256": sources["source_sha256"],
                   "legacy_result_sha256": old["result_sha256"], "same_layout_verified": False,
                   "initial_rows": initial, "process_rows": slots, "native_row": native[0],
                   "grades_recomputed": False, "denominator_origin": "original frozen question and native16 slot catalogue"},
    }, VerifiedSourcePolicy(sources["source_sha256"], tuple(expected)), initial


def _runs(source_runs, candidate, required_profile):
    out, profiles = [], []
    for value in source_runs:
        root = Path(value).resolve(strict=True)
        _require(root not in [r["root"] for r in out], "duplicate source run")
        meta = read_json(root / "run.json")
        profile = meta["config"]["model"]
        _require(canonical_candidate(profile.get("name", "")) == candidate or canonical_candidate(profile.get("model", "")) == candidate,
                 "source run candidate differs from requested candidate")
        if required_profile is not None:
            _require(profile == required_profile, "historical continuation model profile changed")
        profiles.append(profile)
        out.append({"root": root, "profile": profile, "run_sha256": file_sha(root / "run.json")})
    _require(not profiles or all(p == profiles[0] for p in profiles), "source runs use different model profiles")
    return out


def _select_attempt(case, runs):
    selected = None
    for run in runs:
        directory = run["root"] / "episodes" / case["task_name"] / str(case["layout_id"])
        attempts = [p for p in directory.glob("attempt_*") if p.is_dir() and re.fullmatch(r"attempt_[0-9]+", p.name)]
        if attempts:
            selected = run, max(attempts, key=lambda p: int(p.name.split("_")[-1]))
    return selected


def _verify_initial_public_question(item, observed_question, frozen_question):
    if item["question_id"] == "hang_mugs.revised.mug_relative_position":
        if observed_question == frozen_question:
            # No color pair was compiled. This exact static contract may be
            # archived only for a question the normal qualifier excluded;
            # it is never a substitute for an eligible runtime question.
            _require(item.get("eligibility", {}).get("status") == "ineligible",
                     "static mug question is only valid for an ineligible item")
        else:
            from ..initial_perception import runtime_mug_relation_public
            _require(runtime_mug_relation_public(observed_question), "runtime mug relation public binding invalid")
            dynamic_fields = {"question_en", "template_id", "template_parameters"}
            observed_question = {k: v for k, v in observed_question.items() if k not in dynamic_fields}
            frozen_question = {k: v for k, v in frozen_question.items() if k not in dynamic_fields}
    _require(observed_question == frozen_question, "new initial public question differs from frozen protocol")


def _new_initial(root, entries, case, result):
    report = _json(root, "private/initial_dynamic_truth.json", entries)
    _require(report.get("schema") == "agentbench.id24.initial-truth.v1" and report.get("dispatch_ready") is True
             and report.get("episode_id") == result["episode_id"] and report.get("case_id") == case["case_id"]
             and report.get("bindings", {}).get("case_contract_sha256") == case_digest(case), "new initial truth unqualified or misbound")
    items = _json(root, "private/grading_manifest.json", entries)["items"]
    questions = _json(root, "public/questions.json", entries)["items"]
    predictions = _json(root, "initial/predictions.json", entries)["predictions"]
    graded = _json(root, "initial/graded.json", entries)["items"]
    compiled = build_questions(case)
    expected = {i["instance_id"]: i for i in compiled["private_items"]}
    expected_public = {q["instance_id"]: q for q in compiled["public_questions"]}
    for rows in (items, questions, predictions, graded):
        _require(len(rows) == len(expected) and {r["instance_id"] for r in rows} == set(expected), "new initial questionnaire scope differs from frozen bank")
    snapshot = InitialSnapshot(result["episode_id"], case["task_name"], case["layout_id"], root / "public",
        _json(root, "public/initial_snapshot.json", entries), _json(root, "private/initial_truth.json", entries),
        _json(root, "private/initial_provenance.json", entries))
    snapshot_sha = fullsnapshot_binding(snapshot)
    # Reconstruct the private alias proof from sealed frame-0 metadata. A new
    # seal on a substituted alias map cannot register another asset identity.
    asset_table = compile_case_geometry(case)
    asset_receipt = asset_table["receipt"] | {"files_verified": True}
    _require(report.get("asset_verification") == asset_receipt, "new initial physical asset verification missing or changed")
    frame = _json(root, "private/process_trace/step-000000.json", entries)
    _require(frame.get("episode_id") == snapshot.episode_id and frame.get("task_name") == case["task_name"]
             and frame.get("native_step_id") == 0, "new initial asset capture identity changed")
    bound_assets = bind_snapshot_assets(case, frame["object_metadata"], verified_receipt=asset_receipt)
    _require(report.get("snapshot_asset_binding") == bound_assets
             and report["bindings"].get("id24_snapshot_assets_sha256") == fingerprint(bound_assets)
             and report["bindings"].get("id24_case_assets_sha256") == portable_fingerprint(asset_receipt)
             and report["bindings"].get("asset_geometry_sha256") == fingerprint(asset_table["assets"]),
             "new initial snapshot physical assets changed")
    asset_context = build_asset_context(case, bound_assets, snapshot_sha256=snapshot_sha, bindings_sha256=fingerprint(report["bindings"]))
    _require(snapshot.public.get("images"), "new initial image evidence missing")
    for image in snapshot.public["images"]:
        _descriptor(root, {"path": str(Path("public") / image["path"]), "sha256": image["sha256"]}, entries)
    review_hashes = {i.get("eligibility_proof", {}).get("review_sha256") for i in items} - {None}
    automatic = report.get("automatic_calibration")
    automatic_sha = None
    metrics_sha = None
    if automatic is not None:
        from .case_calibration import verify_automatic_receipt
        from .metric_contract import metric_receipt
        try:
            verify_automatic_receipt(automatic, case, snapshot)
        except (ValueError, OSError, KeyError, TypeError) as error:
            raise ReportInvalid("new initial automatic calibration changed: " + str(error)) from error
        automatic_sha = fingerprint(automatic)
        _require(not review_hashes, "automatic calibration must not claim a fresh human image review")
        metrics = metric_receipt(case["task_name"])
        metrics_sha = fingerprint(metrics)
        _require(report.get("metrics_contract") == metrics
                 and report["bindings"].get("id24_metric_contract_sha256") == metrics_sha,
                 "new initial metric contract changed")
    if review_hashes:
        review = _json(root, "private/initial_visual_review.json", entries)
        _require(review_hashes == {fingerprint(review)}, "new initial review receipt changed")
        validate_initial_review(review, snapshot, items, bindings=report["bindings"])
    public = {q["instance_id"]: q for q in questions}
    answers = {p["instance_id"]: p for p in predictions}
    grades = {g["instance_id"]: g for g in graded}
    rows = []
    for item in items:
        iid = item["instance_id"]
        header = expected[iid]
        _require(all(item.get(k) == header.get(k) for k in ("question_id", "dimension", "aggregation_group", "scoring_type", "task_name", "layout_id")), "new initial item header changed")
        prov = item.get("provenance", {})
        _require(prov.get("case_contract_sha256") == case_digest(case) and prov.get("question_bank_sha256") == file_sha(BANK_PATH)
                 and item.get("eligibility", {}).get("status") in {"eligible", "ineligible"}, "new initial reference binding changed")
        observed_question = {k: v for k, v in public[iid].items() if k not in {"images", "public_measurements"}}
        frozen_question = expected_public[iid]
        _verify_initial_public_question(item, observed_question, frozen_question)
        truth = item.get("initial_truth_provenance", {})
        _require(truth.get("id24_asset_context") == asset_context, "new initial scoring asset context changed")
        _require(truth.get("reference_sha256") == fingerprint(item["reference"])
                 and truth.get("structured_reference_sha256") == fingerprint(item.get("structured_reference"))
                 and truth.get("snapshot_sha256") == snapshot_sha and truth.get("bindings_sha256") == fingerprint(report["bindings"]),
                 "new initial truth reference checksum mismatch")
        proof = item.get("eligibility_proof", {})
        if automatic is not None:
            _require(proof.get("metric_contract_sha256") == metrics_sha
                     and truth.get("metric_contract_sha256") == metrics_sha,
                     "new initial metric contract item binding changed")
        _require(proof.get("automatic_calibration_sha256") == automatic_sha
                 and truth.get("automatic_calibration_sha256") == automatic_sha,
                 "new initial automatic calibration item binding changed")
        _require(proof.get("question_id") == item["question_id"] and proof.get("snapshot_sha256") == snapshot_sha
                 and proof.get("requirements_sha256") == fingerprint(item["requirements"]), "new initial eligibility proof mismatch")
        _require(public[iid].get("images") == snapshot.public["images"], "new initial question images differ from reset")
        prediction = answers[iid]
        _require(prediction.get("public_input_sha256") == fingerprint(public[iid]) and prediction.get("native_step_id") == 0, "new initial answer public input changed")
        saved = _json(root, f"initial/answers/{fingerprint(iid)}.json", entries)
        _require(saved == prediction, "new initial answer differs from archived first answer")
        calculated = grade_structured_item(item, prediction)
        from ..grading_equivalence import same_grade_modulo_registration
        _require(same_grade_modulo_registration(calculated, grades[iid]), "new initial grade is not reproducible")
        rows.append({"question_id": item["question_id"], "dimension": item["dimension"], "group": item["aggregation_group"],
                     "eligible": item["eligibility"]["status"] == "eligible", "status": calculated["status"],
                     "score": calculated.get("score") if calculated["status"] == "scored" else None,
                     "format_compliant": calculated.get("format_compliant")})
    return _initial_metrics(rows), rows


def _new_record(case, selected, process_index):
    run, path = selected
    source = {"protocol": case["case_id"].split("/", 1)[0], "source_run": str(run["root"]), "attempt": str(path), "run_sha256": run["run_sha256"]}
    record = {"case_id": case["case_id"], "source": source}
    if not (path / "result.json").is_file() or not any((path / n).is_file() for n in ("manifest.json", "EVIDENCE_MANIFEST.json")):
        source["status"] = "unfinished_or_unsealed"
        return record
    root, entries = _source(path)
    result = _json(root, "result.json", entries)
    _require(result.get("task_name") == case["task_name"] and result.get("layout_id") == case["layout_id"], "new attempt case mismatch")
    _require(result.get("model") == run["profile"], "new attempt model profile differs from run")
    _require(not any(result.get(k) is True for k in ("validation_fixture", "diagnostic_only")), "diagnostic attempt cannot enter final report")
    source.update(result_sha256=entries["result.json"]["sha256"], episode_id=result.get("episode_id"), status=result.get("status"))
    if result.get("status") not in {"success", "failure"}:
        return record
    provenance = _json(root, "private/initial_provenance.json", entries)
    _require(provenance.get("id24_case_contract_sha256") == case_digest(case) and provenance.get("id24_case_id") == case["case_id"]
             and provenance.get("mode") == "live_simulator" and provenance.get("simulator_initialized") is True, "new reset binding mismatch")
    _verify_case_instruction(case, result, _json(root, "private/instruction_normalization.json", entries))
    native = _json(root, "private/native_sources.json", entries)
    task_source = case["runtime"]["task_source"]["sha256"]
    desc = native.get("source_archive", {}).get(f"task/RoboDojo/tasks/{case['task_name']}.py", {})
    _require(desc.get("sha256") == task_source, "new native task source mismatch")
    _descriptor(root, desc, entries)
    worker = _json(root, "controller/minimax_workspace/worker.json", entries)
    _require(not any(worker.get(k) for k in ("diagnostic_only", "pilot_only", "flow_smoke_single_action")), "diagnostic controller cannot enter final report")
    identity = _model_identity(root, entries, result, worker)
    record["initial"], source["initial_rows"] = _new_initial(root, entries, case, result)
    native_outcome = _json(root, "sim/evaluation_outcome.json", entries)
    steps = native_outcome.get("native_control_steps")
    _require(type(steps) is int and steps >= 0, "new native terminal step missing")
    _json(root, f"private/sim_trace/step-{steps:06d}.json", entries)
    native_case = _json(root, "private/native_case.json", entries)
    _require(native_case.get("source") == "unibench_id24" and native_case.get("id24_record") == case, "native scoring case differs from manifest")
    measured = read_native_outcome(root)
    _require(result.get("progress_score") == measured["native_progress_score"], "new native progress differs from sealed measurement")
    success = result["status"] == "success"
    _require(result.get("success") is success and (measured["native_success"] is True) == success, "new native success/result mismatch")
    if success:
        _require(native_outcome.get("complete") is True and native_outcome.get("valid_for_success_rate") is True,
                 "native success is not a completed formal outcome")
        _require(native_outcome.get("evaluation_case", {}).get("source_episode_id") == result.get("source_episode_id"),
                 "native success source episode mismatch")
    partial = bool(case["scoring"]["native_partial_score"])
    value = measured["native_progress_score"]
    record["outcome"] = {"environment_valid": True, "status": result["status"], "native_success": success,
                         "native_process_score_0_100": 100 * _score(value, "native progress") if partial and value is not None else None}
    source.update(native_outcome_sha256=entries["sim/evaluation_outcome.json"]["sha256"], model_identity=identity, grades_recomputed=True)
    catalogue = build_process_catalog(case)
    if catalogue["applicable"]:
        expected = [s["slot_id"] for s in catalogue["slots"]]
        record["process"] = {"planned_slot_ids": expected, "slots": []}
        evidence = process_index.get(result["episode_id"])
        if evidence is not None:
            summary, scores_path = evidence
            _require(summary["case_id"] == case["case_id"] and summary["case_contract_sha256"] == case_digest(case)
                     and summary["model_identity"] == identity, "process score episode/candidate mismatch")
            origin = read_json(scores_path / "provenance.json")
            bundle = read_json(Path(origin["bundle"]) / "bundle.json")
            _require(Path(bundle["source_episode"]).resolve() == root and Path(bundle["source_run"]).resolve() == run["root"], "process score belongs to a different selected attempt")
            slots = read_json(scores_path / "slots.json")["slots"]
            _require(len(slots) == len(expected) and {s["slot_id"] for s in slots} == set(expected), "process score fixed denominator changed")
            record["process"]["slots"] = [{"slot_id": s["slot_id"], "status": "not_reached" if s["status"] == "unreached" else s["status"],
                                            "C2": s["C2_score"], "C3": s["C3_score"]} for s in slots]
            source["process_scores"] = {"path": str(scores_path), "summary_sha256": file_sha(scores_path / "summary.json"), "slots": slots}
    return record


def build_verified_report(manifest, *, candidate, source_runs=(), process_scores=(), legacy=None, output=None):
    """Verify sources, select attempts without reading scores, and aggregate.

    Source runs are ordered by the caller; the last listed run containing a
    case wins, then its highest numbered attempt wins. An unfinished latest
    attempt remains missing, never replaced by a higher-scoring earlier run.
    Historical candidates use only the exact reviewed frozen reuse selection.
    """
    validate_manifest(manifest)
    candidate = canonical_candidate(candidate)
    if legacy is None and candidate in {"deepseek", "gpt"}:
        legacy = read_json(LEGACY_PATH)
    plan = make_plan(manifest, candidate=candidate, legacy=legacy)
    sources = _legacy_sources(legacy) if plan["counts"]["retained"] else None
    runs = _runs(source_runs, candidate, plan["model_profile_required"])
    process_index = {}
    for value in process_scores:
        path = Path(value).resolve(strict=True)
        summary = verify_id24_scores(path)
        _require(summary["episode_id"] not in process_index, "multiple process score sources for one episode")
        process_index[summary["episode_id"]] = summary, path
    rows, source_policies, old_initial, selection = [], {}, {}, []
    cases = {c["case_id"]: c for c in manifest["cases"]}
    for row in plan["cases"]:
        case = cases[row["case_id"]]
        if row["action"] == "retain_legacy":
            record, policy, initial = _legacy_record(case, row, sources)
            source_policies[case["case_id"]] = policy
            old_initial.setdefault(case["task_name"], []).extend(initial)
            rows.append(record)
            selection.append({"case_id": case["case_id"], "action": "retain_legacy", "attempt": row["legacy"]["attempt_path"]})
        else:
            chosen = _select_attempt(case, runs)
            selection.append({"case_id": case["case_id"], "action": "evaluate_new_id", "attempt": str(chosen[1]) if chosen else None})
            if chosen:
                rows.append(_new_record(case, chosen, process_index))
    task_initial = {}
    for task in {case["task_name"] for case in manifest["cases"]}:
        ids = [case["case_id"] for case in manifest["cases"] if case["task_name"] == task]
        task_initial[task] = verified_initial_sources(ids, rows, origin="legacy_pinned" if task in old_initial else "id24_sealed")
    report = aggregate(manifest, rows, _policies(manifest), verified_source_policies=source_policies, verified_task_initial=task_initial)
    from .metric_contract import PATH as metric_path
    report.update(schema=SCHEMA, candidate=candidate, source_verified=True, diagnostic_only=False,
                  scene_manifest_sha256=manifest.get("sha256") or fingerprint(manifest), plan_sha256=fingerprint(plan),
                  question_bank_sha256=file_sha(BANK_PATH), metric_contract_sha256=file_sha(metric_path),
                  new_initial_grader_revision=load_question_bank()["scorer"],
                  cohort_kind=plan["cohort_kind"], counts=plan["counts"], model_calls=0, physical_steps=0,
                  attempt_selection_policy="last listed source run containing case, then highest numbered attempt; no score selection",
                  legacy_initial_policy="retained five-scene task uses original question/layout -> subgroup -> dimension denominator",
                  new_initial_policy="fixed question across five layouts -> subgroup -> dimension; eligible missing rows block score; frozen ineligible rows excluded",
                  legacy_task_initial={task: {"source_sha256": item.source_sha256, "schema": item.schema,
                                             "metrics": summarize_initial(item.rows, case_ids=item.case_ids)["metrics"]}
                                       for task, item in task_initial.items() if item.origin == "legacy_pinned"})
    artifact = {"report": report, "records": rows, "plan": plan, "selected_attempts": selection,
                "sources": {"runs": [{"path": str(r["root"]), "run_sha256": r["run_sha256"]} for r in runs],
                            "process_scores": [str(p) for _, p in process_index.values()],
                            "legacy_selection_sha256": fingerprint(legacy) if sources is not None else None}}
    if output is not None:
        target = Path(output).resolve()
        _require(not target.exists(), "report output must be new")
        target.mkdir(parents=True)
        for key, value in artifact.items():
            write_new(target / (key + ".json"), value)
        seal_directory(target)
    return report
