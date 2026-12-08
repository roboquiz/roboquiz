"""Offline deterministic ID24 scores from verified first-response campaigns."""

from __future__ import annotations

import copy
from collections import Counter
from pathlib import Path

from ..native16 import PROTOCOL, Native16Invalid
from ..native16.live_scoring import _records
from ..native16.pipeline import _output, _private, _safe
from ..native16.scoring import METRICS
from ..storage import file_sha, fingerprint, read_json, seal_directory, verify_directory
from .process import score_process_answer
from .process_archive import validate_id24_bundle
from .process_qa import verify_id24_campaign


def _compute(bundle, campaign):
    validation = validate_id24_bundle(bundle)
    frozen = read_json(bundle / "bundle.json")
    verified = verify_id24_campaign(bundle, campaign)
    metadata, records = verified["metadata"], verified["records"]
    if (metadata.get("bundle_sha256") != validation["bundle_sha256"]
        or metadata.get("model_id") != frozen["model_id"]
        or metadata.get("campaign_path") != str(campaign)
        or metadata.get("tool_calls_executed") != 0
        or metadata.get("physical_control_steps_added") != 0):
        raise Native16Invalid("id24_verified_campaign_binding_mismatch")
    _records(records, frozen, metadata)
    answers = {row["question_id"]: row for row in records}
    rows = copy.deepcopy(frozen["slots"])
    slots = {row["slot_id"]: row for row in rows}
    grades = []
    for question in frozen["questions"]:
        if not question["eligible"]:
            continue
        qid = question["question_id"]
        response = answers.get(qid)
        if response is None or response["response_status"] != "normal":
            for sid in question["slot_ids"]:
                slots[sid].update(status="pending", C2_score=None, C3_score=None,
                                  reasons=["qa_first_response_" + (response or {}).get("response_status", "pending")])
            continue
        compilation = read_json(_safe(bundle, question["compilation_path"]))
        grade = score_process_answer(response["answer_text"], compilation)
        if not (grade["C2_eligible"] and grade["C3_eligible"]):
            raise Native16Invalid("id24_answer_reference_no_longer_eligible")
        violation = response.get("response_violation")
        if violation is not None:
            for metric in ("C2_score", "C3_score", *METRICS):
                if grade[metric] is not None:
                    grade[metric] = 0
            grade.update(format_valid=False, parse_error="response_protocol_violation", response_violation=violation)
        record = {
            "question_id": qid, "request_sha256": question["request_sha256"],
            "answer_text": response["answer_text"], "response_violation": violation,
            "response_evidence_sha256": response["response_evidence_sha256"],
            "answer_record_sha256": fingerprint(response), "source_verified": True,
            **grade,
        }
        grades.append(record)
        for sid in question["slot_ids"]:
            slots[sid].update(status="scored", C2_score=grade["C2_score"], C3_score=grade["C3_score"],
                              source_verified=True, grade=record)
    unresolved = Counter(row["status"] for row in rows if row["status"] not in {"scored", "unreached"})
    complete = not unresolved
    metrics = {dimension: sum(row[dimension + "_score"] for row in rows) / len(rows) if complete else None for dimension in ("C2", "C3")}
    summary = {
        "schema": "agentbench.id24.process-scores.v1", "protocol": PROTOCOL,
        "case_id": frozen["case_id"], "case_contract_sha256": frozen["case_contract_sha256"],
        "episode_id": frozen["episode_id"], "model_id": frozen["model_id"], "model_identity": frozen["model_identity"],
        "status": "complete" if complete else "incomplete", "fixed_slot_count": len(rows),
        "C2": metrics["C2"], "C3": metrics["C3"], "metrics": metrics,
        "reached_questions": len(frozen["questions"]), "scored_questions": len(grades),
        "unreached_slots": sum(row["status"] == "unreached" for row in rows),
        "unresolved_status_counts": dict(unresolved),
        "answer_provenance": "verified_first_capture", "answer_provenance_verified": True,
        "bundle_sha256": validation["bundle_sha256"], "bundle_implementation_sha256": frozen["implementation_sha256"],
        "scorer_implementation_sha256": file_sha(Path(__file__)),
        "capture_implementation_sha256": metadata["capture_implementation_sha256"],
        "campaign_sha256": metadata["campaign_sha256"], "campaign_plan_sha256": metadata["campaign_plan_sha256"],
        "qa_dispatch_count": metadata["qa_dispatch_count"], "capture_status": metadata["status"],
        "scoring_model_calls": 0, "physical_control_steps_added": 0,
    }
    return summary, rows, grades, verified


def score_id24_campaign(bundle, campaign, output):
    """Score immutable raw first responses; do not invoke a provider or tool."""
    bundle, campaign = Path(bundle).resolve(strict=True), Path(campaign).resolve(strict=True)
    summary, slots, grades, verified = _compute(bundle, campaign)
    output = _output(output, [bundle, campaign, Path(__file__).parent])
    _private(output / "summary.json", summary)
    _private(output / "slots.json", {"protocol": PROTOCOL, "slots": slots})
    _private(output / "answers-scored.json", {"protocol": PROTOCOL, "records": grades})
    _private(output / "verified-records.json", verified)
    _private(output / "provenance.json", {"schema": "agentbench.id24.process-score-source.v1",
        "bundle": str(bundle), "campaign": str(campaign), "bundle_sha256": summary["bundle_sha256"],
        "campaign_sha256": summary["campaign_sha256"], "scoring_model_calls": 0})
    seal_directory(output)
    return summary


def verify_id24_scores(path):
    root = Path(path).resolve(strict=True)
    verify_directory(root)
    source = read_json(root / "provenance.json")
    summary, slots, grades, verified = _compute(Path(source["bundle"]), Path(source["campaign"]))
    if (read_json(root / "summary.json") != summary
        or read_json(root / "slots.json")["slots"] != slots
        or read_json(root / "answers-scored.json")["records"] != grades
        or read_json(root / "verified-records.json") != verified):
        raise Native16Invalid("id24_process_scores_not_reproducible")
    return summary
