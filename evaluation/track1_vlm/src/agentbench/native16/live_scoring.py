"""Grade host-captured first answers without changing frozen zero-call bundles."""

from __future__ import annotations

import copy
import csv
import hashlib
import io
import re
from collections import Counter
from pathlib import Path

from ..storage import (
    file_sha,
    fingerprint,
    read_json,
    seal_directory,
    verify_directory,
    write_bytes_new,
    write_new,
)
from . import PROTOCOL, Native16Invalid
from .aggregation import aggregate_scores
from .pipeline import _output, _private, _safe, validate_bundle
from .protocol import finite_json, load_catalogue
from .scoring import METRICS, score_answer

SCORE_SCHEMA = "agentbench.native16.live-scores.v1"
SOURCE_SCHEMA = "agentbench.native16.live-score-source.v1"
RECORDS_SCHEMA = "agentbench.native16.verified-answer-snapshot.v1"
LEADERBOARD_SCHEMA = "agentbench.native16.verified-leaderboard.v1"


def _scorer_hash():
    source = __loader__.get_source(__name__)
    if type(source) is not str:
        raise Native16Invalid("live_scorer_source_unavailable")
    return hashlib.sha256(source.encode()).hexdigest()


def _verify_campaign(bundle, campaign):
    # Only this verifier can promote answers to the captured-source path. The
    # zero-call answers importer remains independent and unverified.
    from .qa import verify_campaign

    return verify_campaign(bundle, campaign)


def _sha(value):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _source(bundle, campaign):
    bundle = Path(bundle).resolve(strict=True)
    campaign = Path(campaign).resolve(strict=True)
    validation = validate_bundle(bundle)
    frozen = read_json(bundle / "bundle.json")
    verified = _verify_campaign(bundle, campaign)
    if type(verified) is not dict or not finite_json(verified):
        raise Native16Invalid("verified_campaign_result_invalid")
    metadata = verified.get("metadata")
    if type(metadata) is not dict:
        raise Native16Invalid("verified_campaign_metadata_missing")
    if (
        metadata.get("bundle_sha256") != validation["bundle_sha256"]
        or metadata.get("model_id") != frozen["model_id"]
        or metadata.get("campaign_path") != str(campaign)
        or type(metadata.get("diagnostic_only")) is not bool
        or any(
            not _sha(metadata.get(key))
            for key in (
                "capture_implementation_sha256",
                "campaign_sha256",
                "campaign_plan_sha256",
            )
        )
        or type(metadata.get("qa_dispatch_count")) is not int
        or metadata["qa_dispatch_count"] < 0
    ):
        raise Native16Invalid("verified_campaign_identity_or_version_invalid")
    records = verified.get("records")
    _records(records, frozen, metadata)
    return bundle, campaign, frozen, records, metadata


def _records(records, frozen, metadata):
    if (
        type(metadata) is not dict
        or not finite_json(metadata)
        or type(metadata.get("qa_dispatch_count")) is not int
        or metadata["qa_dispatch_count"] < 0
    ):
        raise Native16Invalid("verified_answer_snapshot_metadata_invalid")
    if type(records) is not list or not finite_json(records):
        raise Native16Invalid("verified_answer_records_invalid")
    known = {q["question_id"]: q for q in frozen["questions"] if q["eligible"]}
    seen, normal = set(), 0
    for record in records:
        if type(record) is not dict or type(record.get("question_id")) is not str:
            raise Native16Invalid("verified_answer_record_identity_invalid")
        qid = record["question_id"]
        if qid not in known or qid in seen:
            raise Native16Invalid(
                "verified_answer_unknown_blocked_or_duplicate_question"
            )
        seen.add(qid)
        if record.get("request_sha256") != known[qid]["request_sha256"]:
            raise Native16Invalid("verified_answer_request_mismatch")
        status = record.get("response_status")
        if status not in {"normal", "infra_error", "uncertain", "pending"}:
            raise Native16Invalid("verified_answer_status_invalid")
        violation = record.get("response_violation")
        if violation is not None and (type(violation) is not str or not violation):
            raise Native16Invalid("verified_answer_violation_invalid")
        if status == "normal":
            normal += 1
            if "answer_text" not in record or not _sha(
                record.get("response_evidence_sha256")
            ):
                raise Native16Invalid("verified_answer_evidence_missing")
    if normal > metadata["qa_dispatch_count"]:
        raise Native16Invalid("verified_answers_exceed_dispatch_count")


def _compute(bundle, campaign, frozen, records, metadata):
    catalogue = load_catalogue(bundle / "private/catalogue.json")
    _records(records, frozen, metadata)
    by_question = {record["question_id"]: record for record in records}
    rows = copy.deepcopy(frozen["slots"])
    by_slot = {row["slot_id"]: row for row in rows}
    grades = []
    diagnostic = frozen["diagnostic_only"] or metadata["diagnostic_only"]
    for question in frozen["questions"]:
        if not question["eligible"]:
            continue
        qid = question["question_id"]
        response = by_question.get(qid)
        if response is None or response["response_status"] != "normal":
            status = (response or {}).get("response_status", "pending")
            for sid in question["slot_ids"]:
                by_slot[sid].update(
                    status="pending",
                    C2_score=None,
                    C3_score=None,
                    reasons=["qa_first_response_" + status],
                )
            continue
        compilation = read_json(_safe(bundle, question["compilation_path"]))
        grade = score_answer(response["answer_text"], compilation)
        if not (grade["C2_eligible"] and grade["C3_eligible"]):
            raise Native16Invalid("verified_answer_reference_no_longer_eligible")
        violation = response.get("response_violation")
        if violation is not None:
            for metric in ("C2_score", "C3_score", *METRICS):
                if grade[metric] is not None:
                    grade[metric] = 0
            grade.update(
                format_valid=False,
                parse_error="response_protocol_violation",
                response_violation=violation,
            )
        graded = {
            "question_id": qid,
            "request_sha256": question["request_sha256"],
            "answer_text": copy.deepcopy(response["answer_text"]),
            "response_violation": violation,
            "response_evidence_sha256": response["response_evidence_sha256"],
            "answer_record_sha256": fingerprint(response),
            "source_verified": True,
            "official_question_result": not diagnostic,
            **grade,
        }
        grades.append(graded)
        for sid in question["slot_ids"]:
            by_slot[sid].update(
                status="scored",
                C2_score=grade["C2_score"],
                C3_score=grade["C3_score"],
                source_verified=True,
                grade=graded,
            )
    summary = aggregate_scores(catalogue, rows, model_id=frozen["model_id"])
    unresolved = Counter(
        row["status"] for row in rows if row["status"] not in {"scored", "not_reached"}
    )
    reason_counts = Counter(
        reason
        for row in rows
        if row["status"] not in {"scored", "not_reached"}
        for reason in row.get("reasons", [])
    )
    question_metrics = {
        key: sum(row[key] for row in grades) / len(grades) if grades else None
        for key in ("C2_score", "C3_score")
    }
    summary.update(
        schema=SCORE_SCHEMA,
        bundle_sha256=file_sha(bundle / "bundle.json"),
        catalogue_sha256=frozen["catalogue_sha256"],
        implementation_sha256=frozen["implementation_sha256"],
        scorer_implementation_sha256=_scorer_hash(),
        capture_implementation_sha256=metadata["capture_implementation_sha256"],
        campaign_sha256=metadata["campaign_sha256"],
        campaign_plan_sha256=metadata["campaign_plan_sha256"],
        model_identity=frozen["model_identity"],
        source_run=frozen["source_run"],
        diagnostic_only=diagnostic,
        answer_provenance="verified_capture",
        answer_provenance_verified=True,
        verified_scored_questions=len(grades),
        official_scored_questions=len(grades) if not diagnostic else 0,
        scored_questions=len(grades),
        reached_questions=len(frozen["questions"]),
        qa_dispatch_count=metadata["qa_dispatch_count"],
        scoring_model_calls=0,
        physical_control_steps_added=0,
        capture_status=metadata.get("status"),
        leaderboard_eligible=summary["status"] == "complete" and not diagnostic,
        incomplete_reasons=[
            f"{key}:{value}" for key, value in sorted(unresolved.items())
        ],
        unresolved_reason_counts=dict(sorted(reason_counts.items())),
        question_conditional={
            "description": "diagnostic average over normally answered questions, each question once; never the fixed-slot main score",
            "question_count": len(grades),
            "metrics": question_metrics,
        },
    )
    return summary, rows, grades


def score_campaign(bundle, campaign, output):
    """Pure grading of verified first answers; no inference or tool execution."""
    bundle, campaign, frozen, records, metadata = _source(bundle, campaign)
    summary, rows, grades = _compute(bundle, campaign, frozen, records, metadata)
    out = _output(
        output, [bundle, campaign, frozen["source_run"], Path(__file__).parent]
    )
    _private(out / "summary.json", summary)
    _private(out / "slots.json", {"protocol": PROTOCOL, "slots": rows})
    _private(out / "answers-scored.json", {"protocol": PROTOCOL, "records": grades})
    _private(
        out / "verified-records.json",
        {
            "schema": RECORDS_SCHEMA,
            "protocol": PROTOCOL,
            "records": records,
            "metadata": metadata,
        },
    )
    _private(
        out / "provenance.json",
        {
            "schema": SOURCE_SCHEMA,
            "protocol": PROTOCOL,
            "bundle": str(bundle),
            "bundle_sha256": summary["bundle_sha256"],
            "campaign": str(campaign),
            "campaign_plan_sha256": metadata["campaign_plan_sha256"],
            "campaign_sha256": metadata["campaign_sha256"],
            "capture_implementation_sha256": metadata["capture_implementation_sha256"],
            "scorer_implementation_sha256": summary["scorer_implementation_sha256"],
            "scoring_model_calls": 0,
        },
    )
    seal_directory(out)
    return summary


def _load_live(root, summary):
    provenance = read_json(root / "provenance.json")
    saved = read_json(root / "verified-records.json")
    if (
        type(provenance) is not dict
        or type(saved) is not dict
        or not finite_json(provenance)
        or not finite_json(saved)
        or provenance.get("schema") != SOURCE_SCHEMA
        or provenance.get("protocol") != PROTOCOL
        or saved.get("schema") != RECORDS_SCHEMA
        or saved.get("protocol") != PROTOCOL
        or provenance.get("scorer_implementation_sha256") != _scorer_hash()
    ):
        raise Native16Invalid("live_score_source_or_scorer_version_invalid")
    bundle, campaign, frozen, current, current_metadata = _source(
        provenance["bundle"], provenance["campaign"]
    )
    metadata, records = saved["metadata"], saved["records"]
    _records(records, frozen, metadata)
    stable = (
        "bundle_sha256",
        "model_id",
        "campaign_plan_sha256",
        "capture_implementation_sha256",
        "campaign_path",
        "diagnostic_only",
    )
    if any(metadata.get(key) != current_metadata.get(key) for key in stable):
        raise Native16Invalid("live_score_campaign_identity_changed")
    if metadata.get("qa_dispatch_count", -1) > current_metadata["qa_dispatch_count"]:
        raise Native16Invalid("live_score_dispatch_history_regressed")
    by_question = {row["question_id"]: row for row in current}
    for row in records:
        if (
            row.get("response_status") == "normal"
            and by_question.get(row["question_id"]) != row
        ):
            raise Native16Invalid("live_score_first_answer_changed")
    recomputed, slots, grades = _compute(bundle, campaign, frozen, records, metadata)
    if (
        summary != recomputed
        or read_json(root / "slots.json") != {"protocol": PROTOCOL, "slots": slots}
        or read_json(root / "answers-scored.json")
        != {"protocol": PROTOCOL, "records": grades}
        or any(
            provenance.get(key) != metadata.get(key)
            for key in (
                "bundle_sha256",
                "campaign_plan_sha256",
                "campaign_sha256",
                "capture_implementation_sha256",
            )
        )
    ):
        raise Native16Invalid("live_score_recomputation_mismatch")
    return summary


def _legacy(root, summary):
    """Old imported answers remain diagnostic, regardless of self-asserted flags."""
    if summary.get("schema") != "agentbench.native16.aggregation.v1":
        raise Native16Invalid("legacy_score_schema_invalid")
    provenance = summary.get("answer_provenance")
    if provenance not in {"unverified_import", "no_imported_answers"}:
        raise Native16Invalid("legacy_score_cannot_claim_verified_capture")
    result = copy.deepcopy(summary)
    result["leaderboard_eligible"] = False
    result["verified_scored_questions"] = 0
    result["scoring_model_calls"] = 0
    saved_grades = read_json(root / "answers-scored.json")
    grades = saved_grades.get("records") if type(saved_grades) is dict else None
    if (
        type(grades) is not list
        or not finite_json(grades)
        or any(
            type(row) is not dict
            or any(
                type(row.get(key)) not in {int, float} or not 0 <= row[key] <= 1
                for key in ("C2_score", "C3_score")
            )
            for row in grades
        )
    ):
        raise Native16Invalid("legacy_scored_question_records_invalid")
    result["scored_questions"] = len(grades)
    result["question_conditional"] = {
        "question_count": len(grades),
        "metrics": {
            key: sum(row[key] for row in grades) / len(grades) if grades else None
            for key in ("C2_score", "C3_score")
        },
    }
    if provenance == "no_imported_answers" and not summary.get("diagnostic_only"):
        source = read_json(root / "provenance.json")
        bundle = Path(source["bundle"]).resolve(strict=True)
        validation = validate_bundle(bundle)
        frozen = read_json(bundle / "bundle.json")
        if (
            source.get("bundle_sha256") != validation["bundle_sha256"]
            or summary.get("bundle_sha256") != validation["bundle_sha256"]
            or summary.get("model_id") != frozen["model_id"]
            or summary.get("catalogue_sha256") != frozen["catalogue_sha256"]
            or summary.get("implementation_sha256") != frozen["implementation_sha256"]
        ):
            raise Native16Invalid("legacy_score_bundle_binding_invalid")
        if not frozen["diagnostic_only"] and all(
            row["status"] == "not_reached" for row in frozen["slots"]
        ):
            expected = aggregate_scores(
                load_catalogue(bundle / "private/catalogue.json"),
                frozen["slots"],
                model_id=frozen["model_id"],
            )
            if (
                summary["status"] != "complete"
                or summary["metrics"] != expected["metrics"]
            ):
                raise Native16Invalid("legacy_zero_score_recomputation_mismatch")
            imported = root / "imported-answers.json"
            imported_packet = (
                read_json(imported) if imported.exists() else {"records": []}
            )
            if type(imported_packet) is not dict:
                raise Native16Invalid("legacy_import_packet_invalid")
            if not imported_packet.get("records"):
                result["leaderboard_eligible"] = True
    return result


def write_verified_leaderboard(score_paths, output):
    """Report comparable main scores and separately labelled answer diagnostics."""
    score_paths = list(score_paths)
    rows, models, catalogues, implementations, captures, scorers = (
        [],
        set(),
        set(),
        set(),
        set(),
        set(),
    )
    for path in score_paths:
        root = Path(path).resolve(strict=True)
        verify_directory(root)
        summary = read_json(root / "summary.json")
        if (
            type(summary) is not dict
            or not finite_json(summary)
            or summary.get("protocol") != PROTOCOL
        ):
            raise Native16Invalid("leaderboard_score_protocol_invalid")
        summary = (
            _load_live(root, summary)
            if summary.get("schema") == SCORE_SCHEMA
            else _legacy(root, summary)
        )
        identity = summary.get("model_id") or summary.get("source_run")
        if type(identity) is not str or not identity or identity in models:
            raise Native16Invalid("duplicate_or_invalid_leaderboard_model")
        models.add(identity)
        catalogues.add(summary["catalogue_sha256"])
        implementations.add(summary["implementation_sha256"])
        live = summary.get("schema") == SCORE_SCHEMA
        if live:
            captures.add(summary["capture_implementation_sha256"])
            scorers.add(summary["scorer_implementation_sha256"])
        coverage = summary["coverage"]
        count = summary.get("question_conditional", {}).get("question_count", 0)
        conditional = summary.get("question_conditional", {}).get("metrics", {})
        model = summary.get("model_identity", {})
        rows.append(
            dict(
                model_id=identity,
                model=model.get("model"),
                provider=model.get("provider"),
                reasoning_effort=model.get("reasoning_effort"),
                source_run=summary.get("source_run"),
                status=summary["status"],
                leaderboard_eligible=summary["leaderboard_eligible"],
                C2=summary["metrics"]["C2_score"],
                C3=summary["metrics"]["C3_score"],
                C2_rank=None,
                C3_rank=None,
                conditional_C2=conditional.get("C2_score"),
                conditional_C3=conditional.get("C3_score"),
                conditional_question_count=count,
                conditional_scope="normally answered questions, each once; diagnostic only",
                slot_conditional_C2=summary.get("conditional", {})
                .get("metrics", {})
                .get("C2_score"),
                slot_conditional_C3=summary.get("conditional", {})
                .get("metrics", {})
                .get("C3_score"),
                verified_scored_questions=summary.get("verified_scored_questions", 0),
                scored_questions=summary.get("scored_questions", 0),
                reached_questions=summary.get("reached_questions"),
                planned_slots=coverage["planned_slots"],
                reached_slots=coverage["reached_slots"],
                scored_slots=coverage["scored_slots"],
                pending_slots=coverage["status_counts"].get("pending", 0),
                blocked_slots=coverage["status_counts"].get(
                    "reached_reference_blocked", 0
                ),
                missing_episode_slots=coverage["status_counts"].get(
                    "missing_episode", 0
                ),
                answer_provenance=summary.get("answer_provenance"),
                answer_provenance_verified=live or summary["leaderboard_eligible"],
                incomplete_reasons=summary.get(
                    "incomplete_reasons",
                    [
                        f"{key}:{value}"
                        for key, value in coverage["status_counts"].items()
                        if key not in {"not_reached", "scored"}
                    ],
                ),
                qa_dispatch_count=summary.get("qa_dispatch_count", 0),
                scoring_model_calls=0,
                coverage=coverage,
            )
        )
    if len(catalogues) > 1:
        raise Native16Invalid("leaderboard_mixed_catalogue_versions")
    if len(implementations) > 1:
        raise Native16Invalid("leaderboard_mixed_implementation_versions")
    if len(captures) > 1 or len(scorers) > 1:
        raise Native16Invalid("leaderboard_mixed_capture_or_scorer_versions")
    for metric in ("C2", "C3"):
        eligible = sorted(
            (row for row in rows if row["leaderboard_eligible"]),
            key=lambda row: (-row[metric], row["model_id"]),
        )
        prior, rank = None, None
        for index, row in enumerate(eligible, 1):
            if row[metric] != prior:
                rank, prior = index, row[metric]
            row[metric + "_rank"] = rank
    out = _output(output, score_paths)
    result = dict(
        schema=LEADERBOARD_SCHEMA,
        protocol=PROTOCOL,
        catalogue_sha256=next(iter(catalogues), None),
        implementation_sha256=next(iter(implementations), None),
        capture_implementation_sha256=next(iter(captures), None),
        scorer_implementation_sha256=next(iter(scorers), None),
        conditional_description="C2/C3 main scores keep the complete fixed-slot plan; conditional_C2/C3 use only normally answered questions and never determine rank",
        rows=rows,
        scoring_model_calls=0,
    )
    write_new(out / "leaderboard.json", result)
    columns = [
        "model_id",
        "model",
        "provider",
        "reasoning_effort",
        "status",
        "leaderboard_eligible",
        "C2",
        "C3",
        "C2_rank",
        "C3_rank",
        "conditional_C2",
        "conditional_C3",
        "conditional_question_count",
        "conditional_scope",
        "verified_scored_questions",
        "scored_questions",
        "reached_questions",
        "planned_slots",
        "reached_slots",
        "scored_slots",
        "pending_slots",
        "blocked_slots",
        "missing_episode_slots",
        "answer_provenance",
        "answer_provenance_verified",
        "qa_dispatch_count",
        "scoring_model_calls",
        "incomplete_reasons",
    ]
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    write_bytes_new(out / "leaderboard.csv", stream.getvalue().encode())
    seal_directory(out)
    return result
