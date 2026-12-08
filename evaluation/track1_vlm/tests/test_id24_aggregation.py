import pytest

from agentbench.id24.aggregation import native_execution, scene_metrics, aggregate
from agentbench.id24.aggregation import verified_initial_sources
from agentbench.id24.initial_metrics import INITIAL_GROUPS, summarize_initial


def outcome(success=False, partial=None):
    return dict(environment_valid=True, status="success" if success else "failure",
                native_success=success, native_process_score_0_100=partial)


def test_binary_success_and_pack_partial_are_different():
    assert native_execution(outcome(True), partial_score_available=False) == 1
    assert native_execution(outcome(False), partial_score_available=False) == 0
    assert native_execution(outcome(False, 100), partial_score_available=True) == 1
    assert native_execution(outcome(False, 25), partial_score_available=True) == .25
    assert native_execution(outcome(True), partial_score_available=True) is None
    with pytest.raises(ValueError, match="Binary-only"):
        native_execution(outcome(True, 100), partial_score_available=False)


def test_not_applicable_is_c1_and_not_three_way_zero():
    r = scene_metrics(dict(initial=dict(A=1, B=1, C1=1), outcome=outcome(True)),
                      process_applicable=False, partial_score_available=False)
    assert r["metrics"]["Overall"] == 1
    assert r["metrics"]["Reasoning"] == 1
    assert r["metrics"]["C2"] is None


def test_unreached_slots_stay_in_denominator_missing_is_not_zero():
    row = dict(initial=dict(A=1, B=1, C1=1), outcome=outcome(False, 50),
               process=dict(planned_slot_ids=["one", "two"], slots=[
                   dict(slot_id="one", status="scored", C2=1, C3=1),
                   dict(slot_id="two", status="not_reached")]))
    r = scene_metrics(row, process_applicable=True, partial_score_available=True)
    assert r["metrics"]["C2"] == .5
    assert r["metrics"]["Reasoning"] == pytest.approx(2/3)
    row["process"]["slots"].pop()
    r = scene_metrics(row, process_applicable=True, partial_score_available=True)
    assert r["metrics"]["Overall"] is None
    assert r["metrics"]["C2"] is None


def test_incomplete_scope_cannot_publish_a_24_task_total():
    manifest = dict(cases=[dict(case_id=f"t{task}/{i}", task_name=f"t{task}", layout_id=i)
                           for task in range(24) for i in range(5)])
    policies = {f"t{task}":dict(process_applicable=False, partial_score_available=False) for task in range(24)}
    rows = [dict(case_id=c["case_id"], initial=dict(A=1, B=1, C1=1), outcome=outcome(True)) for c in manifest["cases"]]
    report = aggregate(manifest, rows, policies)
    assert report["metrics"]["Overall"] == 1
    rows.pop()
    report = aggregate(manifest, rows, policies)
    assert report["metrics"]["Overall"] is None
    assert report["status"] == "incomplete"


def test_record_cannot_shorten_frozen_process_denominator():
    row = dict(initial=dict(A=1, B=1, C1=1), outcome=outcome(False, 50),
               process=dict(planned_slot_ids=["one"], slots=[
                   dict(slot_id="one", status="scored", C2=1, C3=1)]))
    with pytest.raises(ValueError, match="frozen case catalogue"):
        scene_metrics(row, process_applicable=True, partial_score_available=True,
                      expected_slot_ids=["one", "two"])
    row["process"].pop("planned_slot_ids")
    result = scene_metrics(row, process_applicable=True, partial_score_available=True,
                           expected_slot_ids=["one", "two"])
    assert result["metrics"]["C2"] is None


def initial_rows():
    headers = [dict(question_id=q, dimension=d, group=g) for q, d, g in (
        ("rare", "A", "A1"), ("common", "A", "A1"), ("localize", "A", "A2"),
        ("goal", "B", "B1"), ("plan", "C", "C1"))]
    rows = []
    for case in range(5):
        for header in headers:
            excluded = header["question_id"] == "rare" and case != 0
            score = None if excluded else 0 if header["question_id"] == "common" else 1
            rows.append(dict(header, report_case_id=f"t0/{case}", eligible=not excluded,
                             score=score, status="not_graded" if excluded else "scored", format_compliant=True))
    return headers, rows


def test_question_first_denominator_survives_unequal_frozen_exclusions():
    headers, rows = initial_rows()
    value = summarize_initial(rows, questions=headers, case_ids=[f"t0/{i}" for i in range(5)])
    assert value["metrics"]["A1"] == .5
    assert value["metrics"]["A2"] == 1
    assert value["metrics"]["A"] == .75  # NOT old scene-first (.75+.5+.5+.5+.5)/5=.55
    assert value["questions"]["rare"]["ineligible_cases"] == 4
    assert value["metric_status"]["A3"] == value["metric_status"]["B3"] == "not_applicable"
    assert all(group in value["metrics"] for group in INITIAL_GROUPS)
    # The identical pinned old rows retain exactly the same hierarchy.
    assert summarize_initial(rows, case_ids=[f"t0/{i}" for i in range(5)])["metrics"] == value["metrics"]


@pytest.mark.parametrize("missing", ["case", "eligible_answer", "question"])
def test_missing_evidence_is_not_an_ineligible_zero_or_drop_null(missing):
    headers, rows = initial_rows()
    if missing == "case": rows = [r for r in rows if r["report_case_id"] != "t0/4"]
    elif missing == "question": rows = [r for r in rows if r["question_id"] != "rare"]
    else: rows[0]["score"] = None
    result = summarize_initial(rows, questions=headers, case_ids=[f"t0/{i}" for i in range(5)])
    assert result["metrics"]["A1"] is None and result["metrics"]["A"] is None
    assert result["metric_status"]["A1"] == "missing"
    assert result["metric_status"]["A3"] == "not_applicable"


def test_strict_format_zero_remains_in_question_denominator():
    headers, rows = initial_rows()
    rows[0].update(score=0, format_compliant=False)
    result = summarize_initial(rows, questions=headers)
    assert result["metrics"]["A1"] == 0 and result["metrics"]["A"] == .5


def bound_report_fixture():
    headers, source_rows = initial_rows()
    manifest = dict(cases=[dict(case_id=f"t{task}/{i}", task_name=f"t{task}", layout_id=i)
                           for task in range(24) for i in range(5)])
    policies, records, receipts = {}, [], {}
    for task in range(24):
        name = f"t{task}"
        questions = headers if task == 0 else [r for r in headers if r["group"] != "A2"]
        policies[name] = dict(process_applicable=False, partial_score_available=False, initial_questions=questions)
        ids = [f"{name}/{i}" for i in range(5)]
        for i, case_id in enumerate(ids):
            local = [dict(row, report_case_id=case_id) for row in source_rows
                     if row["report_case_id"] == f"t0/{i}" and any(q["question_id"] == row["question_id"] for q in questions)]
            records.append(dict(case_id=case_id, initial=summarize_initial(local)["metrics"], outcome=outcome(True),
                                source={"initial_rows": local, "result_sha256": "a" * 64}))
        receipts[name] = verified_initial_sources(ids, records, origin="id24_sealed")
    return manifest, records, policies, receipts


def test_verified_rows_define_detail_domain_and_no_c2_c3_zero_for_na():
    manifest, records, policies, receipts = bound_report_fixture()
    report = aggregate(manifest, records, policies, verified_task_initial=receipts)
    assert report["status"] == "complete"
    assert report["metrics"]["A2"] == 1  # Only t0 has this fixed group, not 1/24.
    assert report["metrics"]["A3"] is report["metrics"]["B3"] is None
    assert report["metrics"]["C2"] is report["metrics"]["C3"] is None
    assert report["metrics"]["Reasoning"] == report["metrics"]["C1"] == 1
    task = next(row for row in report["tasks"] if row["task_name"] == "t0")
    assert task["metrics"]["A"] == .75
    assert task["metrics"]["VQA"] == pytest.approx((.75 + 1 + 1) / 3)
    assert task["metrics"]["Overall"] == pytest.approx(.7 + .3 * task["metrics"]["VQA"])
    # Frozen applicable A2 with missing answer must block global A2, not vanish.
    records[0]["source"]["initial_rows"][2]["score"] = None
    receipts["t0"] = verified_initial_sources([f"t0/{i}" for i in range(5)], records, origin="id24_sealed")
    report = aggregate(manifest, records, policies, verified_task_initial=receipts)
    assert report["metrics"]["A2"] is None and report["metrics"]["Overall"] is None


def test_task_receipt_cannot_override_verified_rows_or_scalar_score():
    from dataclasses import replace
    manifest, records, policies, receipts = bound_report_fixture()
    receipt = receipts["t0"]
    corrupt = [dict(row) for row in receipt.rows]
    corrupt[0]["score"] = 0
    receipts["t0"] = replace(receipt, rows=tuple(corrupt))
    with pytest.raises(ValueError, match="differ from verified source"):
        aggregate(manifest, records, policies, verified_task_initial=receipts)
    receipts.pop("t0")
    report = aggregate(manifest, records, policies, verified_task_initial=receipts)
    assert next(row for row in report["tasks"] if row["task_name"] == "t0")["metrics"]["A"] is None
