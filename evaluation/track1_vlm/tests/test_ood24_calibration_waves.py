"""OOD24 calibration is frozen per evaluation wave and never shared with ID24."""

import json

import pytest

from agentbench.id24 import case_calibration as cc
from agentbench.storage import file_sha


def _case(case_id):
    return {"case_id": case_id}


def _wave(tmp_path, name, ids):
    path = tmp_path / name
    path.write_text(json.dumps({"schema": cc.SCHEMA, "private": True, "release": "unibench-ood24-v1",
                                "cases": [{"case_id": i} for i in ids]}))
    return name, file_sha(path)


def test_id_cases_keep_the_id_table():
    assert cc.table_path(_case("unibench-id24-v1/push_T/ID1")) == cc.PATH


def test_ood_case_without_a_wave_fails_closed(monkeypatch, tmp_path):
    monkeypatch.setattr(cc, "OOD_DIR", tmp_path)
    monkeypatch.setattr(cc, "OOD_TABLES", {})
    case = _case("unibench-ood24-v1/push_T/V1")
    assert cc.table_path(case) == cc.OOD_PATH
    with pytest.raises(ValueError, match="table_changed"):
        cc.case_calibration(case)


def test_each_ood_case_resolves_to_exactly_one_pinned_wave(monkeypatch, tmp_path):
    first = _wave(tmp_path, "ood24.case-calibration.wave1.json", ["unibench-ood24-v1/push_T/V1"])
    second = _wave(tmp_path, "ood24.case-calibration.wave2.json", ["unibench-ood24-v1/push_T/V2"])
    monkeypatch.setattr(cc, "OOD_DIR", tmp_path)
    monkeypatch.setattr(cc, "OOD_TABLES", dict([first, second]))
    assert cc.table_path(_case("unibench-ood24-v1/push_T/V1")).name == first[0]
    assert cc.table_path(_case("unibench-ood24-v1/push_T/V2")).name == second[0]
    assert cc.table_path(_case("unibench-ood24-v1/push_T/V3")) == cc.OOD_PATH


def test_a_case_in_two_waves_is_rejected(monkeypatch, tmp_path):
    first = _wave(tmp_path, "ood24.case-calibration.wave1.json", ["unibench-ood24-v1/push_T/V1"])
    second = _wave(tmp_path, "ood24.case-calibration.wave2.json", ["unibench-ood24-v1/push_T/V1"])
    monkeypatch.setattr(cc, "OOD_DIR", tmp_path)
    monkeypatch.setattr(cc, "OOD_TABLES", dict([first, second]))
    with pytest.raises(ValueError, match="two_waves"):
        cc.table_path(_case("unibench-ood24-v1/push_T/V1"))
