"""Route ID, OOD and older per-wave calibration tables."""

import json

import pytest

from agentbench.id24 import case_calibration as cc


def _case(case_id):
    return {"case_id": case_id}


def _wave(tmp_path, name, ids):
    path = tmp_path / name
    path.write_text(json.dumps({"schema": cc.SCHEMA, "private": True, "release": "unibench-ood24-v1",
                                "cases": [{"case_id": i} for i in ids]}))
    return path


def test_id_cases_keep_the_id_table():
    assert cc.table_path(_case("unibench-id24-v1/push_T/ID1")) == cc.PATH


def test_ood_case_without_a_wave_fails_closed(monkeypatch, tmp_path):
    monkeypatch.setattr(cc, "OOD_DIR", tmp_path)
    case = _case("unibench-ood24-v1/push_T/V1")
    assert cc.table_path(case) == tmp_path / cc.OOD_TABLE
    with pytest.raises(FileNotFoundError):
        cc.case_calibration(case)


def test_separate_tables_are_read_for_older_packages(monkeypatch, tmp_path):
    first = _wave(tmp_path, "ood24.case-calibration.wave1.json", ["unibench-ood24-v1/push_T/V1"])
    second = _wave(tmp_path, "ood24.case-calibration.wave2.json", ["unibench-ood24-v1/push_T/V2"])
    monkeypatch.setattr(cc, "OOD_DIR", tmp_path)
    assert cc.table_path(_case("unibench-ood24-v1/push_T/V1")) == first
    assert cc.table_path(_case("unibench-ood24-v1/push_T/V2")) == second
    assert cc.table_path(_case("unibench-ood24-v1/push_T/V3")) == tmp_path / cc.OOD_TABLE


def test_a_case_in_two_waves_is_rejected(monkeypatch, tmp_path):
    _wave(tmp_path, "ood24.case-calibration.wave1.json", ["unibench-ood24-v1/push_T/V1"])
    _wave(tmp_path, "ood24.case-calibration.wave2.json", ["unibench-ood24-v1/push_T/V1"])
    monkeypatch.setattr(cc, "OOD_DIR", tmp_path)
    with pytest.raises(ValueError, match="two_waves"):
        cc.table_path(_case("unibench-ood24-v1/push_T/V1"))

def test_release_table_takes_priority(monkeypatch, tmp_path):
    case = _case("unibench-ood24-v1/push_T/V1")
    _wave(tmp_path, cc.LEGACY_TABLES[0], [case["case_id"]])
    path = _wave(tmp_path, cc.OOD_TABLE, [case["case_id"]])
    monkeypatch.setattr(cc, "OOD_DIR", tmp_path)
    assert cc.table_path(case) == path
