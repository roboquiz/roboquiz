"""Semantic OOD keeps the owner's native New7 construction wording; other splits stay exact."""

import hashlib
import json

import pytest

from agentbench.id24.runtime import ID24RuntimeError
from agentbench.runtime.id24_new7 import read_bound_new7_initial_state

NATIVE = "Among the three tabletop objects, lift the one whose category differs from the other two."
PARAPHRASE = "The object whose category differs from the other two is the one to lift."
KEYS = {"task_id": "find_category_outlier", "seed": 1701900050, "rule_version": "v1", "split": "id"}


def _file(tmp_path, name, value):
    path = tmp_path / name
    path.write_text(json.dumps(value))
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _binding(tmp_path, slot, text, *, bound_instruction=NATIVE, logical=PARAPHRASE):
    files = [_file(tmp_path, "task_initial_state.json", dict(KEYS, instruction=NATIVE)),
             _file(tmp_path, "bound_initial_state.json", dict(KEYS, instruction=bound_instruction, objects={})),
             _file(tmp_path, "logical_instruction.json", {"text": logical})]
    return {"case_id": f"unibench-ood24-v1/find_category_outlier/{slot}", "task_name": "find_category_outlier",
            "instruction": {"text": text, "raw_episode_instruction": text}, "input_files": files}


def test_semantic_case_accepts_native_state_with_its_recorded_paraphrase(tmp_path):
    state = read_bound_new7_initial_state(_binding(tmp_path, "S2", PARAPHRASE))
    assert state["instruction"] == NATIVE


def test_semantic_case_rejects_a_paraphrase_the_recording_does_not_carry(tmp_path):
    with pytest.raises(ID24RuntimeError, match="frozen_instruction_state_mismatch"):
        read_bound_new7_initial_state(_binding(tmp_path, "S2", PARAPHRASE, logical="Lift something else."))


def test_semantic_case_rejects_a_native_state_that_differs_from_the_bound_state(tmp_path):
    with pytest.raises(ID24RuntimeError, match="semantic_native_state_unbound"):
        read_bound_new7_initial_state(_binding(tmp_path, "S4", PARAPHRASE, bound_instruction="Other text."))


@pytest.mark.parametrize("slot", ["V2", "B4"])
def test_other_ood_splits_keep_the_exact_wording_guard(tmp_path, slot):
    with pytest.raises(ID24RuntimeError, match="frozen_instruction_state_mismatch"):
        read_bound_new7_initial_state(_binding(tmp_path, slot, PARAPHRASE))
    assert read_bound_new7_initial_state(_binding(tmp_path, slot, NATIVE))["instruction"] == NATIVE


def _pack(monkeypatch, slot, case_instruction):
    from types import SimpleNamespace

    from agentbench.runtime import id24_special as special

    scene = {"program": ["B", "D", "C", "A"], "asset_domain_id": "d1"}
    files = {"scene_manifest.json": scene,
             "CASE.json": dict(scene, instruction=case_instruction, split=slot[0])}
    owner = SimpleNamespace(for_scene=lambda s: {"spec": {}}, configure_native_roles=lambda config, spec: dict(config))
    monkeypatch.setattr(special, "_receipt", lambda *a: None)
    monkeypatch.setattr(special, "_owned", lambda *a: owner)
    monkeypatch.setattr(special, "_json", lambda record, name: files[name])
    record = {"task_name": "pack_mixed_objects_into_box_v1", "case_id": f"unibench-ood24-v1/pack/{slot}",
              "ood24": {"slot": slot},
              "instruction": {"text": "Start with B, followed by D and C, and finish with A.",
                              "raw_episode_instruction": "Place B, then D, then C, then A."}}
    return special.configure_pack_task({}, record, binding={}, source_receipt={})


def test_semantic_pack_matches_its_recorded_paraphrase(monkeypatch):
    result = _pack(monkeypatch, "S4", "Start with B, followed by D and C, and finish with A.")
    assert result["program"] == ["B", "D", "C", "A"] and result["evaluation_allow_B"] is False
    with pytest.raises(ID24RuntimeError, match="pack_case_program_or_domain_mismatch"):
        _pack(monkeypatch, "S4", "Place B, then D, then C, then A.")


def test_visual_pack_still_matches_the_raw_episode_text(monkeypatch):
    assert _pack(monkeypatch, "V2", "Place B, then D, then C, then A.")["program"] == ["B", "D", "C", "A"]
    with pytest.raises(ID24RuntimeError, match="pack_case_program_or_domain_mismatch"):
        _pack(monkeypatch, "V2", "Start with B, followed by D and C, and finish with A.")
