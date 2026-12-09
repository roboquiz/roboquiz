import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentbench.id24 import process
from agentbench.id24.questions import QuestionBindingError
from agentbench.storage import fingerprint, case_digest
from agentbench import datapaths

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def cases():
    return json.loads((datapaths.contract("scenes/unibench-id24-v1.json")).read_text())["cases"]


def _case(cases, task, index=0):
    return next(c for c in cases if c["task_name"] == task and c["layout_id"] == index)


def _trace(case, *, sealed=False):
    return {"id24_binding": {"case_contract_sha256": case_digest(case), "source_task_sha256": case["runtime"]["task_source"]["sha256"], "episode_id": "test-episode", "archive_verified": True}, "native_events": [], "real_returns": [], "sealed": sealed, "event_archive_complete": sealed}


def _event(index, value, step, mode="transition"):
    return {"episode_id": "test-episode", "mode": mode, "native_score_entry_index": index, "native_score_value": value, "native_step_id": step, "consumed": True, "sha256": "a" * 64}


def _return(step):
    return {"episode_id": "test-episode", "native_step_id": step, "delivered": True, "context_sha256": "b" * 64}


@pytest.mark.needs_data
def test_14_tasks_213_slots_and_10_task_na(cases):
    catalogs = [process.build_process_catalog(c) for c in cases]
    assert sum(c["applicable"] for c in catalogs) == 70
    assert sum(len(c["slots"]) for c in catalogs) == 213
    assert len({c["task_name"] for c in catalogs if not c["applicable"]}) == 10
    assert all(s["score"] is None and s["status"] == "planned" for c in catalogs for s in c["slots"])
    serialized = json.dumps(catalogs)
    assert '"layout_id": 100000' not in serialized
    assert "normal_single_new_event_C2_example" not in serialized


@pytest.mark.needs_data
def test_arrange_case_cardinality_and_cover_zero_events(cases):
    for i in range(5):
        c = process.build_process_catalog(_case(cases, "arrange_largest_number", i))
        n = c["private_program"]["digit_count"]
        assert len(c["slots"]) == n
        assert [s["trigger"]["native_score_value"] for s in c["slots"]] == ([5, 15, 30, 100] if n == 4 else [5, 15, 25, 40, 100])
    c = process.build_process_catalog(_case(cases, "cover_blocks", 1))
    assert [s["stage_id"] for s in c["slots"]][-3:] == ["GREEN_BLOCK_UNCOVERED", "BLUE_BLOCK_UNCOVERED", "RED_BLOCK_UNCOVERED"]
    assert [s["trigger"]["native_score_value"] for s in c["slots"]][:2] == [0, 0]


@pytest.mark.needs_data
def test_no_native_evidence_never_manufactures_reached_or_zero(cases):
    c = _case(cases, "insert_key")
    trace = _trace(c)
    out = process.select_process_slots(c, trace)
    assert all(s["status"] == "pending" and s["score"] is None for s in out["slots"])
    trace.update(sealed=True, event_archive_complete=True)
    out = process.select_process_slots(c, trace)
    assert all(s["status"] == "unreached" and s["score"] == 0 for s in out["slots"])
    trace["id24_binding"]["archive_verified"] = False
    with pytest.raises(QuestionBindingError, match="unverified"):
        process.select_process_slots(c, trace)


@pytest.mark.needs_data
def test_first_real_return_and_same_cutoff_coalescing(cases):
    c = _case(cases, "cover_blocks")
    trace = _trace(c, sealed=True)
    trace["native_events"] = [_event(0, 0, 158), _event(1, 0, 180)]
    trace["real_returns"] = [_return(150), _return(192), _return(200)]
    out = process.select_process_slots(c, trace)
    assert len(out["selected_questions"]) == 1
    assert out["selected_questions"][0]["cutoff_step"] == 192
    assert len(out["selected_questions"][0]["slot_ids"]) == 2
    assert [s["trigger_step"] for s in out["slots"][:2]] == [158, 180]
    assert all(s["score"] is None for s in out["slots"][:2])
    trace["real_returns"] = [_return(150)]
    out = process.select_process_slots(c, trace)
    assert all(s["status"] == "reached_context_blocked" for s in out["slots"][:2])


@pytest.mark.needs_data
def test_numeric_score_peak_is_not_native_event_evidence(cases):
    c = _case(cases, "build_tower")
    trace = _trace(c, sealed=True)
    trace["peak_progress"] = 1.0
    trace["expert_result"] = {"success": True, "process_score": 100}
    assert not process.select_process_slots(c, trace)["selected_questions"]
    trace["native_events"] = [_event(0, 30, 1)]  # Wrong entry/value binding.
    trace["real_returns"] = [_return(1)]
    assert not process.select_process_slots(c, trace)["selected_questions"]


@pytest.mark.needs_data
def test_foreign_event_and_context_are_rejected(cases):
    c = _case(cases, "insert_key")
    trace = _trace(c)
    trace["native_events"] = [_event(0, 15, 158)]
    trace["native_events"][0]["episode_id"] = "another-model-episode"
    with pytest.raises(QuestionBindingError, match="not_bound"):
        process.select_process_slots(c, trace)
    trace["native_events"][0]["episode_id"] = "test-episode"
    trace["real_returns"] = [_return(192)]
    trace["real_returns"][0]["context_sha256"] = "not-a-hash"
    with pytest.raises(QuestionBindingError, match="not_bound"):
        process.select_process_slots(c, trace)


@pytest.mark.needs_data
def test_terminal_stop_requires_actual_native_success(cases):
    c = _case(cases, "solve_equation")
    v = _trace(c)
    v["frames"] = [{"native_step_id": 12, "reward_state": {"environment": {"end_flag": [True], "success": [True]}}}]
    assert process.legal_case_actions(c, v, {})[0] == [{"skill": "STOP", "object": None, "parameter": {}}]
    v["frames"][-1]["reward_state"]["environment"]["success"] = [False]
    actions, reasons, _ = process.legal_case_actions(c, v, {})
    assert not actions and "failed_terminal_checkpoint_has_no_legal_continuation" in reasons


@pytest.mark.needs_data
def test_store_order_follows_case_not_old_tape_first(cases):
    class Context:
        def __init__(self): self.actions = []
        def programs(self): return [["dummy"]]
        def object_goal(self, *args, **kwargs): return False
        def known(self, value, *args): return value
        def public(self, label): return label.upper()
        def add(self, skill, label, **parameter): self.actions.append(process.action(skill, self.public(label), **parameter))
    c = Context()
    process._store_ordered(c, process.case_program(_case(cases, "store_tools_in_toolbox", 4)))
    assert c.actions == [process.action("STORE_TOOL", "WRENCH", target="WRENCH_SLOT", pose="MATCH_SLOT")]


@pytest.mark.needs_data
def test_toy_group_order_binds_actual_native_peg(cases):
    class Interpreter:
        def evaluate(self, *args): return SimpleNamespace(value=False)
    class Context:
        def __init__(self):
            self.actions, self.interpreter = [], Interpreter()
            groups = [range(0, 4), range(4, 7), range(7, 9), range(9, 10)]
            self.view = {"frames": [{"object_metadata": {f"block{i}": {"instance_config": {"category": "stackingblocks", "category_idx": g}} for g, ids in enumerate(groups) for i in ids}}]}
            self.native = []
            for g, ids in enumerate(groups):
                self.native.append(["is_A_xy_close_to_B_support_point", {"label_A": f"block{ids.start}", "label_B": "stack_base", "point_B": f"pole/{g}"}])
                self.native.extend([["is_A_depth_in_B", {"label_A": f"block{i}", "label_B": "stack_base"}] for i in ids])
        def programs(self): return [self.native]
        def known(self, value, *args): return value.value
        def add(self, skill, label, **parameter): self.actions.append(process.action(skill, "TOY_PIECE_" + label[5:], **parameter))
    c = Context()
    process._toy_ordered(c, process.case_program(_case(cases, "play_stacking_toy", 2)))
    assert {a["object"] for a in c.actions} == {"TOY_PIECE_4", "TOY_PIECE_5", "TOY_PIECE_6"}
    assert {a["parameter"]["target"] for a in c.actions} == {"PEG_1"}


def test_same_native16_joint_scorer_and_no_partial_format_credit():
    compilation = {"public": {"subtasks": [{"subtask_id": "S1"}], "objects": [{"object_id": "O1"}, {"object_id": "O2"}], "operators": [{"skill": "PLACE", "object_domain": {"enum": ["O1", "O2"]}, "parameter_schema": {"type": "object", "properties": {"target": {"type": "string", "enum": ["T1", "T2"]}}, "required": ["target"], "additionalProperties": False}}]}, "reference": {"completed_subtasks": ["S1"], "legal_next_actions": [{"skill": "PLACE", "object": "O1", "parameter": {"target": "T1"}}, {"skill": "PLACE", "object": "O2", "parameter": {"target": "T2"}}]}, "eligibility": {"C2": {"eligible": True}, "C3": {"eligible": True}}, "evidence": {"legal_actions_complete": True}}
    good = {"completed_subtasks": ["S1"], "next_action": compilation["reference"]["legal_next_actions"][0]}
    result = process.score_process_answer(json.dumps(good), compilation)
    assert result["C2_score"] == result["C3_score"] == 1
    mixed = copy.deepcopy(good)
    mixed["next_action"]["parameter"]["target"] = "T2"
    assert process.score_process_answer(json.dumps(mixed), compilation)["C3_score"] == pytest.approx(2 / 3)
    good["explanation"] = "extra field"
    result = process.score_process_answer(json.dumps(good), compilation)
    assert result["C2_score"] == result["C3_score"] == 0


@pytest.mark.needs_data
def test_fold_bottom_first_uses_native_hem_obligation(cases):
    class Interpreter:
        def evaluate(self, *args): return SimpleNamespace(value=False)
    class Context:
        def __init__(self): self.actions, self.interpreter = [], Interpreter()
        def programs(self, name):
            return [[["is_garment_pointA_close_to_pointB_by_y_range", {"point_A": "left_sleeve", "point_B": "right_chest"}], ["is_garment_pointA_close_to_pointB_by_y_range", {"point_A": "right_sleeve", "point_B": "left_chest"}], ["is_garment_pointA_close_to_pointB_by_y_range", {"point_A": "left_hem", "point_B": "left_shoulder"}]]]
        def known(self, value, *args): return value.value if hasattr(value, "value") else value
        def add(self, skill, label, **parameter): self.actions.append(process.action(skill, "GARMENT", **parameter))
    c = Context()
    process._fold_ordered(c, process.case_program(_case(cases, "fold_clothes", 4)))
    assert c.actions == [process.action("FOLD_HEM", "GARMENT", target="SHOULDER_REGION", pose="ALIGNED_HEM")]


def test_public_process_projection_never_contains_gold_and_requires_ready():
    compilation = {"protocol": process.PROTOCOL, "question_id": "q", "question": {"C2": "done?", "C3": "next?"}, "public": {"operators": []}, "private_instruction_receipt": {"text": "instruction", "original_text": "private_raw", "evidence": {"source_directory": "private_path"}}, "reference": {"completed_subtasks": ["secret"], "legal_next_actions": ["secret"]}, "evidence": {"legal_actions_complete": True}, "dispatch_ready": False}
    with pytest.raises(QuestionBindingError, match="not_dispatch_ready"):
        process.public_process_question(compilation)
    compilation["dispatch_ready"] = True
    public = process.public_process_question(compilation)
    assert set(public) == {"protocol", "question_id", "instruction", "question", "public"}
    assert "secret" not in json.dumps(public) and "private" not in json.dumps(public)


@pytest.mark.needs_data
def test_causal_view_identity_is_checked_before_compilation(cases):
    c = _case(cases, "insert_key")
    view = _trace(c)
    with pytest.raises(QuestionBindingError, match="causal_view_identity_mismatch"):
        process.compile_process_checkpoint(c, view)
    view["real_returns"] = [_return(-1)]
    with pytest.raises(QuestionBindingError, match="actual_return_context_not_bound"):
        process.select_process_slots(c, view)
