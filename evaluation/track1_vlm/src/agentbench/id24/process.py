"""Case-program C2/C3 binding over real native events and causal archives.

No evaluation history, source demonstration or score threshold can manufacture
a reached checkpoint.  Legal-action rules read the same predicates as native16;
only instruction order/group bindings differ for the new ID cases.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

from ..storage import fingerprint, case_digest
from ..native16 import PROTOCOL
from ..native16.compiler import _observability_issues, _reference_schema_issues
from ..native16.public import build_public
from ..native16.rules import (
    CLEANUP, RuleContext, _released, actual_success, action, legal_actions,
)
from ..native16.scoring import score_answer
from ..process_semantics import _Unknown, _atoms, _program, _project
from .questions import NEW7, _objects, case_program, QuestionBindingError
from .instructions import model_instruction

NOT_APPLICABLE = NEW7 | {
    "pack_mixed_objects_into_box_v1", "match_and_pick_from_conveyor",
    "pour_liquid_into_cup",
}
CATALOGUE_PATH = Path(__file__).parents[1] / "data/native16.v1.json"


def _catalogue():
    return json.loads(CATALOGUE_PATH.read_text())


def build_process_catalog(case_record):
    case = copy.deepcopy(case_record)
    task = case["task_name"]
    base = {"schema": "agentbench.id24.process-catalog.v1", "case_id": case["case_id"], "case_contract_sha256": case_digest(case), "task_name": task, "layout_id": case["layout_id"], "protocol": PROTOCOL}
    if task in NOT_APPLICABLE:
        return base | {"applicable": False, "reason": "no_frozen_process_questions_for_this_task", "stage_catalogue": [], "slots": []}
    old = _catalogue()
    spec = copy.deepcopy(next(t for t in old["tasks"] if t["task"] == task))
    # Reuse the stage/trigger definition, never an old layout identity or gold.
    stage_rows = copy.deepcopy(spec["stage_catalogue"])
    triggers = [copy.deepcopy(s["trigger"]) for s in spec["layouts"][0]["slots"]]
    program = case_program(case)
    if task == "arrange_largest_number":
        stage_rows = stage_rows[:program["digit_count"]]
        triggers = [{"mode": "transition", "first_consumption_only": True, "native_score_entry_index": i, "native_score_value": score} for i, score in enumerate(program["native_scores"])]
    elif task == "cover_blocks":
        stage_rows = stage_rows[:3] + [{"stage_id": color.upper() + "_BLOCK_UNCOVERED", "subtask_id": color.upper() + "_BLOCK_UNCOVERED", "definition": f"The {color} block was uncovered at its instructed native program stage."} for color in program["uncover_order"]]
    elif task == "press_by_number":
        objects = _objects(case)
        cards = [objects.get("num0"), objects.get("num1")]
        if any(not c or type(c.get("category_idx")) is not int for c in cards):
            raise QuestionBindingError("press_card_counts_not_bound")
        left, right = [c["category_idx"] for c in cards]
        if left < 0 or right < 0:
            raise QuestionBindingError("press_card_count_negative")
        for trigger, count in zip(triggers, (2 * left + 2, 2 * left + 2 * right + 4)):
            trigger["consumed_check_count"] = count
        program["press_counts"] = [left, right]
    if len(stage_rows) != len(triggers):
        raise QuestionBindingError("native_process_stage_trigger_cardinality_mismatch")
    slots = [{"slot_id": case["case_id"] + "/" + stage["stage_id"], "stage_id": stage["stage_id"], "trigger": trigger, "status": "planned", "score": None} for stage, trigger in zip(stage_rows, triggers)]
    # Task/source metadata is the new frozen case, not a claimed old SHA.
    spec.pop("layouts")
    spec["stage_catalogue"] = stage_rows
    spec["native_source"] = copy.deepcopy(case.get("runtime", {}).get("task_source", {}))
    layout = {"layout_id": case["layout_id"], "public_stage_ids": [s["stage_id"] for s in stage_rows], "slots": slots, **({"digit_count": program["digit_count"]} if "digit_count" in program else {})}
    return base | {"applicable": True, "stage_catalogue": stage_rows, "slots": slots, "private_task_spec": spec, "private_layout_spec": layout, "private_program": program, "question": copy.deepcopy(old["question"]), "answer_template": copy.deepcopy(old["answer_template"]), "scoring": {"C2": "historical_completed_set_exact_accuracy", "C3": "max_same_reference(skill + skill*object + skill*object*parameter)/3", "format_error": "both_zero", "unreached_sealed_slot": "both_zero", "missing_qualification": "blocked_not_zero"}}


def _bound_trace(case, trace):
    binding = trace.get("id24_binding", {})
    if (binding.get("case_contract_sha256") != case_digest(case)
        or binding.get("source_task_sha256") != case.get("runtime", {}).get("task_source", {}).get("sha256")
        or not binding.get("episode_id")
        or binding.get("archive_verified") is not True):
        raise QuestionBindingError("process_trace_case_or_source_unverified")
    return binding


def _digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def select_process_slots(case_record, trace):
    """Bind each fixed slot to its first real return after its first event.

    The caller verifies the archive bytes first. Events carry native score-entry
    identities, including zero-valued cover events; numeric score rises alone
    are never sufficient. A sealed, exhaustively archived non-arrival is zero.
    """
    catalog = build_process_catalog(case_record)
    if not catalog["applicable"]:
        return catalog | {"selected_questions": []}
    binding = _bound_trace(case_record, trace)
    events, returns = trace.get("native_events", []), trace.get("real_returns", [])
    for event in events:
        if event.get("episode_id") != binding["episode_id"] or type(event.get("native_step_id")) is not int or event["native_step_id"] < 0 or not _digest(event.get("sha256")):
            raise QuestionBindingError("native_event_not_bound")
    for returned in returns:
        if returned.get("episode_id") != binding["episode_id"] or type(returned.get("native_step_id")) is not int or returned["native_step_id"] < 0 or returned.get("delivered") is not True or not _digest(returned.get("context_sha256")):
            raise QuestionBindingError("actual_return_context_not_bound")
    if [e["native_step_id"] for e in events] != sorted(e["native_step_id"] for e in events):
        raise QuestionBindingError("native_events_not_chronological")
    if [r["native_step_id"] for r in returns] != sorted(r["native_step_id"] for r in returns):
        raise QuestionBindingError("real_returns_not_chronological")
    slots, groups = [], {}
    exhaustive = trace.get("sealed") is True and trace.get("event_archive_complete") is True
    for original in catalog["slots"]:
        slot = copy.deepcopy(original)
        t = slot["trigger"]
        matching = []
        for event in events:
            if t["mode"] == "native_success":
                matches = event.get("end_flag") is True and event.get("success") is True
            elif t["mode"] == "native_check_segment":
                matches = event.get("mode") == "native_check_segment" and event.get("consumed_check_count", -1) >= t["consumed_check_count"]
            else:
                matches = (event.get("mode") == t["mode"] and event.get("native_score_entry_index") == t["native_score_entry_index"] and event.get("native_score_value") == t["native_score_value"] and event.get("consumed") is True)
            if matches:
                matching.append(event)
        if not matching:
            slot.update(status="unreached" if exhaustive else "pending", score=0 if exhaustive else None)
        else:
            event = matching[0]
            returned = next((r for r in returns if r["native_step_id"] >= event["native_step_id"]), None)
            slot.update(status="reached_context_blocked", trigger_step=event["native_step_id"], event_sha256=event["sha256"], score=None)
            if returned:
                cutoff = returned["native_step_id"]
                qid = "id24_process_" + fingerprint({"episode": binding["episode_id"], "case": catalog["case_contract_sha256"], "cutoff": cutoff, "context": returned["context_sha256"]})[:24]
                slot.update(status="selected_pending_compilation", cutoff_step=cutoff, question_id=qid)
                groups.setdefault(qid, {"question_id": qid, "cutoff_step": cutoff, "context_sha256": returned["context_sha256"], "slot_ids": []})["slot_ids"].append(slot["slot_id"])
        slots.append(slot)
    return catalog | {"slots": slots, "selected_questions": list(groups.values()), "episode_id": binding["episode_id"]}


def _store_ordered(c, program):
    native = c.programs()[0]
    for label in program["tool_order"]:
        position_program = copy.deepcopy(native)
        for name, args in _atoms(position_program):
            if name == "is_A_functional_point_close_to_B_functional_point":
                args["is_align_qpos"] = False
        position = c.known(c.object_goal(position_program, label, subject_keys=("label_A", "label_B")), "tool_position_unknown")
        complete = c.known(c.object_goal(native, label, subject_keys=("label_A", "label_B")), "tool_full_pose_unknown")
        target = c.public(label) + "_SLOT"
        if not position:
            c.add("STORE_TOOL", label, target=target, pose="MATCH_SLOT")
            return
        if not complete:
            c.add("ALIGN_TOOL", label, target=target, pose="MATCH_SLOT")
            c.add("STORE_TOOL", label, target=target, pose="MATCH_SLOT")
            return
        released = _released(c, c.public(label))
        if released is None:
            raise _Unknown("object_release_ownership_unproven:" + c.public(label))
        if not released:
            c.add("RELEASE_OBJECT", label, target=target)
            return
    c.cleanup(native)


def _fold_ordered(c, program):
    native = c.programs("trigger_check_list")[0]
    for part in program["fold_order"]:
        if part == "bottom":
            atoms = [row for row in _atoms(native) if (str(row[1].get("point_A", "")).endswith("_hem") or any(str(p).endswith("_hem") for p in row[1].get("line_A", [])))]
            if not atoms:
                raise _Unknown("garment_hem_program_missing")
            good = c.known(_program(c.interpreter, atoms), "garment_hem_geometry_unknown")
            if not good:
                c.add("FOLD_HEM", "target", target="SHOULDER_REGION", pose="ALIGNED_HEM")
                return
        else:
            side = part.split("_")[0]
            projected = _project(native, names={"is_garment_pointA_close_to_pointB_by_x_range", "is_garment_pointA_close_to_pointB_by_y_range"}, arguments={"point_A": part})
            if projected is None:
                raise _Unknown("garment_sleeve_program_missing:" + side)
            if not c.known(_program(c.interpreter, projected), "garment_sleeve_geometry_unknown"):
                c.add("FOLD_SLEEVE", "target", side=side.upper(), target="OPPOSITE_CHEST_REGION")
                return
    entry = c.registration.get("trigger_check_list", [[]])[0][0]
    if not isinstance(entry[0], list) or not entry[0]:
        raise _Unknown("garment_native_release_return_trigger_missing")
    c.cleanup([*entry[0], *native])


def _toy_ordered(c, program):
    native = c.programs()[0]
    metadata = c.view["frames"][0].get("object_metadata", {})
    grouped = {}
    for label, row in metadata.items():
        config = row.get("instance_config", {})
        if config.get("category") == "stackingblocks":
            grouped.setdefault(config.get("category_idx"), set()).add(label)
    if sorted(len(labels) for labels in grouped.values()) != [1, 2, 3, 4]:
        raise _Unknown("toy_initial_group_inventory_unbound")
    for group in program["groups"]:
        labels = next(labels for labels in grouped.values() if len(labels) == group["count"])
        atoms = [row for row in _atoms(native) if row[1].get("label_A") in labels]
        if not atoms:
            raise _Unknown("toy_group_native_program_missing")
        states = [(row, c.known(c.interpreter.evaluate(*row), "toy_group_geometry_unknown")) for row in atoms]
        if all(value for _, value in states):
            continue
        peg_atoms = [row for row, _ in states if row[0] == "is_A_xy_close_to_B_support_point"]
        if len(peg_atoms) != 1:
            raise _Unknown("toy_group_peg_binding_ambiguous")
        args = peg_atoms[0][1]
        tokens = [value for value in args.values() if isinstance(value, str) and re.fullmatch(r"pole/[0-3]", value)]
        if len(tokens) != 1:
            raise _Unknown("toy_group_peg_token_missing")
        peg = "PEG_" + tokens[0].split("/")[-1]
        near = {label: c.known(c.interpreter.evaluate("is_A_xy_close_to_B_support_point", dict(args, label_A=label)), "toy_piece_peg_position_unknown") for label in labels}
        bad = {label for label in labels if not near[label]}
        for (name, args), good in states:
            if not good and name == "is_A_depth_in_B":
                bad.add(args["label_A"])
            if not good and name == "is_AB_xy_distance_within_threshold":
                a, b = args["label_A"], args["label_B"]
                if near.get(a) and near.get(b):
                    bad.update((a, b))
        for label in sorted(bad):
            c.add("PLACE_TOY_PIECE", label, target=peg, pose="ALIGNED_AND_SEATED")
        if not c.actions:
            raise _Unknown("toy_group_defect_not_bound_to_specific_piece")
        return
    c.cleanup(native)


def legal_case_actions(case_record, view, mapping):
    """Current legal triples; all unknown native obligations block dispatch."""
    _bound_trace(case_record, view)
    task = case_record["task_name"]
    if task in NOT_APPLICABLE:
        return [], ["process_vqa_not_applicable"], {}
    if actual_success(view):
        return [action("STOP")], [], {"actual_success": True}
    env = view["frames"][-1].get("reward_state", {}).get("environment", {})
    single = lambda value: value[0] if isinstance(value, list) and len(value) == 1 else value
    if single(env.get("end_flag")) is True or single(env.get("success")) is False:
        return [], ["failed_terminal_checkpoint_has_no_legal_continuation"], {}
    if task not in {"store_tools_in_toolbox", "fold_clothes", "play_stacking_toy"}:
        return legal_actions(view, task, mapping)
    context = RuleContext(view, mapping)
    try:
        {"store_tools_in_toolbox": _store_ordered, "fold_clothes": _fold_ordered, "play_stacking_toy": _toy_ordered}[task](context, case_program(case_record))
    except (_Unknown, KeyError, IndexError, TypeError, ValueError) as error:
        return [], [str(error) if isinstance(error, _Unknown) else "case_rule_signal_missing:" + type(error).__name__], {}
    unique = {fingerprint(row): row for row in context.actions}
    return [unique[k] for k in sorted(unique)], ([] if unique else ["no_proven_legal_next_action"]), {"predicate_evaluations": context.interpreter.results, "case_program_sha256": fingerprint(case_program(case_record))}


def compile_process_checkpoint(case_record, view):
    """Compile a selected cutoff only after causal context and native evidence.

    ``view`` has the existing native16 verified causal archive shape plus the
    ID24 binding, original native_events, and real_returns.  The first true
    returned cutoff is selected from these records, never from action end time
    guessed by the evaluator.  No private event/slot identity is in public.
    """
    catalog = select_process_slots(case_record, view)
    if not catalog["applicable"]:
        raise QuestionBindingError("process_vqa_not_applicable")
    if (view.get("task_name") != case_record["task_name"]
        or view.get("layout_id") != case_record["layout_id"]
        or view.get("episode_id") != catalog["episode_id"]
        or view.get("instruction") != model_instruction(case_record)["text"]):
        raise QuestionBindingError("process_causal_view_identity_mismatch")
    frames, truths = view.get("frames", []), view.get("truths", [])
    steps = [f.get("native_step_id") for f in frames]
    if not frames or len(truths) != len(frames) or steps != list(range(len(frames))):
        raise QuestionBindingError("contiguous_causal_frame_truth_prefix_required")
    cutoff = steps[-1]
    selected = next((q for q in catalog["selected_questions"] if q["cutoff_step"] == cutoff), None)
    if selected is None:
        raise QuestionBindingError("cutoff_is_not_first_real_return_after_native_event")
    if view.get("context_sha256") != selected["context_sha256"]:
        raise QuestionBindingError("own_context_archive_hash_mismatch")
    completed = [s["stage_id"] for s in catalog["slots"] if s.get("trigger_step", cutoff + 1) <= cutoff]
    causal = copy.deepcopy(view)
    causal["completed_stage_ids"] = completed
    task, layout = catalog["private_task_spec"], catalog["private_layout_spec"]
    public, mapping, grounding = build_public(causal, task, layout)
    c2_reasons = list(grounding["reasons"]) + _observability_issues(causal, task, layout, mapping)
    legal, rule_reasons, facts = legal_case_actions(case_record, causal, mapping)
    c3_reasons = list(grounding["reasons"]) + rule_reasons + _reference_schema_issues(public, legal)
    if c3_reasons:
        legal = []
    result = {"schema": "agentbench.id24.process-compilation.v1", "protocol": PROTOCOL, "case_id": catalog["case_id"], "case_contract_sha256": catalog["case_contract_sha256"], "question_id": selected["question_id"], "episode_id": catalog["episode_id"], "cutoff_step": cutoff, "question": catalog["question"], "public": public, "reference": {"completed_subtasks": completed, "legal_next_actions": legal}, "eligibility": {"C2": {"eligible": not c2_reasons, "reasons": sorted(set(c2_reasons))}, "C3": {"eligible": bool(legal) and not c3_reasons, "reasons": sorted(set(c3_reasons))}}, "evidence": {"legal_actions_complete": bool(legal) and not c3_reasons, "own_context_sha256": selected["context_sha256"], "public_identity_provenance": grounding, "historical_stage_ledger": completed, "case_program_sha256": fingerprint(catalog["private_program"]), **facts}}
    result["dispatch_ready"] = result["eligibility"]["C2"]["eligible"] and result["eligibility"]["C3"]["eligible"]
    result["private_instruction_receipt"] = model_instruction(case_record)
    result["evidence"]["instruction_normalization_policy_sha256"] = result["private_instruction_receipt"]["policy_sha256"]
    result["compilation_sha256"] = fingerprint(result)
    return result


def public_process_question(compilation):
    """Project only the answer-independent public contract after qualification."""
    if compilation.get("dispatch_ready") is not True:
        raise QuestionBindingError("process_compilation_not_dispatch_ready")
    return {
        "protocol": compilation["protocol"],
        "question_id": compilation["question_id"],
        "instruction": compilation["private_instruction_receipt"]["text"],
        "question": copy.deepcopy(compilation["question"]),
        "public": copy.deepcopy(compilation["public"]),
    }


def score_process_answer(answer_text, compilation, *, response_status="normal"):
    """Use exactly the existing native16 deterministic scorer for all models."""
    return score_answer(answer_text, compilation, response_status=response_status)
