"""Compile a frozen native checkpoint into public questions/private references."""

from __future__ import annotations

from ..process_semantics import _Unknown, _programs
from ..storage import fingerprint
from .public import build_public
from .rules import RuleContext, legal_actions

VERSION = "agentbench.native16-checkpoint-compilation.v1"


def _reference_schema_issues(public, references):
    """Fail closed if rules ever produce an action outside the full dictionary."""
    issues = []
    operators = {row["skill"]: row for row in public["operators"]}
    for action in references:
        operator = operators.get(action.get("skill"))
        if operator is None:
            issues.append("reference_skill_outside_public_schema")
            continue
        if action.get("object") not in operator["object_domain"].get("enum", []):
            issues.append("reference_object_outside_public_schema")
        parameter = action.get("parameter")
        schema = operator["parameter_schema"]
        if not isinstance(parameter, dict) or set(parameter) != set(
            schema.get("required", [])
        ):
            issues.append("reference_parameter_keys_outside_public_schema")
            continue
        for key, value in parameter.items():
            if value not in schema["properties"][key].get("enum", []):
                issues.append("reference_parameter_value_outside_public_schema")
    return sorted(set(issues))


def _observability_issues(view, task, layout, mapping):
    """Don't grade private queue latency as a candidate's visual mistake."""
    if task["task"] in {
        "press_by_number",
        "solve_equation",
        "push_T",
        "pick_from_conveyor_by_image",
    }:
        return []
    context = RuleContext(view, mapping)
    try:
        programs = _programs(context.registration, "score_list")
        completed = set(view["completed_stage_ids"])
        enabled = None
        metadata = context.registration.get("score_meta")
        transition = (
            isinstance(metadata, list)
            and len(metadata) == 1
            and isinstance(metadata[0], dict)
            and metadata[0].get("mode") == "transition"
        )
        if transition:
            stages = [slot["stage_id"] for slot in layout["slots"]]
            if completed != set(stages[: len(completed)]):
                return ["native_transition_stage_ledger_not_prefix"]
            # Later transitions may revisit an earlier physical condition,
            # e.g. an uncovered block before and after a cover/uncover cycle.
            # Only the next registered entry is currently able to be consumed.
            enabled = set(stages[len(completed) : len(completed) + 1])
        for slot in layout["slots"]:
            stage = slot["stage_id"]
            index = slot["trigger"].get("native_score_entry_index")
            if stage in completed or type(index) is not int or index >= len(programs):
                continue
            if enabled is not None and stage not in enabled:
                continue
            # Keep gripper/stability clauses: a physical placement by itself is
            # not necessarily the public native milestone (e.g. release needed).
            value = context.evaluate(programs[index])
            if value.value is True:
                return ["unconsumed_native_milestone_already_observably_true:" + stage]
    except (_Unknown, KeyError, IndexError, TypeError, ValueError):
        # A missing short-circuited stateful observation does not establish an
        # extra completed milestone. Legal-action rules handle its own unknowns.
        return []
    return []


def compile_checkpoint(view, task, layout):
    """Pure compilation; no I/O, tool/model calls, native imports or simulation.

    ``view`` is the archive loader's verified causal prefix. C2 uses the actual
    consumed-event identities supplied by that loader and is never re-derived
    from current geometry. All C3 references are generated before any answer.
    """
    c2_reasons, c3_reasons = [], []
    frames, truths = view.get("frames"), view.get("truths")
    if (
        not isinstance(frames, list)
        or not frames
        or not isinstance(truths, list)
        or len(frames) != len(truths)
    ):
        raise ValueError("verified_causal_frame_and_truth_prefix_required")
    steps = [frame.get("native_step_id") for frame in frames]
    if steps != list(range(len(frames))):
        raise ValueError("contiguous_causal_prefix_required")
    if (
        view.get("task_name") != task["task"]
        or int(view.get("layout_id", -1)) != layout["layout_id"]
    ):
        raise ValueError("checkpoint_task_or_layout_mismatch")
    completed = view.get("completed_stage_ids")
    if (
        not isinstance(completed, list)
        or len(completed) != len(set(completed))
        or not set(completed) <= set(layout["public_stage_ids"])
    ):
        raise ValueError("actual_native_stage_ledger_required")
    completed = [stage for stage in layout["public_stage_ids"] if stage in completed]
    public, mapping, grounding = build_public(view, task, layout)
    public_reasons = grounding["reasons"]
    c2_reasons.extend(public_reasons)
    c3_reasons.extend(public_reasons)
    c2_reasons.extend(_observability_issues(view, task, layout, mapping))
    references, rule_reasons, facts = legal_actions(view, task["task"], mapping)
    c3_reasons.extend(rule_reasons)
    c3_reasons.extend(_reference_schema_issues(public, references))
    if c3_reasons:
        references = []
    checkpoint = view.get("checkpoint", {})
    result = dict(
        schema=VERSION,
        task_name=task["task"],
        layout_id=layout["layout_id"],
        episode_id=view.get("episode_id"),
        cutoff_step=steps[-1],
        public=public,
        reference=dict(completed_subtasks=completed, legal_next_actions=references),
        eligibility=dict(
            C2=dict(eligible=not c2_reasons, reasons=sorted(set(c2_reasons))),
            C3=dict(
                eligible=bool(references) and not c3_reasons,
                reasons=sorted(set(c3_reasons)),
            ),
        ),
        evidence=dict(
            causal_trace_bindings=checkpoint,
            public_identity_provenance=grounding,
            legal_actions_complete=bool(references) and not c3_reasons,
            historical_stage_ledger=list(completed),
            native_source=task["native_source"],
            source_rule_version="native16-rules.v1",
            **facts,
        ),
    )
    result["compilation_sha256"] = fingerprint(result)
    return result
