"""Selection metrics driven by recorded episode target sets."""
from .goal_sets import merge_goal_catalog, read_goal_sets


def choice_rows(rows):
    explicit = [row for row in rows if row.get("kind") == "target_selection"]
    if explicit:
        return explicit
    return [row for row in rows if row.get("kind") == "action"
            and row.get("action") in ("grasp", "push", "press")
            and row.get("event") == "occurred"]


def selection_metrics(actions, meta, target_config):
    from .compute_metrics import candidate_aliases, resolve_label, event_time, safe_ratio
    meta = merge_goal_catalog(actions, meta)
    goals = read_goal_sets(meta)
    feasible = set(goals["feasible_target_objects"]) if goals else set()
    initial = set(goals["initial_target_objects"]) if goals else set()
    labels, _ = candidate_aliases(meta)
    selections = []
    for index, row in enumerate(choice_rows(actions), 1):
        label = row.get("layout_label") or resolve_label(row, labels)
        selections.append({
            "selection_index": index, "arm": row.get("arm"),
            "operation_id": row.get("operation_id"), "object": row.get("object"),
            "layout_label": label, "sim_time_s": event_time(row),
            "correct": label in feasible if goals and label is not None else None,
        })
    evaluable = [row for row in selections if row["correct"] is not None]
    correct = sum(row["correct"] for row in evaluable)
    first_label = selections[0]["layout_label"] if selections else None
    return {
        "definition": "all selections use feasible targets; first selection uses initial ordered target set",
        "scope_warning": None if goals else "missing episode goal catalog; cannot reconstruct dynamic goals",
        "target_objects": sorted(feasible), "initial_target_objects": sorted(initial),
        "grasp_selection_count": len(selections), "selection_count": len(selections),
        "evaluable_selection_count": len(evaluable),
        "unknown_label_count": sum(row["layout_label"] is None for row in selections),
        "first_selection_correct": first_label in initial if goals and first_label is not None else None,
        "sequential_correct_count": correct, "sequential_accuracy": safe_ratio(correct, len(evaluable)),
        "selections": selections,
    }


def stage_transition_metrics(rows, meta, target_config, official_success=None):
    from .compute_metrics import candidate_aliases, resolve_label, event_time, safe_ratio
    meta = merge_goal_catalog(rows, meta)
    goals = read_goal_sets(meta)
    labels, _ = candidate_aliases(meta)
    feasible = set(goals["feasible_target_objects"]) if goals else set()
    choices = choice_rows(rows)
    choice_ids = {id(row) for row in choices}
    ordered = sorted(enumerate(rows), key=lambda item: (
        float("inf") if event_time(item[1]) is None else event_time(item[1]), item[0]))
    transitions = []
    counts = dict(reasonable=0, wrong=0, repeated=0, stagnation=0, unknown=0, terminal=0)
    for position, (_, transition) in enumerate(ordered):
        if transition.get("kind") != "goal_transition":
            continue
        detail = {"stage_index": transition.get("stage_index"),
                  "completion_time_s": event_time(transition), "counted_in_denominator": False}
        targets = transition.get("next_target_objects")
        if not goals or not isinstance(targets, list) or not set(targets) <= feasible:
            detail["outcome"] = "unevaluable"
            counts["unknown"] += 1
        elif transition.get("terminal") is True:
            if targets:
                raise ValueError("terminal goal transition has nonempty next target set")
            detail["outcome"] = "no_remaining_targets"
            counts["terminal"] += 1
        elif not targets:
            detail["outcome"] = "unevaluable"
            counts["unknown"] += 1
        else:
            # Goal state can change after loss/recovery, before the next choice.
            # Such changes must be explicit, never inferred from the last grasp.
            choice = None
            for _, later in ordered[position + 1:]:
                if later.get("kind") == "goal_state":
                    updated = later.get("current_target_objects")
                    if not isinstance(updated, list) or not set(updated) <= feasible:
                        raise ValueError("invalid updated target set")
                    targets = updated
                if id(later) in choice_ids:
                    choice = later
                    break
                if later.get("kind") == "goal_transition":
                    break
            detail["remaining_target_objects"] = sorted(targets)
            if choice is None:
                if official_success is True:
                    detail["outcome"] = "terminal_success"
                    counts["terminal"] += 1
                else:
                    detail["outcome"] = "stagnation"
                    detail["counted_in_denominator"] = True
                    counts["stagnation"] += 1
            else:
                label = choice.get("layout_label") or resolve_label(choice, labels)
                detail.update(next_grasp_layout_label=label, next_grasp_time_s=event_time(choice))
                if label is None:
                    detail["outcome"] = "unevaluable"
                    counts["unknown"] += 1
                elif label in targets:
                    detail["outcome"] = "reasonable_transition"
                    detail["counted_in_denominator"] = True
                    counts["reasonable"] += 1
                else:
                    detail["outcome"] = "wrong_target"
                    detail["counted_in_denominator"] = True
                    counts["wrong"] += 1
                    if label in transition.get("completed_target_objects", []):
                        counts["repeated"] += 1
        transitions.append(detail)
    if not goals:
        counts["unknown"] += sum(row.get("kind") == "subtask" and row.get("event") == "completed"
                                 and row.get("source") in ("score", "trigger_score") for row in rows)
    denominator = counts["reasonable"] + counts["wrong"] + counts["stagnation"]
    return {
        "definition": "correct next choices / (correct + wrong next choices + stagnation)",
        "reasonable_rule": "first choice following stage completion belongs to its explicit next target set",
        "target_objects": sorted(feasible),
        "reasonable_transition_count": counts["reasonable"], "wrong_target_count": counts["wrong"],
        "repeated_target_count": counts["repeated"], "stagnation_count": counts["stagnation"],
        "denominator": denominator, "accuracy": safe_ratio(counts["reasonable"], denominator),
        "terminal_completion_count": counts["terminal"], "no_remaining_targets_count": sum(
            x["outcome"] == "no_remaining_targets" for x in transitions),
        "other_or_unknown_target_count": counts["unknown"],
        "unevaluable_completion_count": counts["unknown"], "transitions": transitions,
    }
