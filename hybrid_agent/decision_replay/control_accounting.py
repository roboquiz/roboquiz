"""Separate physical controls from stale terminal client observations."""

from pathlib import Path

from .common import read, references, require, verify


def apply_source_preservation_gap(stage, result):
    marker = Path(stage) / "source_preservation_gap.json"
    if not marker.exists():
        return result
    correction = read(marker)
    for ref in references(correction):
        verify(ref)
    require(correction["strict_comparison_eligible"] is False, "Not a source preservation exclusion")
    require(correction["request"]["sha256"] == result["request"]["sha256"], "Correction belongs to another request")
    result = dict(result, comparison_eligible=False, source_preservation_gap=str(marker))
    gaps = list(result.get("qualification_gaps", []))
    item = dict(code=correction["kind"], evidence=str(marker))
    if item not in gaps:
        gaps.append(item)
    result["qualification_gaps"] = gaps
    return result


def account_tail(tail, state, anchor_action, ledger):
    total = state["actions_executed"]
    if not tail:
        return dict(model_controls=total, tail_controls=0, basis="no scoring tail")
    require(
        state["clock"]["native_client_actions"][0] - anchor_action == total, "Physical and native action clocks differ"
    )
    client = sum(x["after"] - x["before"] for x in tail)
    if all("actual_before" in x and "actual_after" in x for x in tail):
        actual = sum(x["actual_after"] - x["actual_before"] for x in tail)
        require(tail[-1]["actual_after"] == total, "Tail physical endpoint differs")
        require(all(x["actual_after"] >= x["actual_before"] for x in tail), "Physical tail moves backward")
        require(
            all(a["actual_after"] == b["actual_before"] for a, b in zip(tail, tail[1:])), "Physical tail discontinuity"
        )
        basis = "actual simulator control counter at every scoring-tail boundary"
    else:
        debt = state["clock"]["native_client_actions"][0] - tail[-1]["after"]
        require(debt in (0, 1), "Unresolved native/client terminal counter discrepancy")
        actual = client + debt
        basis = "native client and physical counter agree"
        if debt:
            report = state["native_now"]["native_rule_report"]
            require(report["success"] or report["irreversible_failure"] is not None, "Stale nonterminal counter")
            require(
                len(tail) > 1
                and tail[-1]["after"] == tail[-1]["before"]
                and all(x["after"] == x["before"] + 1 for x in tail[:-1]),
                "Ambiguous terminal action attribution",
            )
            model = sum(x.get("env_steps") or 0 for x in ledger if x.get("stateful"))
            require(
                model == tail[0]["before"] - anchor_action and model + actual == total,
                "Policy ledger and physical terminal evidence disagree",
            )
            basis = "terminal client observation is one control stale; physical clock and prior policy ledger agree"
    require(0 <= actual <= total, "Invalid scoring tail")
    return dict(model_controls=total - actual, tail_controls=actual, client_tail_counter_delta=client, basis=basis)


def read_result(path):
    """Keep the signed historical result and apply a bound accounting erratum."""
    path = Path(path)
    result = apply_source_preservation_gap(path.parent, read(path))
    correction = path.with_name("control_accounting_correction.json")
    if not correction.exists():
        return result
    item = read(correction)
    require(Path(item["original_result"]["path"]).resolve() == path.resolve(), "Wrong correction target")
    verify(item["original_result"])
    require(
        item["outcomes_unchanged"] and item["executed_controls"] == result["executed_controls"],
        "Accounting correction changed execution/outcome",
    )
    accounting = item["accounting"]
    require(
        accounting["model_controls"] + accounting["tail_controls"] == result["executed_controls"],
        "Accounting correction changes actual horizon",
    )
    result.update(
        model_controls=accounting["model_controls"],
        scoring_tail_controls=accounting["tail_controls"],
        control_accounting=accounting,
        control_accounting_correction=str(correction),
    )
    return result
