"""Audit which branch forecast was actually presented to a later policy reply."""
import re
from pathlib import Path

from .common import file_ref, read, require, verify

CONDITIONS = {
    "archived": "lingbot-step50000-c3d5cd35dd25",
    "motus": "motus",
    "ctrl_world": "ctrl_world",
    "pelican_sim": "pelican_sim",
    "blank": "blank",
    "gt": "gt",
}
PANEL = re.compile(r"(?:^|_)(?:cam_head|cam_left_wrist|cam_right_wrist)_SYNTHETIC_(?:zoom_)?(f\d+)\.png$")


def branch_forecasts(execution):
    forecasts = {}
    for path in sorted((execution / "new_forecasts").glob("forecast_*/result.json")):
        row = read(path)
        identity = row["forecast_id"]
        require(identity not in forecasts, "Duplicate forecast identity")
        forecasts[identity] = (path, row)
    return forecasts


def presented_forecasts(messages):
    found = {}
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if part.get("type") != "image_ref":
                continue
            path = Path(part["image_ref"])
            match = PANEL.search(path.name)
            if match:
                found.setdefault(match[1], []).append(path)
    return found


def payload_forecasts(execution, outbox, forecasts=None):
    forecasts = branch_forecasts(execution) if forecasts is None else forecasts
    found = presented_forecasts(outbox["messages"])
    require(not (execution / "branch_forecast_engineering_gap.json").exists(),
            "Engineering failure in branch forecast")
    delivered = {}
    for identity, paths in found.items():
        require(identity in forecasts, f"Forecast {identity} has no native result")
        result_path, result = forecasts[identity]
        hashes = dict(zip(result["images"], result["panel_sha256"], strict=True))
        require(result["available"] and hashes and all(
            any(path.name.endswith("_" + name + ".png") for name in hashes) and path.is_file()
            for path in paths
        ), f"Forecast {identity} does not match native presentation")
        delivered[identity] = (result_path, result)
    return delivered


def matches_route(condition, result_path, result):
    if condition == "archived":
        return result.get("model_id") == CONDITIONS[condition]
    expected_model = {
        "blank": "decision-replay-blank",
        "gt": "decision-replay-gt",
        "motus": "motus-step40000-04b25e9306b6",
        "pelican_sim": "pelican-sim-212733d42402",
    }.get(condition)
    if expected_model and result.get("model_id") != expected_model:
        return False
    route = result_path.parent / "service" / "branch_route.json"
    if not route.is_file():
        return False
    proof = read(route)
    return (proof["condition"] == condition and proof["snapshot_hash"] == result["snapshot_hash"]
            and proof["plan_id"] == result["plan_id"] and proof["model_id"] == result["model_id"]
            and proof["passed"] is True)


def require_mailbox_route(condition, execution, outbox):
    for _, (path, result) in payload_forecasts(execution, outbox).items():
        require(matches_route(condition, path, result), "Branch forecast route requires compatible replay")
    gate = outbox.get("action_third_reply_gate")
    if gate and gate.get("granted"):
        ref = gate["forecast"]
        path = Path(verify(ref)["path"])
        require(matches_route(condition, path, read(path)), "Third-reply gate used an incompatible forecast")


def audit(execution, condition, reply_limit=None):
    execution = Path(execution)
    continuation = execution / "continuation_record.json"
    record = read(continuation) if continuation.is_file() else {}
    forecasts = branch_forecasts(execution)
    if any((path / "service/oracle_request/forecast_ready.initial_failure.json").exists()
           for path in (execution / "new_forecasts").glob("forecast_*")) and not forecasts:
        raise ValueError("Original GT branch continued after an engineering error")
    consumed, gates, pending = {}, {}, {}
    for path in sorted((execution / "continuation").glob("round_*/outbox.json")):
        outbox = read(path)
        round_index = outbox["next_round"]
        if reply_limit is not None and round_index > reply_limit:
            continue
        presented = payload_forecasts(execution, outbox, forecasts)
        inbox = path.with_name("inbox.json")
        if inbox.is_file():
            response = read(inbox)["response"]
            executed = record.get("responses", [])
            if not executed or (len(executed) >= round_index and executed[round_index - 1]["sha256"] == response["sha256"]):
                for identity, value in presented.items():
                    consumed.setdefault(identity, (round_index, *value))
        else:
            for identity, value in presented.items():
                pending.setdefault(identity, (round_index, *value))
    gate = record.get("action_third_reply_gate")
    if gate and gate["granted"] and (reply_limit is None or reply_limit >= 3):
        path = Path(verify(gate["forecast"])["path"])
        result = read(path)
        gates[result["forecast_id"]] = (3, path, result)
    def evidence(table):
        return [dict(forecast_id=k, round=v[0], result=file_ref(v[1]),
                     condition_matches=matches_route(condition, v[1], v[2]), model_id=v[2].get("model_id"))
                for k, v in sorted(table.items())]
    def side_effect_free(identity):
        gate = record.get("action_third_reply_gate") or {}
        if gate.get("action_attempted") is not True or gate.get("granted") is not False:
            return False
        tools_path = execution / "executed_tools.json"
        if not tools_path.is_file():
            return False
        events_path = execution / "new_forecasts/events.jsonl"
        if not events_path.is_file():
            return False
        import ast
        import json
        from .common import rows

        events = list(rows(events_path))
        candidates = [(i, e) for i, e in enumerate(events) if e.get("type") == "forecast" and e.get("forecast_id")==identity]
        if len(candidates)!=1:
            return False
        index, event = candidates[0]
        if any(e.get("type")=="actual_control" for e in events[index+1:]):
            return False
        image_name = f"SYNTHETIC_{identity}"
        tools = [t for t in read(tools_path) if t.get("name") == "python"
                 and image_name in json.dumps(t.get("result"))]
        if len(tools)!=1:
            return False
        tool = tools[0]
        try:
            tree = ast.parse(tool["arguments"]["code"])
        except (KeyError, SyntaxError, TypeError):
            return False
        for pos, node in enumerate(tree.body):
            if not isinstance(node, ast.With) or not any(
                isinstance(x.context_expr, ast.Call) and isinstance(x.context_expr.func, ast.Attribute)
                and x.context_expr.func.attr == "forecast" for x in node.items
            ):
                continue
            tail = tree.body[pos+1:]
            return all(isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
                       and isinstance(n.value.func, ast.Name) and n.value.func.id == "print" for n in tail)
        return False

    return dict(consumed=evidence(consumed), gates=evidence(gates), pending=evidence(pending),
                unused=[dict(forecast_id=k, result=file_ref(v[0]), available=v[1].get("available"),
                             model_id=v[1].get("model_id"),
                             condition_matches=matches_route(condition,v[0],v[1]),
                             no_action_or_round_effect=side_effect_free(k))
                        for k,v in sorted(forecasts.items())
                        if k not in consumed and k not in gates and k not in pending])
