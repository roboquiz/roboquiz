"""Bind surviving historical Forecast objects to their exact archived calls."""

import ast
import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np


def reference(path):
    path = Path(path)
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(), bytes=path.stat().st_size)


def verify(ref):
    actual = reference(ref["path"])
    assert actual["sha256"] == ref["sha256"], "Historical forecast artifact changed"
    if "bytes" in ref:
        assert actual["bytes"] == ref["bytes"]


def python_code(call, messages):
    """Distinguish archived native empty cells from rejected malformed payloads."""
    raw = call["function"]["arguments"]
    def native_empty_cell():
        reply = source_tool_reply(call["id"], messages)
        assert reply is not None and type(reply.get("cell")) is int and reply == {
            "cell": reply["cell"], "stdout": "", "stderr": "", "elapsed_s": 0.0,
        }, "Empty Python arguments lack the exact native empty-cell receipt"
        return ""

    if raw == "":
        return native_empty_cell()
    try:
        arguments = json.loads(raw)
    except json.JSONDecodeError as error:
        replies = [m for m in messages if m.get("role") == "tool" and m.get("tool_call_id") == call["id"]]
        assert len(replies) == 1, "No unique archived rejection for malformed Python arguments"
        rejection = json.loads(replies[0]["content"])
        assert rejection == {"error": "tool arguments are not valid JSON: " + str(error)}, (
            "Malformed Python payload does not match its archived pre-execution rejection"
        )
        return None
    if isinstance(arguments, dict) and "code" not in arguments:
        # The archived native Python dispatcher reads input_dict.get("code", "").
        # A differently named field therefore runs the empty cell, as the receipt verifies.
        return native_empty_cell()
    assert isinstance(arguments, dict) and isinstance(arguments.get("code"), str), "Unsupported historical Python payload"
    return arguments["code"]


def source_tool_reply(call_id, messages):
    replies = [m for m in messages if m.get("role") == "tool" and m.get("tool_call_id") == call_id]
    if len(replies) != 1:
        return None
    try:
        reply = json.loads(replies[0]["content"])
    except (ValueError, TypeError, KeyError):
        return None
    return reply if isinstance(reply, dict) else None


def parse_source_code(code, call_id, messages):
    """Accept a syntactic rejection only with the original native cell's matching error."""
    try:
        return ast.parse(code)
    except SyntaxError:
        reply = source_tool_reply(call_id, messages)
        if reply is None or type(reply.get("cell")) is not int:
            raise
        try:
            ast.parse(code, filename=f"<cell {reply['cell']}>")
        except SyntaxError as native:
            if reply.get("exception") == f"SyntaxError: {native}" and "stdout" not in reply:
                return None
            raise


def declarations(messages):
    result = []
    for message in messages:
        for call in message.get("tool_calls", []):
            if call["function"]["name"] != "python":
                continue
            code = python_code(call, messages)
            if code is None:
                continue
            tree = parse_source_code(code, call["id"], messages)
            if tree is None:
                continue
            for statement in tree.body:
                # A module-scope conditional may contain the executed forecast.
                # Local function/class declarations are excluded from this binding.
                nodes = [statement]
                if isinstance(statement, ast.If):
                    nodes = sorted(
                        (n for n in statement.body if isinstance(n, ast.With)),
                        key=lambda n: n.lineno,
                    )
                    nodes += [n for n in statement.orelse if isinstance(n, ast.With)]
                for node in nodes:
                    if not isinstance(node, ast.With):
                        continue
                    for item in node.items:
                        expr = item.context_expr
                        if not (
                            isinstance(expr, ast.Call)
                            and isinstance(expr.func, ast.Attribute)
                            and expr.func.attr == "forecast"
                        ):
                            continue
                        assert isinstance(expr.func.value, ast.Name) and expr.func.value.id == "robo"
                        assert item.optional_vars is None or isinstance(item.optional_vars, ast.Name), (
                            "Unsupported forecast assignment"
                        )
                        declaration = dict(
                            call_id=call["id"],
                            line=node.lineno,
                            name=item.optional_vars.id if item.optional_vars is not None else None,
                        )
                        if node is not statement:
                            declaration["host_line"] = statement.lineno
                            name = declaration["name"]
                            assert not any(
                                isinstance(x, ast.Name)
                                and isinstance(x.ctx, ast.Store | ast.Del)
                                and x.id == name
                                and x.lineno > node.end_lineno
                                for x in ast.walk(statement)
                            ), "Nested forecast is overwritten in the same source statement"
                        result.append(declaration)
    return result


def freeze(case, release):
    """CPU preparation before any new response; only mixed surviving names need this extension."""
    from pyrualean_full.decision_replay.common import load_case

    consumer = case.get("successful_consumer") or case["consumer"]
    verify(consumer["request"])
    messages = json.loads(Path(consumer["request"]["path"]).read_text())["request"]["messages"]
    declared = declarations(messages)
    events_path = Path(case["directory"]).parent / "events.jsonl"
    events = [json.loads(line) for line in events_path.read_text().splitlines()]
    last = int(case["forecast_id"][1:])
    events = [x for x in events if x["type"] == "forecast" and int(x["forecast_id"][1:]) <= last]
    assert [x["forecast_id"] for x in events] == [f"f{i:03d}" for i in range(1, last + 1)], (
        "Nonsequential recorded forecast history"
    )
    by_call = {}
    for item in declared:
        by_call.setdefault(item["call_id"], []).append(item)
    by_event = {}
    for event in events:
        by_event.setdefault(event["policy_cell"]["call_id"], []).append(event)
    assert all(len(by_call.get(k, [])) == len(v) for k, v in by_event.items()), (
        "Cannot bind executed forecasts to source declarations"
    )
    executed = [item for item in declared if item["call_id"] in by_event]
    if (
        executed == declared
        and declared
        and all(item["name"] is not None and "host_line" not in item for item in declared)
        and len({item["name"] for item in declared}) == 1
        and all(event["available"] for event in events)
    ):
        return None
    declared = executed
    responses = {m["tool_call_id"]: json.loads(m["content"]) for m in messages if m.get("role") == "tool"}
    bindings, refs = [], [reference(events_path), consumer["request"]]
    used_per_cell = {}
    for ordinal, declaration in enumerate(declared, 1):
        fid = f"f{ordinal:03d}"
        matches = [x for x in events if x.get("policy_cell", {}).get("call_id") == declaration["call_id"]]
        offset = used_per_cell.get(declaration["call_id"], 0)
        assert offset < len(matches), "No recorded event for source forecast declaration"
        event = matches[offset]
        used_per_cell[declaration["call_id"]] = offset + 1
        assert event["forecast_id"] == fid, "Forecast declaration order differs from execution"
        if not event["available"]:
            assert fid != case["forecast_id"], "The intervention forecast must have actually rendered"
            folder = Path(event["directory"])
            request, failure = reference(folder / "request.json"), reference(folder / "failure.json")
            report = event["report"]
            assert report["available"] is False and report["error"] == event["error"]
            assert report["images"] == report["timestamps_s"] == [] and event["images"] == []
            assert json.loads(Path(failure["path"]).read_text())["error"] == report["error"]
            assert json.loads(Path(request["path"]).read_text())["forecast_id"] == fid
            assert isinstance(responses[declaration["call_id"]].get("cell"), int)
            bindings.append(dict(**declaration, forecast_id=fid, target=False, available=False,
                                 report=report, request=request, failure=failure))
            refs.extend([request, failure])
            continue
        prior_id = case["case_id"].rsplit("__", 1)[0] + "__" + fid
        prior, case_ref, release_ref = load_case(release, prior_id)
        archived = prior["source_call"]
        folder = Path(archived["directory"])
        assert str(folder) == event["directory"]
        result_ref = archived["files"]["result.json"]
        verify(result_ref)
        result = json.loads(Path(result_ref["path"]).read_text())
        assert result["forecast_id"] == fid and result["plan_id"] == event["plan_id"]
        assert all(result[key] == value for key, value in event["report"].items())
        tool = responses[declaration["call_id"]]
        assert set(result["images"]) <= set(tool.get("images", [])), (
            "Forecast images were not returned by this source cell"
        )
        prediction = reference(folder / result["prediction"]["path"])
        assert prediction["sha256"] == result["prediction"]["sha256"]
        time_ref = reference(folder / result["time"]["path"])
        times = np.load(time_ref["path"], allow_pickle=False)["physical_time"]
        shape = result["prediction"]["shape"]
        assert len(times) == shape[0]
        expected = np.arange(len(times)) * result["frame_stride"] / result["native_fps"]
        assert np.allclose(times, expected, rtol=0, atol=1e-12), (
            "Archived full frame clock differs from native contract"
        )
        assert all(np.any(np.abs(times - t) < 1e-12) for t in result["timestamps_s"])
        target = fid == case["forecast_id"]
        if target:
            assert str(folder) == case["directory"]
            assert result_ref["sha256"] == case["files"]["result.json"]["sha256"]
        binding = dict(
            **declaration,
            forecast_id=fid,
            target=target,
            result=result_ref,
            prediction=prediction,
            time=time_ref,
            frozen_case=case_ref,
            frozen_release=release_ref,
        )
        bindings.append(binding)
        refs.extend([case_ref, release_ref, result_ref, prediction, time_ref])
    for call_id, used in used_per_cell.items():
        assert used == sum(x.get("policy_cell", {}).get("call_id") == call_id for x in events)
    return dict(
        version=1,
        bindings=bindings,
        references=list({x["path"]: x for x in refs}.values()),
        intervention_forecast=case["forecast_id"],
        other_forecasts="exact archived frames, never regenerated",
    )


def restore(binding, condition_frames):
    from pyrualean_forecast.native_forecast import Forecast, ForecastCall, ForecastRequest

    unavailable = binding.get("available") is False
    if unavailable:
        assert not binding["target"], "Missing intervention frames"
        for name in ("request", "failure"):
            verify(binding[name])
        result = binding["report"]
        assert result["available"] is False and not result["images"] and not result["timestamps_s"]
        assert json.loads(Path(binding["failure"]["path"]).read_text())["error"] == result["error"]
    else:
        for name in ("result", "prediction", "time", "frozen_case", "frozen_release"):
            verify(binding[name])
        result = json.loads(Path(binding["result"]["path"]).read_text())
    attrs = {field.name: result[field.name] for field in dataclasses.fields(Forecast)}
    attrs["calls"] = tuple(ForecastCall(**x) for x in attrs["calls"])
    attrs["timestamps_s"], attrs["images"] = tuple(attrs["timestamps_s"]), tuple(attrs["images"])
    obj = ForecastRequest.__new__(ForecastRequest)
    obj.result = Forecast(**attrs)
    if unavailable:
        obj._frames = None
    elif binding["target"]:
        obj._frames = dict(np.load(condition_frames, allow_pickle=False))
    else:
        canvas = np.load(binding["prediction"]["path"], allow_pickle=False)
        assert list(canvas.shape) == result["prediction"]["shape"] and canvas.dtype == np.uint8
        times = np.load(binding["time"]["path"], allow_pickle=False)["physical_time"]
        obj._frames = dict(
            timestamps_s=times,
            cam_head=canvas[:, :256],
            cam_left_wrist=canvas[:, 256:, :160],
            cam_right_wrist=canvas[:, 256:, 160:],
        )
    return obj
