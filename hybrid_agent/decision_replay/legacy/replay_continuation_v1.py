"""Bounded native observation rounds, with an external credential-free mailbox."""

import hashlib
import json
import os
from pathlib import Path
import symtable
import time


def unresolved_globals(code, unresolved, available):
    """Function parameters and comprehension locals are not historical globals."""
    try:
        table = symtable.symtable(code, "<replay_cell>", "exec")
    except SyntaxError:
        return set()  # Native toolkit returns the actual syntax error to the model.
    assigned = {s.get_name() for s in table.get_symbols() if s.is_assigned() or s.is_imported()}
    referenced = set()

    def visit(scope):
        for symbol in scope.get_symbols():
            if symbol.is_referenced() and symbol.is_global():
                referenced.add(symbol.get_name())
        for child in scope.get_children():
            visit(child)

    visit(table)
    return (referenced - assigned - set(available)) & set(unresolved)


def atomic(path, value):
    path = Path(path)
    assert not path.exists(), path
    temporary = path.with_suffix(".writing")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    temporary.rename(path)


def execute_rounds(toolkit, proof, response_path, out, image_max_side):
    from pyrualean.openai_runtime import IMAGE_NOTE, _resize_png, _tool_result_text, _Transcript

    out = Path(out)
    enabled = os.environ.get("PYRUALEAN_REPLAY_CONTINUATION") == "1"
    transcript = _Transcript(out / "continuation_transcript")
    records, responses = [], []
    response_path = Path(response_path)
    waiting_deadline = time.monotonic() + 1500
    reason = "first_response_only"
    for round_index in range(1, 5 if enabled else 2):
        response = json.loads(response_path.read_text())
        assert response["status"] == 200
        responses.append({"path": str(response_path), "sha256": hashlib.sha256(response_path.read_bytes()).hexdigest()})
        message = response["response"]["choices"][0]["message"]
        calls = message.get("tool_calls") or []
        assistant = {"role": "assistant", "content": message.get("content") or ""}
        if calls:
            assistant["tool_calls"] = calls
        transcript.add(assistant)
        pending_images, image_sources = [], []
        for call in calls:
            func = call["function"]
            args = json.loads(func["arguments"])
            if func["name"] == "python":
                missing = unresolved_globals(args["code"], proof["unresolved_bindings"], toolkit._globals)
                if missing:
                    raise ValueError("unresolved original Python bindings: " + repr(sorted(missing)))
            result = toolkit.execute_tool(func["name"], args)
            records.append(
                dict(round=round_index, call_id=call["id"], name=func["name"], arguments=args, result=result.result)
            )
            (out / "executed_tools.json").write_text(json.dumps(records, indent=2, default=str))
            transcript.add({"role": "tool", "tool_call_id": call["id"], "content": _tool_result_text(result)})
            names, call_images = result.result.get("images") or [], []
            for position, data in enumerate(result.images):
                label = names[position] if position < len(names) else f"image_{position}"
                png, _ = _resize_png(data, image_max_side)
                call_images.append((label if label.endswith(".png") else label + ".png", png))
            if call_images:
                image_sources.append(f"{call['id']} ({', '.join(name for name, _ in call_images)})")
                pending_images.extend(call_images)
            if "call budget exhausted" in str(result.result.get("error", "")):
                raise RuntimeError("Restored policy budget rejected a replay response")
        if pending_images:
            transcript.add(
                {"role": "user", "content": IMAGE_NOTE.format(sources="; ".join(image_sources))}, pending_images
            )
        state = json.loads((out / "agent_state.json").read_text())
        reason = (
            "first_action_bearing_response"
            if state["actions_executed"] > 0
            else "model_finish"
            if toolkit.finish is not None
            else "no_tool_calls"
            if not calls
            else "round_budget_exhausted"
            if round_index == 4
            else "observation_continuation"
        )
        if not enabled or reason != "observation_continuation":
            break
        mailbox = out / "continuation" / f"round_{round_index + 1:02d}"
        mailbox.mkdir(parents=True, exist_ok=False)
        atomic(
            mailbox / "outbox.json",
            {
                "next_round": round_index + 1,
                "messages": transcript.recorded,
                "responses": responses,
                "actions_executed": state["actions_executed"],
                "python_cell_index": toolkit._cell_index,
                "persistent_native_toolkit": True,
            },
        )
        while not (mailbox / "inbox.json").exists():
            if time.monotonic() > waiting_deadline:
                raise TimeoutError("Bounded observation continuation controller did not reply")
            time.sleep(1)
        inbox = json.loads((mailbox / "inbox.json").read_text())
        response_path = Path(inbox["response"]["path"])
        assert hashlib.sha256(response_path.read_bytes()).hexdigest() == inbox["response"]["sha256"]
    atomic(
        out / "continuation_record.json",
        {
            "enabled": enabled,
            "rounds": len(responses),
            "responses": responses,
            "stop_reason": reason,
            "messages": transcript.recorded,
            "image_max_side": image_max_side,
            "native_message_serializer": True,
        },
    )
    return records, reason, len(responses)
