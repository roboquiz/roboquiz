"""Ask each initial VQA question once and keep the first answer.

Messages come from ``providers.messages_for`` (the frozen public question and
answer contract). Answer cleanup follows the previous gateway rules: complete
``<think>`` blocks are removed; an unclosed reasoning block, a tool call or a
textual tool call becomes an empty answer with a recorded protocol violation,
which the deterministic grader scores as zero. A call that still fails after
the client's retries is ``infrastructure_missing`` and scores null.
"""

from __future__ import annotations

import re
from pathlib import Path

from ..calls import completion_with_heartbeat
from ..models import ModelUnavailable
from ..providers import messages_for
from ..storage import fingerprint, write_new

THINK = re.compile(r"<think\b[^>]*>.*?</think\s*>", re.S | re.I)
UNCLOSED_THINK = re.compile(r"(?i)</?think\b")
TEXT_TOOL_CALL = re.compile(
    r'(?i)</?(?:tool_call|function_call)\b|"(?:tool_calls|function_call)"\s*:'
)
IMAGE_DATA = re.compile(r"(?i)data:image/")


def parse_answer(completion) -> dict:
    message = completion.message
    content = message.get("content")
    violation = None
    if message.get("tool_calls"):
        content, violation = "", "unexpected_tool_call"
    elif not isinstance(content, str):
        content = ""
    content = THINK.sub("", content).strip()
    if UNCLOSED_THINK.search(content):
        content, violation = "", "unclosed_reasoning"
    elif TEXT_TOOL_CALL.search(content):
        content, violation = "", "unexpected_text_tool_call"
    elif IMAGE_DATA.search(content):
        content, violation = "", "image_data_in_answer"
    row = dict(
        status="normal",
        answer_text=content,
        response_model=completion.response_model,
        finish_reason=completion.finish_reason,
        usage=completion.usage,
        attempts=completion.attempts,
    )
    if violation is not None:
        row["protocol_violation"] = violation
    return row


def ask_question(client, question: dict, public_root: Path, heartbeat=None) -> dict:
    messages = messages_for(question, Path(public_root))
    try:
        completion = completion_with_heartbeat(
            lambda: client.complete(messages), heartbeat=heartbeat
        )
    except ModelUnavailable as error:
        return dict(
            status="infrastructure_missing",
            reason=error.category,
            attempts=error.attempts,
        )
    return parse_answer(completion)


def ask_initial_vqa(
    client, questions, items, public_root, out_dir, *, model=None, heartbeat=None
) -> list[dict]:
    """Ask every eligible question; write one answer file per question."""
    by_instance = {item["instance_id"]: item for item in items}
    if len(by_instance) != len(items) or {q["instance_id"] for q in questions} != set(
        by_instance
    ):
        raise ValueError("Questions and truth items cover different instances")
    out_dir = Path(out_dir)
    predictions = []
    for question in questions:
        item = by_instance[question["instance_id"]]
        eligibility = item.get("eligibility", {})
        if eligibility.get("status") != "eligible":
            row = dict(
                status=eligibility.get("status", "ineligible"),
                answer_text=None,
                reason=eligibility.get("reason"),
            )
        else:
            row = ask_question(client, question, public_root, heartbeat=heartbeat)
            if heartbeat is not None:
                heartbeat()  # cached metadata only; no physics advance
        row.update(
            instance_id=question["instance_id"],
            question_id=question.get("question_id"),
            dimension=question.get("dimension"),
            model=model,
            native_step_id=0,
            public_input_sha256=fingerprint(question),
        )
        write_new(
            out_dir / "answers" / f"{fingerprint(question['instance_id'])}.json", row
        )
        predictions.append(row)
    write_new(out_dir / "predictions.json", dict(predictions=predictions))
    return predictions


def summarize_answers(predictions) -> dict:
    counts = {}
    for row in predictions:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    violations = sum(1 for row in predictions if row.get("protocol_violation"))
    asked = sum(
        1
        for row in predictions
        if row["status"] in ("normal", "infrastructure_missing")
    )
    return dict(
        questions=len(predictions),
        asked=asked,
        status_counts=counts,
        protocol_violations=violations,
    )
