import json

from agentbench.grading import StructuredABCGrader
from agentbench.models import Completion, ModelUnavailable
from agentbench.vqa import ask_initial_vqa, parse_answer, summarize_answers
from test_providers import public_question


class FakeClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []

    def complete(self, messages, **kwargs):
        self.requests.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def completion(content, *, tool_calls=None, finish="stop"):
    message = dict(role="assistant", content=content)
    if tool_calls:
        message["tool_calls"] = tool_calls
    return Completion(
        message=message,
        finish_reason=finish,
        usage=dict(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        response_model="m",
        request_sha256="x",
        attempts=[dict(attempt=0, category="ok", seconds=0.1)],
    )


def test_parse_answer_cleanup_rules():
    assert (
        parse_answer(completion('<think>hm</think>{"color":"red"}'))["answer_text"]
        == '{"color":"red"}'
    )
    unclosed = parse_answer(completion("<think>still thinking"))
    assert (
        unclosed["answer_text"] == ""
        and unclosed["protocol_violation"] == "unclosed_reasoning"
    )
    tool = parse_answer(completion(None, tool_calls=[dict(function=dict(name="x"))]))
    assert tool["protocol_violation"] == "unexpected_tool_call"
    text_tool = parse_answer(completion('{"tool_calls": []}'))
    assert text_tool["protocol_violation"] == "unexpected_text_tool_call"
    empty = parse_answer(completion(None, finish="length"))
    assert empty["status"] == "normal" and empty["answer_text"] == ""
    assert empty["finish_reason"] == "length"


def make_items(question, statuses):
    items = []
    questions = []
    for index, status in enumerate(statuses):
        q = dict(question, instance_id=f"t/1/q{index}", question_id=f"q{index}")
        questions.append(q)
        items.append(
            dict(
                instance_id=q["instance_id"],
                question_id=q["question_id"],
                task_name="t",
                layout_id=1,
                dimension="A",
                aggregation_group="A1",
                scoring_type="scalar_exact",
                eligibility=dict(status=status, reason=f"{status} fixture"),
            )
        )
    return questions, items


def test_ask_initial_vqa_skips_ineligible_and_records_missing(tmp_path):
    question = public_question(tmp_path)
    questions, items = make_items(question, ["eligible", "ineligible", "eligible"])
    client = FakeClient(
        [
            completion('{"color":"red"}'),
            ModelUnavailable("http_502", [dict(attempt=0, category="http_502")]),
        ]
    )
    beats = []
    predictions = ask_initial_vqa(
        client,
        questions,
        items,
        tmp_path,
        tmp_path / "initial",
        model="vendor/m",
        heartbeat=lambda: beats.append(1),
    )
    assert [p["status"] for p in predictions] == [
        "normal",
        "ineligible",
        "infrastructure_missing",
    ]
    assert len(client.requests) == 2 and len(beats) == 2
    assert predictions[2]["reason"] == "http_502"
    saved = json.loads((tmp_path / "initial/predictions.json").read_text())
    assert len(saved["predictions"]) == 3
    assert len(list((tmp_path / "initial/answers").glob("*.json"))) == 3
    summary = summarize_answers(predictions)
    assert summary["asked"] == 2 and summary["status_counts"]["ineligible"] == 1

    graded = StructuredABCGrader().grade(
        items[1:], predictions[1:], tmp_path / "grading"
    )
    assert [g["status"] for g in graded] == ["ineligible", "infrastructure_missing"]
    assert all(g.get("score") is None for g in graded)


def test_message_contains_three_views_and_contract(tmp_path):
    question = public_question(tmp_path)
    questions, items = make_items(question, ["eligible"])
    client = FakeClient([completion("{}")])
    ask_initial_vqa(client, questions, items, tmp_path, tmp_path / "out")
    system, user = client.requests[0]
    assert system["role"] == "system" and "JSON object" in system["content"]
    images = [part for part in user["content"] if part["type"] == "image_url"]
    assert len(images) == 3
