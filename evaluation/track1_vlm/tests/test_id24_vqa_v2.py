import json

import pytest

from agentbench.id24 import vqa_v2 as v2


def make(kind, options, reference, multiset=False):
    spec = {"kind": kind, "multiset": multiset}
    public = {"answer_schema": v2._schema(spec, options)}
    private = {"instance_id": "c/q", "question_id": "q", "kind": kind, "multiset": multiset,
               "reference": reference, "eligibility": {"status": "eligible"}}
    return public, private


def score(public, private, answer):
    return v2.grade(public, private, {"status": "normal", "answer_text": answer})


def test_choice_is_exact_and_format_is_strict():
    public, private = make("choice", ["left gripper", "right gripper"], "left gripper")
    assert score(public, private, '{"answer":"left gripper"}')["score"] == 1
    assert score(public, private, '{"answer":"right gripper"}')["score"] == 0
    for bad in ('```json\n{"answer":"left gripper"}\n```', '{"answer":"the left gripper"}',
                '{"answer":"left gripper","why":"x"}', '{"answer":"left gripper"} because', '',
                '{"answer":"left gripper","answer":"left gripper"}'):
        graded = score(public, private, bad)
        assert graded["score"] == 0 and graded["format_compliant"] is False, bad


def test_multi_select_f1_and_multiset():
    public, private = make("multi", ["bowl", "speaker", "cup", "mug"], ["bowl", "speaker"])
    assert score(public, private, '{"answer":["speaker","bowl"]}')["score"] == 1
    assert score(public, private, '{"answer":["bowl","cup"]}')["score"] == pytest.approx(0.5)
    assert score(public, private, '{"answer":["bowl","bowl"]}')["format_compliant"] is False  # set: no duplicates
    public, private = make("multi", ["mug", "block", "bottle"], ["mug", "block", "block"], multiset=True)
    assert score(public, private, '{"answer":["block","mug","block"]}')["score"] == 1
    assert score(public, private, '{"answer":["mug","block"]}')["score"] == pytest.approx(0.8)


def test_ordered_fields_integer_and_number():
    public, private = make("ordered", ["red", "green", "blue"], ["green", "red", "blue"])
    assert score(public, private, '{"answer":["green","red","blue"]}')["score"] == 1
    assert score(public, private, '{"answer":["green","blue","red"]}')["score"] == pytest.approx(1 / 3)
    assert score(public, private, '{"answer":["green","red"]}')["score"] == pytest.approx(2 / 3)
    public, private = make("ordered", "digit", [1, 9])
    assert score(public, private, '{"answer":[1,9]}')["score"] == 1
    assert score(public, private, '{"answer":["1","9"]}')["format_compliant"] is False
    fields = {"source": ("a", "b"), "receiver": ("a", "b"), "count": "integer"}
    public, private = make("fields", fields, {"source": "a", "receiver": "b", "count": 3})
    assert score(public, private, '{"answer":{"source":"a","receiver":"b","count":3}}')["score"] == 1
    assert score(public, private, '{"answer":{"source":"a","receiver":"a","count":3}}')["score"] == pytest.approx(2 / 3)
    assert score(public, private, '{"answer":{"source":"a","receiver":"b"}}')["format_compliant"] is False
    public, private = make("integer", None, 14)
    assert score(public, private, '{"answer":14}')["score"] == 1
    assert score(public, private, '{"answer":14.0}')["format_compliant"] is False
    public, private = make("number", None, 20.0)
    assert score(public, private, '{"answer":20}')["score"] == 1
    assert score(public, private, '{"answer":25}')["score"] == pytest.approx(0.5)  # 25% error passes theta<=0.70
    assert score(public, private, '{"answer":45}')["score"] == 0
    assert score(public, private, '{"answer":true}')["format_compliant"] is False


def test_missing_and_ineligible_are_not_scored_as_model_errors():
    public, private = make("choice", ["yes", "no"], "no")
    assert v2.grade(public, private, None)["status"] == "pending"
    assert v2.grade(public, private, {"status": "infrastructure_missing"})["status"] == "infrastructure_missing"
    private["eligibility"] = {"status": "ineligible"}
    assert v2.grade(public, private, {"status": "normal", "answer_text": '{"answer":"no"}'})["score"] is None


def test_palette_never_offers_a_confusable_color():
    for reference in ("red", "pink", "peach", "cream", "turquoise", "blue-green", "brown"):
        options = v2.palette_options(reference, "case", "q")
        ref = v2.COLOR_ALIASES.get(reference, reference)
        assert ref in options and len(options) == 4
        assert not set(options) & (v2.CONFUSABLE.get(ref, set()) - {ref})
        assert v2.palette_options(reference, "case", "q") == options  # reproducible


def test_every_converted_template_has_a_closed_answer_space():
    for qid, spec in v2.CONVERTED.items():
        assert spec["kind"] in {"choice", "multi", "ordered", "fields", "integer"}, qid
    for qid, spec in v2.NEW.items():
        assert spec["group"] in {"A4", "C1"} and spec["kind"] in {"choice", "integer", "number"}, qid
