"""No API: e²RUA harness overlays change only the prompt, and only when approved."""
import json

import pytest

from agentbench.e2rua import overlay as ov

BASE = (
    "Intro paragraph.\n\n# Shared goal execution agentbench.goal-motion.v1\nUse robodojo_act.\n\n\n"
    "# Gateway backend and tool boundary\nYou are m.\n\n"
    "# Early termination protocol\nCall robodojo_stop when control is insufficient.\n\n"
    "Common function protocol: one tool call per response.\nThis episode has a shared control budget."
)


def v2(**kw):
    value = dict(schema=ov.SCHEMA_V2, family="gpt-6-luna-xhigh", round=1,
                 general=["Plan the whole task before the first motion."], procedures=[],
                 task_notes={"build_tower": ["Stack from the largest block."]},
                 section_addenda={}, section_replacements={})
    value.update(kw)
    return value


def approve(value):
    digest = ov.sha256(ov.content(value))
    return dict(value, guard=dict(passed=True, content_sha256=digest),
                approval=dict(by="tester", mode="test", content_sha256=digest))


def test_append_only_keeps_base_prefix():
    prompt = ov.apply(v2(), BASE, "build_tower")
    assert prompt.startswith(BASE)
    assert "Evaluator guidance (e²RUA harness round 1)" in prompt
    assert "Stack from the largest block." in prompt
    assert "Stack from" not in ov.apply(v2(), BASE, "insert_key")


def test_section_replacement_and_addenda():
    value = v2(section_replacements={"Early termination protocol": "Stop only when the scene is irreversible."},
               section_addenda={"Shared goal execution agentbench.goal-motion.v1": ["Prefer few large reach moves."]})
    prompt = ov.apply(value, BASE, "insert_key")
    assert "Call robodojo_stop when control is insufficient." not in prompt
    assert "# Early termination protocol\nStop only when the scene is irreversible.\n\nCommon function protocol" in prompt
    assert "Use robodojo_act.\nPrefer few large reach moves.\n\n\n# Gateway backend" in prompt
    assert "Common function protocol: one tool call per response." in prompt


def test_validation_limits_and_sections():
    ov.validate(v2())
    with pytest.raises(ov.OverlayError, match="not_replaceable"):
        ov.validate(v2(section_replacements={"Gateway backend and tool boundary": "x"}))
    with pytest.raises(ov.OverlayError, match="not_extensible"):
        ov.validate(v2(section_addenda={"Budgets": ["x"]}))
    with pytest.raises(ov.OverlayError, match="item_invalid"):
        ov.validate(v2(general=["x" * 701]))
    with pytest.raises(ov.OverlayError, match="unknown_task"):
        ov.validate(v2(task_notes={"t": ["x"]}), tasks={"build_tower"})


def test_load_for_run_requires_guard_and_approval(tmp_path):
    path = tmp_path / "o.json"
    path.write_text(json.dumps(v2()))
    with pytest.raises(ov.OverlayError, match="guard"):
        ov.load_for_run(path)
    approved = approve(v2())
    path.write_text(json.dumps(approved))
    loaded = ov.load_for_run(path)
    assert loaded["content_sha256"] == ov.sha256(ov.content(approved)) and loaded["round"] == 1
    changed = dict(approved, general=["Different."])
    path.write_text(json.dumps(changed))
    with pytest.raises(ov.OverlayError):
        ov.load_for_run(path)


def test_v1_overlays_still_render():
    value = dict(schema=ov.SCHEMA, family="f", round=1, general=["g"], procedures=["p"], task_notes={})
    ov.validate(value)
    assert ov.apply(value, BASE, "t") == BASE + ov.render(value, "t")
    assert set(ov.content(value)) == set(ov.CONTENT_KEYS)
