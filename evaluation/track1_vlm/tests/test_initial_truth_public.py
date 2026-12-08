"""The real outer compiler must respect each dimension's candidate input boundary."""

from types import SimpleNamespace

import pytest

from agentbench.contracts import InitialSnapshot
from agentbench.providers import messages_for
from agentbench.storage import file_sha


@pytest.mark.parametrize("dimension", ["A", "B", "C"])
def test_compiler_output_can_be_rendered_without_extra_instruction_leak(
    tmp_path, monkeypatch, dimension
):
    import agentbench.initial_truth as compiler
    import agentbench.initial_task_rules as rules

    images = []
    for view in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
        path = tmp_path / f"{view}.png"
        path.write_bytes(b"current public image")
        images.append(dict(view=view, path=path.name, sha256=file_sha(path)))
    snapshot = InitialSnapshot(
        "episode",
        "t",
        1,
        tmp_path,
        dict(images=images, instruction="Private to the B and C input tracks."),
        {},
        {},
    )
    scene = SimpleNamespace(
        queried_traits=set(),
        queried_capabilities=set(),
        source_proof=dict(snapshot_sha256="a" * 64),
    )
    monkeypatch.setattr(compiler, "SceneFacts", lambda *_: scene)
    monkeypatch.setattr(compiler, "compiler_bindings", lambda *_: {})
    monkeypatch.setattr(
        compiler,
        "qualify_initial_item",
        lambda *_, **__: dict(eligibility=dict(status="eligible", reason=""), proof={}),
    )

    def generate(_scene, item, question):
        assert ("public_instruction_en" in question) == (dimension != "A")
        return dict(reference=dict(value=2), requirements={})

    monkeypatch.setattr(compiler, "compile_perception_reference", generate)
    monkeypatch.setattr(rules, "compile_task_reference", generate)
    item = dict(
        task_name="t",
        layout_id=1,
        instance_id="t/1/count",
        question_id="count",
        dimension=dimension,
        scoring_type="scalar_exact",
        aggregation_group=dimension + "1",
        input_kind=(
            "images_only" if dimension == "A" else "images_and_public_instruction"
        ),
        question_en="How many objects are there?",
    )
    # A stale input pack must not be able to inject an instruction into A either.
    public = dict(item, public_instruction_en="stale pack instruction")
    questions, _, _ = compiler.compile_initial_snapshot(
        snapshot, [item], {item["instance_id"]: public}, []
    )
    rendered = messages_for(questions[0], tmp_path)
    assert ("public_instruction_en" in questions[0]) == (dimension != "A")
    assert (snapshot.public["instruction"] in str(rendered)) == (dimension != "A")
    assert "stale pack instruction" not in str(rendered)
    assert (
        sum(
            part["type"] == "image_url"
            for message in rendered
            for part in message["content"]
            if isinstance(part, dict)
        )
        == 3
    )
