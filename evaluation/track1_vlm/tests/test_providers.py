import copy
import base64
import json
import os
from pathlib import Path
import pytest
from agentbench.providers import (
    MiniMaxVQA,
    PUBLIC_SPATIAL_REFERENTS,
    messages_for,
)
from agentbench.storage import file_sha
from agentbench.structured_protocol import (
    VERSION,
    RUNTIME_VERSION,
    export_public_question,
    export_runtime_question,
)


def public_question(tmp_path):
    images = []
    for view in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
        path = tmp_path / f"{view}.png"
        path.write_bytes(b"reviewed public image")
        images.append(dict(view=view, path=path.name, sha256=file_sha(path)))
    return dict(
        instance_id="t/1/color",
        task_name="t",
        layout_id=1,
        question_id="color",
        dimension="A",
        input_kind="images_only",
        question_en="What color is the block?",
        images=images,
        template_id="A_COLOR_COMMON",
        parameters={"objects": "blocks"},
        answer_schema_id="color.v1",
        answer_protocol="structured-vqa.v1",
        answer_schema={
            "type": "object",
            "properties": {"color": {"type": "string"}},
            "required": ["color"],
        },
        response_contract={
            "format": "JSON object only",
            "public_actions": ["pick", "place"],
        },
    )


def spatial_question(
    tmp_path, template_id="A_RELATIVE_POSITION", referent="the dustpan"
):
    source = public_question(tmp_path)
    for key in (
        "template_id",
        "parameters",
        "answer_schema_id",
        "answer_protocol",
        "answer_schema",
        "response_contract",
    ):
        source.pop(key)
    if template_id == "B_FINAL_RELATION":
        source.update(
            dimension="B",
            input_kind="images_and_public_instruction",
            public_instruction_en="Complete the supplied task.",
        )
    return export_public_question(
        dict(
            family_id=template_id,
            question_en="What is the spatial relation to the supplied reference object?",
            public_params={"subjects": "blocks", "reference": referent},
        ),
        source,
        "enum_exact",
    )


@pytest.fixture(scope="module")
def frozen_public_fixture():
    artifacts = Path(__file__).resolve().parents[3]
    manifest_path = Path(
        os.environ.get(
            "AGENTBENCH_FROZEN_PUBLIC_MANIFEST",
            artifacts
            / "agentbench-standardized-20261013/reference-pack-v2.0.0-build04/inputs.json",
        )
    )
    public_root = Path(
        os.environ.get(
            "AGENTBENCH_FROZEN_IMAGE_ROOT",
            artifacts / "vqa-formal-20261012/release-v1.0.9-source-guards/public",
        )
    )
    if not manifest_path.is_file() or not public_root.is_dir():
        pytest.skip("External frozen public manifest and original image fixture absent")
    return json.loads(manifest_path.read_text()), public_root


def test_minimax_compatibility_provider_uses_shared_gateway_parser_without_retry(
    tmp_path,
):
    provider = MiniMaxVQA(
        dict(
            endpoint="https://api.minimax.cn/v1/chat/completions",
            model="MiniMax-M3.1-Flash-Preview",
            key_env="MINIMAX_API_KEY",
            account_lock=str(tmp_path / "lock"),
            retry_count=0,
        ),
        "private-key",
    )
    assert provider.provider.transport is provider.transport
    assert provider.config["retry_count"] == 0
    assert provider.account_lock == tmp_path / "lock"


def test_provider_owned_builder_sends_full_contract_and_three_original_views(tmp_path):
    question = public_question(tmp_path)
    before = copy.deepcopy(question)
    messages = messages_for(question, tmp_path)
    text = messages[1]["content"][0]["text"]
    assert "Return only one JSON object" in messages[0]["content"]
    for field in (
        "answer_protocol",
        "answer_schema",
        "response_contract",
        "parameters",
    ):
        assert f'"{field}"' in text
    assert "pick" in text and "place" in text
    assert sum(row["type"] == "image_url" for row in messages[1]["content"]) == 3
    assert question == before


def test_final_public_export_version_and_hash_are_actually_sent(tmp_path):
    from agentbench.structured_protocol import export_public_question

    source = public_question(tmp_path)
    for key in (
        "template_id",
        "parameters",
        "answer_schema_id",
        "answer_protocol",
        "answer_schema",
        "response_contract",
    ):
        source.pop(key)
    exported = export_public_question(
        dict(
            family_id="A_COUNT_PRESENT",
            question_en="How many blocks?",
            public_params={"objects": "blocks"},
        ),
        source,
        "scalar_exact",
    )
    messages = messages_for(exported, tmp_path)
    text = messages[1]["content"][0]["text"]
    assert exported["answer_protocol_sha256"] in text
    assert exported["answer_protocol_version"] in text
    assert '"template_parameters"' in text
    assert '"count"' in text
    assert '"public_actions"' not in text


@pytest.mark.parametrize(
    "field",
    ["reference", "eligibility", "initial_truth", "required_object_labels", "private"],
)
def test_private_or_unknown_question_fields_are_rejected_before_inference(
    field, tmp_path
):
    question = public_question(tmp_path)
    question[field] = {"secret": "private answer"}
    with pytest.raises(ValueError, match="private"):
        messages_for(question, tmp_path)


def test_contract_cannot_nest_gold_in_the_public_grammar(tmp_path):
    question = public_question(tmp_path)
    question["response_contract"]["reference"] = {"color": "blue"}
    with pytest.raises(ValueError, match="Private"):
        messages_for(question, tmp_path)


@pytest.mark.parametrize(
    "template_id,referent",
    [
        (template_id, referent)
        for template_id, referents in PUBLIC_SPATIAL_REFERENTS.items()
        for referent in sorted(referents)
    ],
)
def test_public_spatial_referents_are_sent_without_changing_question_or_views(
    template_id, referent, tmp_path
):
    question = spatial_question(tmp_path, template_id, referent)
    before = copy.deepcopy(question)
    messages = messages_for(question, tmp_path)
    text = messages[1]["content"][0]["text"]
    assert f'"reference":"{referent}"' in text
    assert question["question_en"] in text
    assert sum(row["type"] == "image_url" for row in messages[1]["content"]) == 3
    assert question == before


@pytest.mark.parametrize(
    "private_reference",
    [
        {"value": "left"},
        {"reference": "the dustpan"},
        ["the dustpan"],
        12,
        None,
        "left",
        "the dustpan; the correct answer is left",
    ],
)
def test_template_referent_exception_never_accepts_answers_or_nested_values(
    private_reference, tmp_path
):
    question = spatial_question(tmp_path)
    question["template_parameters"]["reference"] = private_reference
    with pytest.raises(ValueError, match="Private"):
        messages_for(question, tmp_path)


@pytest.mark.parametrize(
    "path",
    [
        ("response_contract", "reference"),
        ("response_contract", "template_parameters", "reference"),
        ("answer_schema", "properties", "reference"),
        ("parameters", "reference"),
        ("template_parameters", "context", "reference"),
    ],
)
def test_referent_exception_is_restricted_to_exact_public_parameter_path(
    path, tmp_path
):
    question = spatial_question(tmp_path)
    parent = question
    for key in path[:-1]:
        parent = parent.setdefault(key, {})
    parent[path[-1]] = "the dustpan"
    with pytest.raises(ValueError, match="Private"):
        messages_for(question, tmp_path)


def test_list_nesting_cannot_impersonate_top_level_template_parameters(tmp_path):
    question = spatial_question(tmp_path)
    question["response_contract"]["examples"] = [
        {"template_parameters": {"reference": "the dustpan"}}
    ]
    with pytest.raises(ValueError, match="Private"):
        messages_for(question, tmp_path)


@pytest.mark.parametrize(
    "field,value",
    [
        ("template_id", "A_COUNT_PRESENT"),
        ("template_id", "A_RELATIVE_AXIS"),
        ("answer_protocol_version", "legacy"),
    ],
)
def test_referent_exception_requires_the_final_protocol_and_spatial_family(
    field, value, tmp_path
):
    question = spatial_question(tmp_path)
    question[field] = value
    with pytest.raises(ValueError, match="Private"):
        messages_for(question, tmp_path)


def test_public_referent_string_is_still_private_at_question_top_level(tmp_path):
    question = spatial_question(tmp_path)
    question["reference"] = "the dustpan"
    with pytest.raises(ValueError, match="Unknown or private"):
        messages_for(question, tmp_path)


def test_public_referent_does_not_bypass_original_image_hash_validation(tmp_path):
    question = spatial_question(tmp_path)
    question["images"][0]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="image hash"):
        messages_for(question, tmp_path)


@pytest.mark.parametrize("version", [VERSION, RUNTIME_VERSION])
def test_all_144_frozen_templates_construct_messages_with_original_public_boundaries(
    frozen_public_fixture,
    version,
):
    manifest, public_root = frozen_public_fixture
    templates = json.loads(
        (
            Path(__file__).resolve().parents[1] / "configs/question_templates.json"
        ).read_text()
    )["questions"]
    assert len(templates) == 144
    assert len(manifest["items"]) == 2880
    first_by_question = {}
    three_views_by_case = {}
    spatial_instances = []
    for question in manifest["items"]:
        first_by_question.setdefault(question["question_id"], question)
        if len(question["images"]) == 3:
            three_views_by_case[(question["task_name"], question["layout_id"])] = (
                question["images"]
            )
        if "reference" in question.get("template_parameters", {}):
            spatial_instances.append(question)
    assert len(spatial_instances) == 300
    assert len({q["question_id"] for q in spatial_instances}) == 15
    assert set(first_by_question) == {t["question_id"] for t in templates}
    dimensions, calibrated, spatial_templates = set(), 0, set()
    historical_head_only = 0
    for template in templates:
        source = first_by_question[template["question_id"]]
        question = copy.deepcopy(source)
        # Runtime replaces static image lists with all three synchronized
        # captured views. Some F9 visual questions had only the head view;
        # use the exact same layout's reviewed images, never another scene.
        question["images"] = copy.deepcopy(
            three_views_by_case[(question["task_name"], question["layout_id"])]
        )
        assert question["images"][0] == source["images"][0]
        historical_head_only += len(source["images"]) == 1
        assert question["question_en"] == template["question_en"]
        assert question["template_parameters"] == template["public_params"]
        if version == RUNTIME_VERSION:
            question = export_runtime_question(question, template["scoring_type"])
        assert question["answer_protocol_version"] == version
        before = copy.deepcopy(question)
        # This calls the actual pinned validate_public, without mocking its
        # state whitelist, image-path containment, or original image hashes.
        messages = messages_for(question, public_root)
        text = messages[1]["content"][0]["text"]
        assert question["question_en"] in text
        assert question["answer_protocol_sha256"] in text
        images = [x for x in messages[1]["content"] if x["type"] == "image_url"]
        assert len(images) == 3
        for source_image, message_image in zip(question["images"], images):
            actual = base64.b64decode(
                message_image["image_url"]["url"].split(",", 1)[1]
            )
            assert actual == (public_root / source_image["path"]).read_bytes()
        assert question == before
        dimensions.add(question["dimension"])
        if "public_measurements" in question:
            assert "Public calibration and measured robot state:" in text
            calibrated += 1
        if "reference" in question["template_parameters"]:
            spatial_templates.add(question["question_id"])
            assert question["template_parameters"]["reference"] in text
    assert dimensions == {"A", "B", "C"}
    assert calibrated == 23
    assert len(spatial_templates) == 15
    assert historical_head_only == 20


@pytest.mark.parametrize("version", [VERSION, RUNTIME_VERSION])
def test_runtime_referent_allowance_never_exposes_nested_private_reference(
    tmp_path, version
):
    question = spatial_question(tmp_path)
    if version == RUNTIME_VERSION:
        question = export_runtime_question(question, "enum_exact")
    question["response_contract"]["reference"] = "the dustpan"
    with pytest.raises(ValueError, match="Private"):
        messages_for(question, tmp_path)


def test_real_calibration_cannot_add_private_object_state(frozen_public_fixture):
    manifest, public_root = frozen_public_fixture
    question = copy.deepcopy(
        next(q for q in manifest["items"] if "public_measurements" in q)
    )
    question["public_measurements"]["objects"] = {"block": [0.1, 0.2, 0.3]}
    with pytest.raises(ValueError, match="calibration whitelist"):
        messages_for(question, public_root)


def test_a_visual_question_cannot_inherit_public_task_instruction(tmp_path):
    question = public_question(tmp_path)
    question["public_instruction_en"] = "put the blue block away"
    with pytest.raises(ValueError, match="A must not"):
        messages_for(question, tmp_path)


def test_b_question_gets_exact_public_task_instruction(tmp_path):
    question = public_question(tmp_path)
    question.update(
        dimension="B",
        input_kind="images_and_public_instruction",
        public_instruction_en="Put every block into the box.",
    )
    messages = messages_for(question, tmp_path)
    assert (
        "Task instruction: Put every block into the box."
        in messages[1]["content"][0]["text"]
    )


def test_image_changes_or_symlink_escape_are_rejected(tmp_path):
    question = public_question(tmp_path)
    image = tmp_path / question["images"][0]["path"]
    image.write_bytes(b"changed")
    with pytest.raises(ValueError, match="image hash"):
        messages_for(question, tmp_path)
    outside = tmp_path.parent / "outside-agentbench.png"
    outside.write_bytes(b"private outside image")
    image.unlink()
    image.symlink_to(outside)
    with pytest.raises(ValueError, match="symlink escapes"):
        messages_for(question, tmp_path)


def test_generic_state_dictionary_cannot_expose_object_poses(tmp_path):
    question = public_question(tmp_path)
    question.update(
        input_kind="images_and_public_calibration",
        public_measurements={"objects": {"block": [1, 2, 3]}},
    )
    with pytest.raises(ValueError, match="calibration whitelist"):
        messages_for(question, tmp_path)


def test_legacy_question_preserves_direct_answer_instruction(tmp_path):
    question = public_question(tmp_path)
    for key in (
        "template_id",
        "parameters",
        "answer_protocol",
        "answer_schema_id",
        "answer_schema",
        "response_contract",
    ):
        question.pop(key)
    messages = messages_for(question, tmp_path)
    assert "Give your answer directly" in messages[0]["content"]
    assert "response contract" not in json.dumps(messages)
