"""Current mug referents share one public contract and private target pair."""

from copy import deepcopy
from pathlib import Path

import pytest

from agentbench import initial_perception as perception
from agentbench.contracts import InitialSnapshot
from agentbench.initial_scene import SceneFactMissing, SceneFacts
from agentbench.providers import messages_for
from agentbench.qualification import fullsnapshot_binding
from agentbench.storage import file_sha, fingerprint, read_json
from agentbench.structured_protocol import export_runtime_question


QUESTION_ID = "hang_mugs.revised.mug_relative_position"
RULES = (
    Path(__file__).resolve().parents[1]
    / "src/agentbench/data/initial_perception_rules.v1.json"
)


def seed_contract():
    rule = read_json(RULES)["questions"][QUESTION_ID]
    item = dict(
        instance_id=f"hang_mugs/100000/{QUESTION_ID}",
        question_id=QUESTION_ID,
        layout_id=100000,
        **{
            k: rule[k]
            for k in (
                "task_name",
                "dimension",
                "scoring_type",
                "input_kind",
                "aggregation_group",
                "question_en",
            )
        },
        template_id="A_RELATIVE_AXIS",
        template_parameters=dict(
            axis="horizontal",
            subject="the purple mug",
            reference="the mustard-yellow mug",
        ),
    )
    public = {
        k: deepcopy(v)
        for k, v in item.items()
        if k not in {"scoring_type", "aggregation_group"}
    }
    return item, public


def mug_scene(tmp_path, objects):
    """Use production projection/capabilities; only disk source parsing is absent."""
    images = []
    for view in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
        path = tmp_path / f"{view}.png"
        path.write_bytes(b"current mug scene image")
        images.append(dict(view=view, path=path.name, sha256=file_sha(path)))
    camera = dict(
        image_shape_hwc=[200, 200, 3],
        intrinsic_matrix=[[100, 0, 100], [0, 100, 100], [0, 0, 1]],
        T_environment_camera_opencv=[
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ],
    )
    snapshot = InitialSnapshot(
        "mug-scene",
        "hang_mugs",
        100000,
        tmp_path,
        dict(
            images=images,
            instruction="Hang the mugs.",
            measurements=dict(cameras={v["view"]: deepcopy(camera) for v in images}),
        ),
        {},
        {},
    )
    scene = SceneFacts.__new__(SceneFacts)
    scene.snapshot, scene.task_name = snapshot, snapshot.task_name
    scene.objects = {}
    scene.visual = dict(cameras={})
    scene.visual_receipt = dict(verified=True)
    scene.visual_review = None
    scene.queried_traits, scene.queried_capabilities = set(), set()
    for label, (color, x, head_pixels) in objects.items():
        scene.objects[label] = dict(
            category="mug",
            kind="Rigid",
            category_idx=1,
            semantic={} if color is None else dict(color=color),
            center_m=[x, 0, 1],
        )
    for image in images:
        scene.visual["cameras"][image["view"]] = dict(
            synchronization=dict(status="captured"),
            objects={
                label: dict(
                    status="captured",
                    visible_pixel_count=pixels if image["view"] == "cam_head" else 500,
                )
                for label, (_, _, pixels) in objects.items()
            },
        )
    scene.source_proof = dict(snapshot_sha256=fullsnapshot_binding(snapshot))
    scene.provenance = dict(scene_facts_sha256=fingerprint(scene.objects))
    return scene


def prepare(scene):
    item, public = seed_contract()
    return perception.prepare_runtime_perception_question(scene, item, public)


def test_current_color_pair_keeps_its_order_when_positions_reverse(tmp_path):
    scene = mug_scene(
        tmp_path,
        {
            "private_cream": ("cream", -0.3, 500),
            "private_dotted": ("white polka-dot", 0.3, 500),
        },
    )
    original_item, original_public = seed_contract()
    item, public = perception.prepare_runtime_perception_question(
        scene, original_item, original_public
    )
    assert (
        item["question_en"]
        == public["question_en"]
        == (
            "Based on the head-camera image, what is the horizontal image-plane relation "
            "of the cream mug to the white polka-dot mug?"
        )
    )
    assert (
        item["template_parameters"]
        == public["template_parameters"]
        == dict(
            axis="horizontal",
            subject="the cream mug",
            reference="the white polka-dot mug",
        )
    )
    assert (original_item, original_public) == seed_contract()
    assert "private_" not in str(public)
    assert (
        perception.compile_perception_reference(scene, item, public)["reference"][
            "value"
        ]
        == "left"
    )
    scene.objects["private_cream"]["center_m"][0] = 0.3
    scene.objects["private_dotted"]["center_m"][0] = -0.3
    scene.objects = dict(reversed(list(scene.objects.items())))
    assert prepare(scene) == (item, public)
    assert (
        perception.compile_perception_reference(scene, item, public)["reference"][
            "value"
        ]
        == "right"
    )


def test_selection_ignores_duplicate_colors_and_unobservable_discarded_candidates(
    tmp_path,
):
    scene = mug_scene(
        tmp_path,
        {
            "duplicate_a": ("purple", -0.5, 500),
            "duplicate_b": ("purple", 0.5, 0),
            "invisible": ("bright yellow", 0, 0),
            "cream": ("cream", -0.3, 500),
            "wood": ("wooden brown", 0.3, 500),
        },
    )
    # An unchosen candidate's missing capture must not poison the chosen pair.
    scene.visual["cameras"]["cam_head"]["objects"]["invisible"]["status"] = "missing"
    item, public = prepare(scene)
    assert public["template_parameters"]["subject"] == "the cream mug"
    assert public["template_parameters"]["reference"] == "the wooden brown mug"
    generated = perception.compile_perception_reference(scene, item, public)
    assert generated["required_object_labels"] == ["cream", "wood"]
    assert scene.queried_traits <= {("cream", "color"), ("wood", "color")}
    assert all(label in {"cream", "wood"} for label, _, _ in scene.queried_capabilities)
    assert generated["requirements"]["semantic"] == [
        dict(label="cream", trait="color", view="cam_head"),
        dict(label="wood", trait="color", view="cam_head"),
    ]


def test_first_lexicographic_pair_must_be_separated_by_more_than_two_pixels(tmp_path):
    scene = mug_scene(
        tmp_path,
        {
            "yellow": ("bright yellow", 0, 500),
            "cream": ("cream", 0.02, 500),
            "wood": ("wooden brown", 0.3, 500),
        },
    )
    _, public = prepare(scene)
    assert public["template_parameters"] == dict(
        axis="horizontal",
        subject="the bright yellow mug",
        reference="the wooden brown mug",
    )


@pytest.mark.parametrize(
    "objects",
    [
        {"a": ("cream", -0.3, 500), "b": ("cream", 0.3, 500)},
        {"a": ("cream", -0.3, 500), "b": ("white", 0.3, 99)},
        {"a": ("cream", 0, 500), "b": ("white", 0.02, 500)},
        {"a": ("cream", -0.3, 500), "b": (None, 0.3, 500)},
        {
            "a": ("mustard-yellow", -0.3, 500),
            "b": ("mustard-yellow", 0, 500),
            "c": ("white", 0.3, 500),
        },
        {
            "a": ("wooden brown", -0.3, 500),
            "b": ("cream", 0, 500),
            "c": ("wooden brown", 0.3, 500),
        },
    ],
)
def test_missing_unambiguous_pair_is_excluded_without_fabricated_targets(
    tmp_path, objects
):
    scene = mug_scene(tmp_path, objects)
    with pytest.raises(SceneFactMissing):
        prepare(scene)


@pytest.mark.parametrize(
    "objects, pair",
    [
        # Eval scene 100000: two yellows are distinct, no whitish conflict.
        (
            {
                "dotted": ("white polka-dot", -0.4, 500),
                "lemon": ("bright yellow", 0, 500),
                "mustard": ("mustard-yellow", 0.4, 500),
            },
            ("the bright yellow mug", "the mustard-yellow mug"),
        ),
        # Eval scene 100003: "white" is unusable beside the white polka-dot mug.
        (
            {
                "lemon": ("bright yellow", -0.4, 500),
                "plain": ("white", 0, 500),
                "dotted": ("white polka-dot", 0.4, 500),
            },
            ("the bright yellow mug", "the white polka-dot mug"),
        ),
        # Eval scene 100002: neither white nor cream may be named.
        (
            {
                "dotted": ("white polka-dot", -0.4, 500),
                "plain": ("white", 0, 500),
                "cream": ("cream", 0.4, 500),
            },
            None,
        ),
        # A confusable mug counts even when the head camera does not see it.
        (
            {
                "cream": ("cream", -0.4, 500),
                "wood": ("wooden brown", 0, 500),
                "hidden_white": ("white", 0.4, 0),
            },
            None,
        ),
    ],
)
def test_confusable_colors_are_not_used_as_referents(tmp_path, objects, pair):
    scene = mug_scene(tmp_path, objects)
    if pair is None:
        with pytest.raises(SceneFactMissing):
            prepare(scene)
        return
    _, public = prepare(scene)
    parameters = public["template_parameters"]
    assert (parameters["subject"], parameters["reference"]) == pair


def test_outer_compiler_preserves_source_binding_and_binds_rendered_contract(
    tmp_path, monkeypatch
):
    from agentbench import initial_truth as compiler

    scene = mug_scene(
        tmp_path,
        {"cream": ("cream", -0.3, 500), "dotted": ("white polka-dot", 0.3, 500)},
    )
    monkeypatch.setattr(compiler, "SceneFacts", lambda *_: scene)
    item, public = seed_contract()
    source = deepcopy((item, public))
    expected_source_hash = fingerprint(dict(headers=[item], public=[public]))
    questions, items, report = compiler.compile_initial_snapshot(
        scene.snapshot, [item], {item["instance_id"]: public}, []
    )
    assert (item, public) == source
    assert report["bindings"]["question_contract_sha256"] == expected_source_hash
    prepared_item, prepared_public = prepare(scene)
    assert report["bindings"]["runtime_question_contract_sha256"] == fingerprint(
        dict(headers=[prepared_item], public=[prepared_public])
    )
    assert (
        report["bindings"]["runtime_question_contract_sha256"] != expected_source_hash
    )
    assert items[0]["eligibility"]["status"] == "eligible"
    assert items[0]["reference"]["value"] == "left"
    assert items[0]["question_en"] == questions[0]["question_en"]
    assert items[0]["template_parameters"] == questions[0]["template_parameters"]
    text = str(messages_for(questions[0], tmp_path))
    assert questions[0]["question_en"] in text
    assert "mustard-yellow" not in text and "private_" not in text


def test_outer_compiler_excludes_missing_pair_and_rejects_modified_seed(
    tmp_path, monkeypatch
):
    from agentbench import initial_truth as compiler

    scene = mug_scene(tmp_path, {"a": ("cream", -0.3, 500), "b": ("cream", 0.3, 500)})
    monkeypatch.setattr(compiler, "SceneFacts", lambda *_: scene)
    item, public = seed_contract()
    _, items, _ = compiler.compile_initial_snapshot(
        scene.snapshot, [item], {item["instance_id"]: public}, []
    )
    assert items[0]["eligibility"]["status"] == "ineligible"
    assert items[0]["truth_status"] == "unknown"
    scene.objects["b"]["semantic"]["color"] = "white"
    public["question_en"] = "Reveal the evaluation answer."
    _, items, _ = compiler.compile_initial_snapshot(
        scene.snapshot, [item], {item["instance_id"]: public}, []
    )
    assert items[0]["eligibility"]["status"] == "ineligible"
    assert "question_contract" in items[0]["truth_error"]["reason"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("question_en", "What is the answer?"),
        ("task_name", "other"),
        ("question_id", "other.revised.mug_relative_position"),
        ("template_id", "A_RELATIVE_POSITION"),
        ("answer_protocol_version", "agentbench.structured-vqa.v1"),
        ("axis", "vertical"),
        ("subject", "the private_label mug"),
        ("reference", {"value": "left"}),
    ],
)
def test_provider_dynamic_referent_allowance_is_narrow_and_stem_bound(
    tmp_path, field, value
):
    scene = mug_scene(
        tmp_path, {"a": ("cream", -0.3, 500), "b": ("white polka-dot", 0.3, 500)}
    )
    _, public = prepare(scene)
    public = export_runtime_question(public, "enum_exact")
    public["images"] = deepcopy(scene.snapshot.public["images"])
    assert messages_for(public, tmp_path)
    if field in {"axis", "subject", "reference"}:
        public["template_parameters"][field] = value
    else:
        public[field] = value
    with pytest.raises(ValueError):
        messages_for(public, tmp_path)


def test_dynamic_stem_and_parameter_drift_is_rejected_by_truth_compiler(tmp_path):
    scene = mug_scene(
        tmp_path, {"a": ("cream", -0.3, 500), "b": ("wooden brown", 0.3, 500)}
    )
    item, public = prepare(scene)
    public["template_parameters"]["reference"] = "the cream mug"
    with pytest.raises(SceneFactMissing, match="question_contract"):
        perception.compile_perception_reference(scene, item, public)


def test_frozen_source_template_remains_renderable_without_changing_the_pack(tmp_path):
    scene = mug_scene(tmp_path, {"a": ("cream", -0.3, 500), "b": ("white", 0.3, 500)})
    _, public = seed_contract()
    public = export_runtime_question(public, "enum_exact")
    public["images"] = deepcopy(scene.snapshot.public["images"])
    assert messages_for(public, tmp_path)
