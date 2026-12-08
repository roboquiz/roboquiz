import copy
from types import SimpleNamespace

import pytest

from agentbench.initial_fixed_fallback import fallback_binding, fixed_layout_fallback
from agentbench.initial_eligibility import qualify_initial_item
from agentbench.initial_scene import SceneFactMissing


def fixture():
    task = "arrange_largest_number"
    question = task + ".revised.digit_color"
    item = dict(
        instance_id="arrange_largest_number/104/color",
        question_id=question,
        task_name=task,
        layout_id=104,
        scoring_type="enum_exact",
        question_en="What color are the digits?",
        dimension="A",
    )
    frozen = dict(
        **copy.deepcopy(item),
        annotation_evidence={"layout_sha256": "layout"},
        reference={
            "value": "blue",
            "aliases": {"blue": ["blue"], "red": ["red"]},
            "token_aliases": {"unrelated": ["other"]},
            "exempt_tokens": [],
        },
        structured_reference={"old": "do not copy"},
        eligibility={"status": "eligible"},
    )
    config = dict(
        label="digit0", category="number", category_idx=2, scale=[1, 1, 1], visual={}
    )
    registry = {
        ("Rigid", "number", 2): dict(
            status="verified_composed_mesh_bounds",
            asset_sha256="a" * 64,
            metadata_sha256="b" * 64,
        )
    }
    asset = dict(
        prim_path="/World/digit0",
        usd={"status": "captured", "sha256": "a" * 64},
        metadata={"status": "captured", "sha256": "b" * 64},
        instance_visual_config={},
        dependencies=[
            {"status": "captured", "sha256": "d" * 64, "package_sha256": "a" * 64}
        ],
        live_materials={"status": "captured", "materials": {}, "dependencies": []},
    )
    snapshot = SimpleNamespace(
        episode_id="e",
        provenance={"layout_sha256": "layout"},
        task_name=task,
        layout_id=104,
        public={
            "instruction": "arrange descending",
            "images": [{"view": "cam_head", "sha256": "f" * 64}],
        },
        private={},
    )
    scene = SimpleNamespace(
        snapshot=snapshot,
        provenance={"source_sha256": "native-source"},
        frame={
            "object_metadata": {
                "digit0": {
                    "kind": "Rigid",
                    "declared_config": copy.deepcopy(config),
                    "instance_config": config,
                }
            }
        },
        labels=lambda **kwargs: (
            ["digit0"] if kwargs.get("category") == "number" else []
        ),
        assets_geometry=registry,
        visual={"assets": {"digit0": asset}, "instances": {"digit0": "/World/digit0"}},
        visual_receipt={
            "verified": True,
            "episode_id": "e",
            "native_step_id": 0,
            "sha256": "c" * 64,
        },
        visibility=lambda *args: None,
    )
    return (
        scene,
        item,
        frozen,
        SceneFactMissing("asset_semantic_trait_missing:color", labels=["digit0"]),
    )


def test_fixed_property_requires_bound_assets_and_does_not_copy_old_sr_eligibility_or_exemptions():
    scene, item, frozen, missing = fixture()
    output = fixed_layout_fallback(scene, item, missing, [frozen])
    assert output["reference"] == {"value": "blue", "aliases": {"blue": ["blue"]}}
    assert "structured_reference" not in output and "eligibility" not in output
    assert output["exempt_object_labels"] == []
    assert output["provenance"]["asset_bindings"][0]["asset_sha256"] == "a" * 64
    assert output["provenance"]["source_contract_sha256"]
    assert (
        # Unknown evidence excludes the question instead of waiting for review.
        qualify_initial_item(scene, item["question_id"], output["requirements"])[
            "eligibility"
        ]["status"]
        == "ineligible"
    )


@pytest.mark.parametrize(
    "change",
    [
        "usd",
        "metadata",
        "missing_capture",
        "other_episode",
        "later_step",
        "no_registry",
        "no_materials",
        "external_dependency",
        "override",
        "prim",
        "category",
        "contract",
        "layout",
        "duplicate",
        "reference_fields",
        "reference_type",
        "exemption",
    ],
)
def test_fixed_fallback_unknown_or_changed_source_fails_closed(change):
    scene, item, frozen, missing = fixture()
    asset = scene.visual["assets"]["digit0"]
    rows = [frozen]
    if change == "usd":
        asset["usd"]["sha256"] = "0" * 64
    if change == "metadata":
        asset["metadata"]["sha256"] = "0" * 64
    if change == "missing_capture":
        scene.visual_receipt["verified"] = False
    if change == "other_episode":
        scene.visual_receipt["episode_id"] = "other"
    if change == "later_step":
        scene.visual_receipt["native_step_id"] = 1
    if change == "no_registry":
        scene.assets_geometry = {}
    if change == "no_materials":
        asset["live_materials"] = {"status": "unavailable"}
    if change == "external_dependency":
        asset["live_materials"]["dependencies"] = [
            {"status": "captured", "sha256": "e" * 64}
        ]
    if change == "override":
        scene.frame["object_metadata"]["digit0"]["instance_config"]["visual"] = {
            "color": [1, 0, 0]
        }
    if change == "prim":
        scene.visual["instances"]["digit0"] = "/World/other"
    if change == "category":
        scene.frame["object_metadata"]["digit0"]["instance_config"]["category_idx"] = 3
    if change == "contract":
        frozen["question_en"] = "different"
    if change == "layout":
        frozen["annotation_evidence"]["layout_sha256"] = "other"
    if change == "duplicate":
        rows.append(copy.deepcopy(frozen))
    if change == "reference_fields":
        frozen["reference"]["positions"] = [1, 2, 3]
    if change == "reference_type":
        frozen["reference"]["value"] = {"position": [1, 2, 3]}
    if change == "exemption":
        frozen["reference"]["exempt_tokens"] = ["blue"]
    assert fixed_layout_fallback(scene, item, missing, rows) is None


@pytest.mark.parametrize(
    "reason",
    [
        "current_visual_evidence_missing",
        "verified_geometric_center_missing",
        "current_object_pose_missing",
        "asset_semantic_trait_missing:digit",
    ],
)
def test_geometry_readability_or_unknown_dynamic_failures_never_use_fixed_gold(reason):
    scene, item, frozen, _ = fixture()
    assert (
        fixed_layout_fallback(scene, item, SceneFactMissing(reason), [frozen]) is None
    )


def test_unlisted_position_count_plan_and_order_are_never_fallback_candidates():
    scene, item, frozen, missing = fixture()
    for question in [
        "arrange_largest_number.center",
        "arrange_largest_number.count",
        "arrange_largest_number.final_digits",
        "arrange_largest_number.plan",
    ]:
        item["question_id"] = question
        frozen["question_id"] = question
        assert fixed_layout_fallback(scene, item, missing, [frozen]) is None


def test_external_dependency_needs_matching_frozen_hash():
    scene, item, frozen, missing = fixture()
    scene.visual["assets"]["digit0"]["live_materials"]["dependencies"] = [
        {"status": "captured", "sha256": "e" * 64}
    ]
    scene.assets_geometry[("Rigid", "number", 2)]["visual_dependencies"] = [
        {"sha256": "e" * 64}
    ]
    assert fixed_layout_fallback(scene, item, missing, [frozen]) is not None


def test_fallback_binding_includes_contract_reference_and_original_layout():
    _, _, frozen, _ = fixture()
    original = fallback_binding([frozen])
    for key, value in [
        ("question_en", "other"),
        ("answer_protocol_sha256", "new-protocol"),
    ]:
        changed = copy.deepcopy(frozen)
        changed[key] = value
        assert fallback_binding([changed]) != original
    changed = copy.deepcopy(frozen)
    changed["reference"]["value"] = "red"
    assert fallback_binding([changed]) != original
    changed = copy.deepcopy(frozen)
    changed["annotation_evidence"]["layout_sha256"] = "other"
    assert fallback_binding([changed]) != original
    irrelevant = dict(
        instance_id="other", question_id="not_allowed", reference={"value": "bad"}
    )
    assert fallback_binding([irrelevant, frozen]) == original
