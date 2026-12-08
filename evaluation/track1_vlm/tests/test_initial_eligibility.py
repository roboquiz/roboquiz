import copy
from dataclasses import replace
from types import SimpleNamespace

import pytest

from agentbench.initial_eligibility import (
    InitialEligibilityInvalid,
    qualify_initial_item,
)
from agentbench.qualification import (
    QualificationStore,
    initial_review_template,
    validate_initial_review,
)
from test_oracle import fixture


def scene_for(snapshot, values=None):
    values = values or {}
    return SimpleNamespace(
        snapshot=snapshot,
        provenance={"source_sha256": "native-source"},
        visibility=lambda label, view, trait: values.get((label, view, trait)),
    )


def review_for(snapshot, items, bindings):
    review = initial_review_template(snapshot, items, bindings=bindings)
    review["reviewer"] = dict(
        identity="independent-fixture-reviewer",
        method="human_review",
        independent_of_candidate=True,
        reviewed_utc="2026-10-14T08:00:00+00:00",
        evidence=[
            dict(view=i["view"], sha256=i["sha256"]) for i in snapshot.public["images"]
        ],
    )
    return review


def observation(snapshot, value, *, trait="visible", view="cam_head"):
    return dict(
        label="block",
        view=view,
        trait=trait,
        value=value,
        image_sha256=next(
            i["sha256"] for i in snapshot.public["images"] if i["view"] == view
        ),
    )


# Automatic eligibility is two-valued: unknown evidence excludes the question.
@pytest.mark.parametrize(
    "value,status", [(True, "eligible"), (False, "ineligible"), (None, "ineligible")]
)
def test_three_state_required_visibility(tmp_path, value, status):
    _, snapshot = fixture(tmp_path)
    scene = scene_for(snapshot, {("block", "any", "visible"): value})
    result = qualify_initial_item(
        scene, "center", {"visible": [{"label": "block", "view": "any"}]}
    )
    assert result["eligibility"]["status"] == status
    assert result["proof"]["snapshot_sha256"]
    assert result["proof"]["observations"][0]["value"] is value


@pytest.mark.parametrize(
    "value,status", [(True, "eligible"), (False, "eligible"), (None, "ineligible")]
)
def test_visibility_inventory_false_is_known_not_exclusion(tmp_path, value, status):
    _, snapshot = fixture(tmp_path)
    scene = scene_for(snapshot, {("block", "any", "visible"): value})
    result = qualify_initial_item(
        scene, "count", {"visibility_inventory": [{"label": "block"}]}
    )
    assert result["eligibility"]["status"] == status


@pytest.mark.parametrize("trait", ["readable", "recognizable", "visible"])
@pytest.mark.parametrize(
    "value,status", [(True, "eligible"), (False, "eligible"), (None, "ineligible")]
)
def test_capability_inventory_can_filter_known_false_traits(
    tmp_path, trait, value, status
):
    _, snapshot = fixture(tmp_path)
    scene = scene_for(snapshot, {("block", "any", trait): value})
    result = qualify_initial_item(
        scene, "subset", {"visibility_inventory": [{"label": "block", "trait": trait}]}
    )
    assert result["eligibility"]["status"] == status
    assert result["proof"]["observations"][0]["trait"] == trait
    assert result["proof"]["observations"][0]["value"] is value


def test_readability_inventory_false_does_not_relax_explicit_required_readability(
    tmp_path,
):
    _, snapshot = fixture(tmp_path)
    scene = scene_for(snapshot, {("block", "any", "readable"): False})
    result = qualify_initial_item(
        scene,
        "must_read",
        {
            "visibility_inventory": [{"label": "block", "trait": "readable"}],
            "readable": [{"label": "block"}],
        },
    )
    assert result["eligibility"]["status"] == "ineligible"


def test_visible_pixels_do_not_prove_ocr_or_semantic_identity(tmp_path):
    _, snapshot = fixture(tmp_path)
    scene = scene_for(snapshot, {("block", "any", "visible"): True})
    result = qualify_initial_item(
        scene,
        "digits",
        {
            "visible": [{"label": "block"}],
            "readable": [{"label": "block"}],
            "semantic": [{"label": "block", "trait": "number"}],
        },
    )
    assert result["eligibility"]["status"] == "ineligible"
    assert [p["value"] for p in result["proof"]["observations"]] == [True, None, None]


def test_independent_review_can_supply_missing_capability_but_approval_alone_cannot(
    tmp_path,
):
    _, snapshot = fixture(tmp_path)
    requirements = {"readable": [{"label": "block"}]}
    scene = scene_for(snapshot)
    review = {
        "questions": {
            "digits": {"eligibility": {"status": "eligible", "reason": "reviewed"}}
        }
    }
    assert (
        qualify_initial_item(scene, "digits", requirements, visual_review=review)[
            "eligibility"
        ]["status"]
        == "ineligible"
    )
    review["questions"]["digits"]["observations"] = [
        observation(snapshot, True, trait="readable")
    ]
    assert (
        qualify_initial_item(scene, "digits", requirements, visual_review=review)[
            "eligibility"
        ]["status"]
        == "eligible"
    )
    review["questions"]["digits"]["eligibility"] = dict(
        status="ineligible", reason="Occluded digit"
    )
    assert (
        qualify_initial_item(scene, "digits", requirements, visual_review=review)[
            "eligibility"
        ]["status"]
        == "ineligible"
    )


def test_machine_review_conflict_is_ineligible(tmp_path):
    _, snapshot = fixture(tmp_path)
    scene = scene_for(snapshot, {("block", "any", "visible"): False})
    review = {"questions": {"center": {"observations": [observation(snapshot, True)]}}}
    result = qualify_initial_item(
        scene, "center", {"visible": [{"label": "block"}]}, visual_review=review
    )
    assert result["eligibility"]["status"] == "ineligible"
    assert result["proof"]["observations"][0]["conflicting"] is True


def test_bound_scene_capability_can_support_another_question_without_overriding_its_exclusion(
    tmp_path,
):
    _, snapshot = fixture(tmp_path)
    scene = scene_for(snapshot)
    scene.machine_visibility = lambda *args: None
    review = {
        "questions": {"other_question": {"observations": [observation(snapshot, True)]}}
    }
    requirements = {"visible": [{"label": "block"}]}
    result = qualify_initial_item(scene, "center", requirements, visual_review=review)
    assert result["eligibility"]["status"] == "eligible"
    assert result["proof"]["observations"][0]["machine_value"] is None
    assert result["proof"]["observations"][0]["review_value"] is True
    review["questions"]["center"] = {
        "eligibility": {"status": "ineligible", "reason": "Question-specific ambiguity"}
    }
    assert (
        qualify_initial_item(scene, "center", requirements, visual_review=review)[
            "eligibility"
        ]["status"]
        == "ineligible"
    )


def test_any_view_false_requires_all_current_views(tmp_path):
    _, snapshot = fixture(tmp_path)
    snapshot.public["images"].append(
        dict(view="cam_left_wrist", path="left.png", sha256="b" * 64)
    )
    scene = scene_for(snapshot)
    review = {"questions": {"center": {"observations": [observation(snapshot, False)]}}}
    requirements = {"visible": [{"label": "block"}]}
    assert (
        qualify_initial_item(scene, "center", requirements, visual_review=review)[
            "eligibility"
        ]["status"]
        == "ineligible"
    )
    review["questions"]["center"]["observations"].append(
        observation(snapshot, False, view="cam_left_wrist")
    )
    assert (
        qualify_initial_item(scene, "center", requirements, visual_review=review)[
            "eligibility"
        ]["status"]
        == "ineligible"
    )


def test_empty_camera_list_cannot_prove_false(tmp_path):
    _, snapshot = fixture(tmp_path)
    snapshot.public["images"] = []
    assert (
        qualify_initial_item(
            scene_for(snapshot), "center", {"visible": [{"label": "block"}]}
        )["eligibility"]["status"]
        == "ineligible"
    )


@pytest.mark.parametrize(
    "requirements", [{"instruction": 1}, {"future": []}, {"visible": "all"}]
)
def test_unknown_or_malformed_requirement_fail_closed(tmp_path, requirements):
    _, snapshot = fixture(tmp_path)
    with pytest.raises(InitialEligibilityInvalid):
        qualify_initial_item(scene_for(snapshot), "center", requirements)


def test_dynamic_review_has_no_gold_and_binds_snapshot_source_compiler(tmp_path):
    _, snapshot = fixture(tmp_path)
    items = [
        dict(
            question_id="center",
            reference={"old": "poison"},
            eligibility={"status": "pending"},
            requirements={"visible": [{"label": "block"}]},
        )
    ]
    bindings = {
        "compiler_sha256": "compiler",
        "source_bindings": {"task_source_sha256": "source"},
    }
    review = review_for(snapshot, items, bindings)
    assert "poison" not in str(review)
    review["questions"]["center"] = {"observations": [observation(snapshot, True)]}
    assert validate_initial_review(review, snapshot, items, bindings=bindings) == review
    bad = copy.deepcopy(review)
    bad["questions"]["center"]["reference"] = {"old": "answer"}
    with pytest.raises(ValueError, match="cannot replace"):
        validate_initial_review(bad, snapshot, items, bindings=bindings)
    for changed in [
        replace(snapshot, episode_id="another"),
        replace(
            snapshot, private={"layout": snapshot.private["layout"], "different": True}
        ),
    ]:
        with pytest.raises(ValueError, match="another snapshot"):
            validate_initial_review(review, changed, items, bindings=bindings)
    with pytest.raises(ValueError, match="another snapshot"):
        validate_initial_review(
            review, snapshot, items, bindings={**bindings, "compiler_sha256": "changed"}
        )


@pytest.mark.parametrize(
    "change", ["image", "independence", "nonfinite", "unknownlabel", "conflict"]
)
def test_dynamic_review_rejects_unbound_or_conflicting_evidence(tmp_path, change):
    _, snapshot = fixture(tmp_path)
    items = [dict(question_id=q) for q in ["center", "digits"]]
    bindings = {"compiler_sha256": "compiler"}
    review = review_for(snapshot, items, bindings)
    review["questions"]["center"] = {"observations": [observation(snapshot, True)]}
    if change == "image":
        review["questions"]["center"]["observations"][0]["image_sha256"] = "wrong"
    if change == "independence":
        review["reviewer"]["independent_of_candidate"] = False
    if change == "nonfinite":
        review["questions"]["center"]["traits"] = [
            observation(snapshot, float("nan"), trait="number")
        ]
    if change == "unknownlabel":
        review["questions"]["center"]["observations"][0]["label"] = "other"
    if change == "conflict":
        review["questions"]["digits"] = {"observations": [observation(snapshot, False)]}
    with pytest.raises(ValueError):
        validate_initial_review(review, snapshot, items, bindings=bindings)


def test_dynamic_review_store_is_immutable_and_not_a_template_approval(tmp_path):
    _, snapshot = fixture(tmp_path)
    items = [dict(question_id="center")]
    bindings = {"compiler_sha256": "current"}
    store = QualificationStore(tmp_path / "reviews")
    with pytest.raises(ValueError, match="reviewer"):
        store.save_initial_review(
            initial_review_template(snapshot, items, bindings=bindings),
            snapshot,
            items,
            bindings=bindings,
        )
    review = review_for(snapshot, items, bindings)
    review["questions"]["center"] = {"observations": [observation(snapshot, True)]}
    path = store.save_initial_review(review, snapshot, items, bindings=bindings)
    assert store.load_exact("t", 1, review["content_sha256"]) == review
    assert path == store.path("t", 1, review["content_sha256"])
    with pytest.raises(FileExistsError):
        store.save_initial_review(review, snapshot, items, bindings=bindings)
