import pytest

from agentbench.initial_eligibility import qualify_initial_item
from agentbench.initial_scene import AUTO_ELIGIBILITY
from test_initial_perception import current_scene, measured_object

VIEWS = ("cam_head", "cam_left_wrist", "cam_right_wrist")


def scene_with_pixels(pixels, **traits):
    """pixels: per-view visible_pixel_count for one bowl, or None for no capture."""
    scene = current_scene(
        "stack_bowls", {"bowl0": measured_object("bowl", (0, 0, 1), **traits)}
    )
    scene.snapshot.public["images"] = [
        dict(view=view, sha256=str(i) * 64) for i, view in enumerate(VIEWS)
    ]
    cameras = {}
    for view, count in zip(VIEWS, pixels):
        if count is None:
            cameras[view] = dict(synchronization=dict(status="unavailable"), objects={})
        else:
            cameras[view] = dict(
                synchronization=dict(status="captured"),
                objects=dict(bowl0=dict(status="captured", visible_pixel_count=count)),
            )
    scene.visual = dict(cameras=cameras)
    scene.visual_receipt = dict(verified=True)
    scene.provenance = {}
    scene.snapshot.episode_id = "e"
    scene.snapshot.task_name = "stack_bowls"
    scene.snapshot.layout_id = 121
    scene.snapshot.provenance = {}
    return scene


def test_thresholds_come_from_rules():
    assert AUTO_ELIGIBILITY["visible_min_pixels"] == 100
    assert AUTO_ELIGIBILITY["attribute_min_pixels"] == 100


@pytest.mark.parametrize(
    "pixels, visible, attribute",
    [
        ((0, 0, 0), False, False),
        ((50, 0, 0), False, False),
        ((0, 150, 0), True, True),
        ((0, 99, 0), False, False),
        ((0, 0, 500), True, True),
        ((None, 0, 0), None, None),
        ((None, 150, 0), True, True),
        ((None, 50, 0), None, None),
    ],
)
def test_machine_visibility_thresholds(pixels, visible, attribute):
    scene = scene_with_pixels(pixels, interior_color="white")
    assert scene.machine_visibility("bowl0", "any", "visible") is visible
    assert scene.machine_visibility("bowl0", "any", "readable") is attribute
    assert scene.machine_visibility("bowl0", "any", "interior_color") is attribute


def test_unknown_semantic_trait_is_unknown_and_excludes_question():
    scene = scene_with_pixels((900, 900, 900))
    assert scene.machine_visibility("bowl0", "any", "interior_color") is None
    verdict = qualify_initial_item(
        scene,
        "stack_bowls.revised.interior_color",
        {"semantic": [dict(label="bowl0", trait="interior_color", view="any")]},
    )
    assert verdict["eligibility"]["status"] == "ineligible"
    assert "auto_eligibility_unknown" in verdict["eligibility"]["reason"]


def test_known_trait_with_pixels_is_eligible_without_review():
    scene = scene_with_pixels((900, 0, 0), interior_color="white")
    verdict = qualify_initial_item(
        scene,
        "stack_bowls.revised.interior_color",
        {
            "visible": [dict(label="bowl0", view="any")],
            "semantic": [dict(label="bowl0", trait="interior_color", view="any")],
        },
    )
    assert verdict["eligibility"]["status"] == "eligible"
    assert verdict["proof"]["method"] == "automatic_mask_and_asset_trait_evidence"


def test_occluded_object_is_ineligible_not_pending():
    scene = scene_with_pixels((0, 0, 0), interior_color="white")
    verdict = qualify_initial_item(
        scene, "q", {"visible": [dict(label="bowl0", view="any")]}
    )
    assert verdict["eligibility"]["status"] == "ineligible"
    assert verdict["eligibility"]["reason"].startswith(
        "required_observable_evidence_false"
    )


def test_unverified_capture_is_unknown():
    scene = scene_with_pixels((900, 900, 900), interior_color="white")
    scene.visual_receipt = {}
    assert scene.machine_visibility("bowl0", "any", "visible") is None
