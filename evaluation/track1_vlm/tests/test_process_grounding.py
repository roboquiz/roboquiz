import copy
import json

import pytest

from agentbench.process_grounding import (
    _public_anchors,
    action_has_grounding,
    ground_scene,
    remap_action,
)
from agentbench.process_questions import ProcessContractError


def _episode(tmp_path, *, point_outside=False, missing_link=False):
    calibration = dict(
        intrinsic_matrix=[[50, 0, 50], [0, 50, 50], [0, 0, 1]],
        T_environment_camera_opencv=[
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ],
        image_shape_hwc=[100, 100, 3],
    )
    cameras = ["cam_head", "cam_left_wrist", "cam_right_wrist"]
    prefix = dict(
        schema="agentbench.process-prefix.v1",
        task_name="play_tic_tac_toe",
        episode_id="episode-fixed",
        cutoff_step=0,
        instruction="Fill the board.",
        history_policy="sampled_visual_observer.v1",
        actions=[],
        frames=[
            dict(
                step_id=0,
                clock={},
                measurements=dict(cameras={c: calibration for c in cameras}),
                images=[
                    dict(camera=c, path=f"images/{c}.png", sha256="a" * 64)
                    for c in cameras
                ],
            )
        ],
    )
    point = [10, 0, 0.1, 1, 0, 0, 0] if point_outside else [0.2, 0, 0.1, 1, 0, 0, 0]
    functional = {
        "press": dict(frame=[point], parent_joint=["joint0"]),
        "unused_slot": dict(frame=[[0.4, 0, 0.1, 1, 0, 0, 0]]),
    }
    if missing_link:
        functional["press"]["base_link"] = "moving_link"
    metadata = dict(
        passive=dict(
            functional=functional,
            support={
                f"cell/{i}": dict(
                    center=[[i * 0.02, 0, 0.1, 1, 0, 0, 0]], radius=[0.03]
                )
                for i in range(9)
            }
            | {
                "pole/0": dict(center=[[0, 0.3, 0.1, 1, 0, 0, 0]], radius=[0.03]),
                "pole/1": dict(center=[[0, -0.3, 0.1, 1, 0, 0, 0]], radius=[0.03]),
            },
        ),
        category_idx=999,
        correct_target="never public",
    )
    frame = dict(
        native_step_id=0,
        truth=dict(path="private/truth.json"),
        object_metadata={
            "hidden_gold_role": dict(kind="Articulation", metadata=metadata)
        },
        object_states={},
    )
    truth = dict(
        objects={"hidden_gold_role": dict(exists=True, pose=[0, 0, 1, 1, 0, 0, 0])}
    )
    trace = tmp_path / "private/process_trace"
    trace.mkdir(parents=True)
    (trace / "step-000000.json").write_text(json.dumps(frame))
    (tmp_path / "private/truth.json").write_text(json.dumps(truth))
    operators = [
        dict(
            skill="PLACE",
            description="Place an object.",
            object_mode="required",
            parameter_schema=dict(
                type="object",
                properties=dict(
                    target=dict(type="string"),
                    slot=dict(type="string"),
                    pole=dict(type="string"),
                    cell=dict(type="integer"),
                ),
                required=["target", "slot", "pole", "cell"],
                additionalProperties=False,
            ),
        ),
        dict(
            skill="PRESS",
            description="Press.",
            object_mode="required",
            parameter_schema=dict(
                type="object",
                properties=dict(tag=dict(type="string", enum=["press"])),
                required=["tag"],
                additionalProperties=False,
            ),
        ),
    ]
    return prefix, operators


def test_all_affordances_are_public_without_private_task_roles(tmp_path):
    prefix, operators = _episode(tmp_path)
    original = copy.deepcopy(operators)
    grounded = ground_scene(tmp_path, prefix, operators)
    properties = grounded["operators"][0]["parameter_schema"]["properties"]
    assert properties["slot"]["enum"] == ["unused_slot"]
    assert properties["pole"]["enum"] == ["pole/0", "pole/1"]
    assert properties["cell"]["enum"] == list(range(9))
    assert properties["target"]["enum"] == list(grounded["mapping"].values())
    assert grounded["operators"][1]["parameter_schema"]["properties"]["tag"][
        "enum"
    ] == ["press"]
    public = json.dumps(grounded["public_objects"])
    assert "hidden_gold_role" not in public
    assert "never public" not in public
    assert "category_idx" not in public
    assert "cell/8" in public and "unused_slot" in public
    assert "Cell integer i" in public
    assert grounded["visibility_asserted"] is False
    assert operators == original
    press = next(
        row for row in grounded["parameter_grounding"] if row["token"] == "press"
    )
    assert press["anchors"][0]["pixel_xy"] == [59.1, 50.0]


def test_out_of_frame_affordance_has_no_fabricated_anchor(tmp_path):
    prefix, operators = _episode(tmp_path, point_outside=True)
    result = ground_scene(tmp_path, prefix, operators)
    press = next(
        row for row in result["parameter_grounding"] if row["token"] == "press"
    )
    assert press["anchors"] == []
    assert "press" in result["parameter_tokens"]["tag"]
    # Complete vocabulary exists independently of evidence availability.
    assert (
        '"point_evidence":"unavailable"' in result["public_objects"][0]["description"]
    )


def test_missing_articulation_link_is_explicit(tmp_path):
    prefix, operators = _episode(tmp_path, missing_link=True)
    result = ground_scene(tmp_path, prefix, operators)
    press = next(
        row for row in result["parameter_grounding"] if row["token"] == "press"
    )
    assert press["anchors"] == []
    assert press["unavailable_reasons"]


def test_legal_reference_needs_owner_specific_affordance_anchor(tmp_path):
    prefix, operators = _episode(tmp_path, point_outside=True)
    result = ground_scene(tmp_path, prefix, operators)
    obj = result["mapping"]["hidden_gold_role"]
    assert not action_has_grounding(
        dict(skill="PRESS", object=obj, parameter=dict(tag="press")), result
    )
    assert action_has_grounding(
        dict(
            skill="PLACE",
            object=obj,
            parameter=dict(target=obj, slot="unused_slot", cell=8),
        ),
        result,
    )
    assert not action_has_grounding(
        dict(
            skill="PLACE", object=obj, parameter=dict(target=obj, slot="missing_slot")
        ),
        result,
    )
    assert action_has_grounding(
        dict(skill="RESET_ARMS", object=None, parameter=None), result
    )


def test_remap_does_not_confuse_affordance_token_with_instance_label():
    action = dict(
        skill="INSERT",
        object="slot",
        parameter=dict(target="box", slot="slot", tag="press", cell=2),
    )
    result = remap_action(
        action, {"slot": "obj_slot", "box": "obj_box", "press": "obj_press"}
    )
    assert result == dict(
        skill="INSERT",
        object="obj_slot",
        parameter=dict(target="obj_box", slot="slot", tag="press", cell=2),
    )
    assert action["object"] == "slot"


def test_future_frame_is_rejected_before_private_read(tmp_path):
    prefix, operators = _episode(tmp_path)
    prefix["frames"][0]["step_id"] = 1
    with pytest.raises(ProcessContractError, match="future_frame"):
        ground_scene(tmp_path, prefix, operators)


def test_truth_path_cannot_escape_episode(tmp_path):
    prefix, operators = _episode(tmp_path)
    path = tmp_path / "private/process_trace/step-000000.json"
    frame = json.loads(path.read_text())
    frame["truth"]["path"] = "../outside.json"
    path.write_text(json.dumps(frame))
    with pytest.raises(ValueError, match="escaped_episode"):
        ground_scene(tmp_path, prefix, operators)


def test_public_anchor_budget_preserves_latest_point_set_and_history():
    anchors = [
        dict(step=0, camera="cam_head", point_index=0, pixel_xy=[10, 10]),
        dict(step=2, camera="cam_head", point_index=0, pixel_xy=[20, 30]),
        dict(step=2, camera="cam_head", point_index=1, pixel_xy=[40, 50]),
        dict(step=1, camera="cam_left_wrist", point_index=0, pixel_xy=[5, 7]),
        dict(step=2, camera="cam_right_wrist", point_index=0, pixel_xy=[80, 90]),
    ]
    before = copy.deepcopy(anchors)
    result = _public_anchors(anchors)
    assert len(result) == 3
    head = next(row for row in result if row["camera"] == "cam_head")
    assert head == dict(
        step=2,
        camera="cam_head",
        pixel_centroid_xy=[30.0, 40.0],
        pixel_bbox_xyxy=[20.0, 30.0, 40.0, 50.0],
        projected_point_count=2,
    )
    assert next(row for row in result if row["camera"] == "cam_left_wrist")["step"] == 1
    assert anchors == before


def test_private_point_evidence_survives_public_compression(tmp_path):
    prefix, operators = _episode(tmp_path)
    trace = tmp_path / "private/process_trace/step-000000.json"
    frame = json.loads(trace.read_text())
    frame["object_metadata"]["hidden_gold_role"]["metadata"]["passive"]["functional"][
        "unused_slot"
    ]["frame"] = [
        [0.2, 0, 0.1, 1, 0, 0, 0],
        [0.4, 0, 0.1, 1, 0, 0, 0],
        [0.4, 0.2, 0.1, 1, 0, 0, 0],
        [0.2, 0.2, 0.1, 1, 0, 0, 0],
    ]
    trace.write_text(json.dumps(frame))
    result = ground_scene(tmp_path, prefix, operators)
    slot = next(
        row for row in result["parameter_grounding"] if row["token"] == "unused_slot"
    )
    assert len(slot["anchors"]) == 12
    compressed = _public_anchors(slot["anchors"])
    assert len(compressed) == 3
    assert all(row["projected_point_count"] == 4 for row in compressed)
    assert "not a single functional point" in result["public_objects"][0]["description"]
