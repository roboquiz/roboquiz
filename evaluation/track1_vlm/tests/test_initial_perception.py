"""Independent current-scene geometry, observation and A scoring regressions."""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from agentbench.initial_perception import compile_perception_reference
from agentbench.initial_scene import SceneFactMissing, SceneFacts
from agentbench.storage import fingerprint
from agentbench.structured_protocol import RUNTIME_VERSION, export_runtime_question
from agentbench.structured_reference import compile_item
from agentbench.structured_scoring import grade_structured_item


class PoisonedItem(dict):
    def __getitem__(self, key):
        if key in {
            "reference",
            "structured_reference",
            "exempt_objects",
            "exempt_tokens",
        }:
            raise AssertionError("Historical answer or exemption was accessed")
        return super().__getitem__(key)

    def get(self, key, *args):
        if key in {
            "reference",
            "structured_reference",
            "exempt_objects",
            "exempt_tokens",
        }:
            raise AssertionError("Historical answer or exemption was accessed")
        return super().get(key, *args)


def measured_object(category, xyz, *, index=0, extents=(0.04, 0.04, 0.04), **traits):
    x, y, z = xyz
    vertices = [
        [a * extents[0] / 2, b * extents[1] / 2, c * extents[2] / 2]
        for a in (-1, 1)
        for b in (-1, 1)
        for c in (-1, 1)
    ]
    return dict(
        kind="Rigid",
        category=category,
        category_idx=index,
        pose=[x, y, z, 1, 0, 0, 0],
        center_m=[x, y, z],
        center_verified=True,
        scale=[1, 1, 1],
        metadata={
            "geometry": {
                "aligned_bbox": {"extents": list(extents), "vertices": vertices},
                "oriented_bbox": {"vertices": deepcopy(vertices)},
            }
        },
        semantic={"kind": category, **traits},
        verified_semantic_traits=list(traits),
    )


def current_scene(task, objects):
    """Use production SceneFacts math without file, SDK or provider setup."""
    scene = SceneFacts.__new__(SceneFacts)
    scene.task_name, scene.instruction = task, "fixture current instruction"
    scene.objects = deepcopy(objects)
    scene.queried_traits, scene.queried_capabilities = set(), set()
    scene.visual, scene.visual_receipt = {}, {}
    scene.snapshot = SimpleNamespace(
        public={
            "instruction": scene.instruction,
            "images": [{"view": "cam_head", "sha256": "a" * 64}],
            "measurements": {
                "cameras": {
                    "cam_head": {
                        "image_shape_hwc": [200, 200, 3],
                        "intrinsic_matrix": [[100, 0, 100], [0, 100, 100], [0, 0, 1]],
                        "T_environment_camera_opencv": np.eye(4).tolist(),
                    }
                }
            },
        },
        private={
            "layout": {
                "Table": {
                    "default_ori": [1, 0, 0, 0],
                    "default_pos": [0, 0, 0.7],
                    "scale": [1, 1, 0.2],
                }
            }
        },
    )
    scene.visual_review = {
        "questions": {
            "independent_current_observations": {
                "observations": [
                    dict(label=label, view="cam_head", trait=trait, value=True)
                    for label in objects
                    for trait in ("visible", "readable")
                ]
            }
        }
    }
    scene.frame, scene.measured_truth = {}, {}
    return scene


def item(task, suffix, scoring_type):
    return PoisonedItem(
        task_name=task,
        dimension="A",
        question_id=f"{task}.revised.{suffix}",
        scoring_type=scoring_type,
        instance_id="independent_fixture",
        layout_id=1,
        aggregation_group=task,
    )


def compile_scene(scene, suffix, scoring_type):
    header = item(scene.task_name, suffix, scoring_type)
    rules = json.loads(
        (
            Path(__file__).resolve().parents[1]
            / "src/agentbench/data/initial_perception_rules.v1.json"
        ).read_text()
    )
    public = {"question_en": rules["questions"][header["question_id"]]["question_en"]}
    generated = compile_perception_reference(scene, header, public)
    return compile_item(
        {
            **header,
            **generated,
            "truth_mode": "runtime",
            "eligibility": {"status": "eligible"},
        }
    )


def grade(row, answer):
    return grade_structured_item(
        row,
        {
            "instance_id": row["instance_id"],
            "status": "normal",
            "answer_text": json.dumps(answer),
        },
    )


def exact_answer(row):
    kind, ref = row["scoring_type"], row["reference"]
    if kind == "scalar_exact":
        return {"count": ref["value"]}
    if kind == "enum_exact":
        return {"value": ref["value"]}
    if kind in {"multiset_f1", "sequence_pairs", "equation_tokens"}:
        field = {
            "multiset_f1": "values",
            "sequence_pairs": "order",
            "equation_tokens": "tokens",
        }[kind]
        return {field: deepcopy(ref.get("sequences", ref.get("value")))}
    if kind == "point3d_2cm":
        inventory = {
            o["id"]: o["selector"]
            for o in row["structured_reference"]["point_inventory"]
        }
        return {
            "frame": "environment_origin",
            "objects": [
                {
                    "object": deepcopy(inventory[o["id"]]),
                    "center_m": deepcopy(o["center_m"]),
                }
                for o in ref["objects"]
            ],
        }
    return {"facts": deepcopy(row["structured_reference"]["facts"])}


def wrong_answer(row):
    answer = exact_answer(row)
    if "count" in answer:
        answer["count"] += 1
    elif "value" in answer:
        answer["value"] = "unsupported_wrong_value"
    elif "facts" in answer:
        for fact in answer["facts"]:
            fact["value"] = "unsupported_wrong_value"
    elif "objects" in answer:
        for obj in answer["objects"]:
            obj["center_m"][0] += 0.03
    else:
        field = next(iter(answer))
        if answer[field] and isinstance(answer[field][0], list):
            answer[field] = [
                ["unsupported_wrong_value"] * len(group) for group in answer[field]
            ]
        else:
            answer[field] = ["unsupported_wrong_value"] * len(answer[field])
    return answer


def test_projection_uses_current_camera_frame_and_pose_for_direction_and_target():
    scene = current_scene(
        "insert_tubes",
        {
            "tube0": measured_object("test_tube", (-0.4, 0, 1)),
            "tube1": measured_object("test_tube", (0.4, 0, 1)),
            "slot": measured_object("test_tube_slot", (0, 0.5, 1)),
        },
    )
    result = compile_scene(scene, "tube_center", "point3d_2cm")
    assert result["reference"]["objects"][0]["id"] == "tube1"
    assert result["reference"]["objects"][0]["center_m"] == [0.4, 0, 1]
    assert (
        compile_scene(scene, "tube_relative_position", "enum_exact")["reference"][
            "value"
        ]
        == "right"
    )
    scene.snapshot.public["measurements"]["cameras"]["cam_head"][
        "T_environment_camera_opencv"
    ] = [[-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    result = compile_scene(scene, "tube_center", "point3d_2cm")
    assert result["reference"]["objects"][0]["id"] == "tube0"
    assert grade(result, exact_answer(result))["score"] == 1
    assert grade(result, wrong_answer(result))["score"] < 1
    scene.objects["tube0"]["pose"][0] = scene.objects["tube0"]["center_m"][0] = 0.8
    assert (
        compile_scene(scene, "tube_center", "point3d_2cm")["reference"]["objects"][0][
            "id"
        ]
        == "tube1"
    )


def test_two_pixel_ambiguity_does_not_fabricate_left_right():
    scene = current_scene(
        "insert_key",
        {
            "key": measured_object("key", (0, 0, 1)),
            "slot": measured_object("key_slot", (0.01, 0, 1)),
        },
    )
    with pytest.raises(SceneFactMissing, match="within_2px"):
        compile_scene(scene, "key_relative_position", "enum_exact")


def test_current_digit_count_readability_and_values_are_independent_of_old_gold():
    scene = current_scene(
        "arrange_largest_number",
        {
            "digit0": measured_object("number", (-0.4, 0, 1), index=2, digit=2),
            "digit1": measured_object("number", (0, 0, 1), index=7, digit=7),
            "digit2": measured_object("number", (0.4, 0, 1), index=9, digit=9),
        },
    )
    observation = scene.visual_review["questions"]["independent_current_observations"][
        "observations"
    ]
    next(o for o in observation if o["label"] == "digit1" and o["trait"] == "readable")[
        "value"
    ] = False
    count = compile_scene(scene, "total_digit_count", "scalar_exact")
    values = compile_scene(scene, "visible_digit_values", "multiset_f1")
    coords = compile_scene(scene, "visible_digit_positions", "point3d_2cm")
    assert count["reference"]["value"] == 3
    assert values["reference"]["value"] == [2, 9]
    assert values["reference"]["exempt_tokens"] == [7]
    assert {o["id"] for o in coords["reference"]["objects"]} == {"digit0", "digit2"}
    assert {o["id"] for o in coords["reference"]["exempt_objects"]} == {"digit1"}
    scene.objects.pop("digit1")
    scene.objects["digit0"]["category_idx"] = 4
    scene.objects["digit0"]["semantic"]["digit"] = 4
    assert (
        compile_scene(scene, "total_digit_count", "scalar_exact")["reference"]["value"]
        == 2
    )
    assert compile_scene(scene, "visible_digit_values", "multiset_f1")["reference"][
        "value"
    ] == [4, 9]
    for row in (count, values, coords):
        assert grade(row, exact_answer(row))["score"] == 1
        assert grade(row, wrong_answer(row))["score"] < 1


def test_current_mug_reference_is_nearest_on_left_of_image_centre():
    scene = current_scene(
        "hang_mugs",
        {
            "near": measured_object("mug", (-0.08, 0, 1), handle_visible=True),
            "far": measured_object("mug", (-0.5, 0, 1), handle_visible=False),
            "right": measured_object("mug", (0.4, 0, 1), handle_visible=False),
        },
    )
    assert (
        compile_scene(scene, "visible_handle", "enum_exact")["reference"]["value"]
        == "yes"
    )
    scene.objects["near"]["pose"][0] = scene.objects["near"]["center_m"][0] = 0.3
    assert (
        compile_scene(scene, "visible_handle", "enum_exact")["reference"]["value"]
        == "no"
    )


def test_physical_size_order_uses_geometry_and_live_scale_not_asset_index():
    scene = current_scene(
        "sort_nesting_dolls_by_size",
        {
            "a": measured_object(
                "matryoshka_dolls", (-0.4, 0, 1), index=4, extents=(0.02, 0.02, 0.03)
            ),
            "b": measured_object(
                "matryoshka_dolls", (0, 0, 1), index=3, extents=(0.03, 0.03, 0.04)
            ),
            "c": measured_object(
                "matryoshka_dolls", (0.4, 0, 1), index=2, extents=(0.04, 0.04, 0.05)
            ),
        },
    )
    first = compile_scene(scene, "extreme_sizes", "binding_units")
    assert [f["value"] for f in first["structured_reference"]["facts"]] == [1, 3]
    scene.objects["a"]["scale"] = [10, 10, 10]
    changed = compile_scene(scene, "extreme_sizes", "binding_units")
    assert [f["value"] for f in changed["structured_reference"]["facts"]] == [2, 1]
    assert grade(changed, exact_answer(changed))["score"] == 1
    assert grade(changed, wrong_answer(changed))["score"] < 1


def test_boolean_scalar_contract_and_typed_fact_do_not_confuse_truth_with_strings():
    scene = current_scene(
        "hang_mugs", {"mug": measured_object("mug", (-0.2, 0, 1), handle_visible=True)}
    )
    scalar = compile_scene(scene, "visible_handle", "enum_exact")
    assert grade(scalar, {"value": True})["score"] == 1
    assert grade(scalar, {"value": False})["score"] == 0
    scene = current_scene(
        "push_T",
        {
            "t": measured_object("t", (-0.02, 0, 1)),
            "target_t": measured_object("t_cushion", (0.02, 0, 1)),
        },
    )
    units = compile_scene(scene, "initial_relation", "structured_semantic_units")
    assert units["structured_reference"]["facts"][1]["value"] is False
    answer = exact_answer(units)
    assert grade(units, answer)["score"] == 1
    answer["facts"][1]["value"] = "false"
    assert grade(units, answer)["score"] < 1


def test_explicit_runtime_selector_accepts_public_kind_and_rejects_bool_digit():
    scene = current_scene(
        "arrange_largest_number",
        {
            "digit0": measured_object("number", (0, 0, 1), index=1, digit=1),
        },
    )
    row = compile_scene(scene, "visible_digit_positions", "point3d_2cm")
    correct = exact_answer(row)
    assert grade(row, correct)["score"] == 1
    correct["objects"][0]["object"]["digit"] = True
    # A bool never binds digit 1 by name; since 2026-10-19 the point is paired
    # by position instead (the question asks for positions), so it still scores.
    graded = grade(row, correct)
    assert graded["bound_by_position"] == 1 and graded["score"] == 1
    correct["objects"][0]["center_m"] = [0.5, 0.5, 1.0]
    assert grade(row, correct)["score"] == 0
    # A unique public category name remains legal without copying private IDs.
    scene = current_scene(
        "insert_key", {"arbitrary_private_label": measured_object("key", (0, 0, 1))}
    )
    row = compile_scene(scene, "key_center", "point3d_2cm")
    correct = exact_answer(row)
    correct["objects"][0]["object"] = "key"
    assert grade(row, correct)["score"] == 1


def test_a_contract_drift_is_rejected_before_truth_generation():
    scene = current_scene(
        "insert_key", {"key": measured_object("key", (0, 0, 1), color="blue")}
    )
    header = item(scene.task_name, "object_category", "enum_exact")
    rules = json.loads(
        (
            Path(__file__).resolve().parents[1]
            / "src/agentbench/data/initial_perception_rules.v1.json"
        ).read_text()
    )
    public = {"question_en": rules["questions"][header["question_id"]]["question_en"]}
    assert (
        compile_perception_reference(scene, header, public)["reference"]["value"]
        == "key"
    )
    with pytest.raises(SceneFactMissing, match="question_contract"):
        compile_perception_reference(
            scene, header, {"question_en": "What is the colour of the key?"}
        )
    header["scoring_type"] = "scalar_exact"
    with pytest.raises(SceneFactMissing, match="question_contract"):
        compile_perception_reference(scene, header, public)


def test_current_six_pad_equation_and_missing_pad_are_measured_not_old_tokens():
    scene = current_scene(
        "solve_equation",
        {
            **{
                f"mat{i}": measured_object("cube_cushion", (-0.5 + i * 0.2, 0, 1))
                for i in range(6)
            },
            "t0": measured_object("number", (-0.5, 0, 1.04), index=8, symbol="8"),
            "t1": measured_object("plus", (-0.3, 0, 1.04), symbol="+"),
            "t2": measured_object("number", (-0.1, 0, 1.04), index=7, symbol="7"),
            "t3": measured_object("equal", (0.1, 0, 1.04), symbol="="),
            "t5": measured_object("number", (0.5, 0, 1.04), index=5, symbol="5"),
            "spare1": measured_object("number", (0.3, 0.5, 1.04), index=1, symbol="1"),
        },
    )
    row = compile_scene(scene, "displayed_equation", "equation_tokens")
    assert row["reference"]["value"] == ["8", "+", "7", "=", "?", "5"]
    assert grade(row, exact_answer(row))["score"] == 1
    point = compile_scene(scene, "empty_equation_pad_center", "point3d_2cm")
    assert point["reference"]["objects"][0]["id"] == "mat4"
    scene.objects["t0"]["semantic"]["symbol"] = "9"
    assert (
        compile_scene(scene, "displayed_equation", "equation_tokens")["reference"][
            "value"
        ][0]
        == "9"
    )


def test_current_inserted_tube_uses_real_native_geometry_and_can_be_returned_to_table():
    import math

    scene = current_scene(
        "insert_tubes",
        {
            "tube0": measured_object(
                "test_tube", (0, 0, 0.85), extents=(0.01, 0.1, 0.01)
            ),
            "slot": measured_object(
                "test_tube_slot", (0, 0, 0.85), extents=(0.2, 0.2, 0.08)
            ),
        },
    )
    scene.objects["tube0"]["pose"][3:] = [math.sqrt(0.5), math.sqrt(0.5), 0, 0]

    def refresh_capture():
        scene.frame = {
            "native_step_id": 0,
            "object_metadata": {
                label: {"metadata": deepcopy(obj["metadata"]), "kind": "Rigid"}
                for label, obj in scene.objects.items()
            },
            "reward_state": {},
            "object_states": {},
        }
        scene.measured_truth = {
            "objects": {
                label: {
                    "exists": True,
                    "pose": deepcopy(obj["pose"]),
                    "pose_world": deepcopy(obj["pose"]),
                }
                for label, obj in scene.objects.items()
            },
            "other_objects": {},
            "environment_origin_world": [0, 0, 0],
        }

    refresh_capture()
    first = compile_scene(scene, "tube_initial_state", "object_fact_units")
    assert first["structured_reference"]["facts"][0]["value"] == "inserted_in_rack"
    assert grade(first, exact_answer(first))["score"] == 1
    assert grade(first, wrong_answer(first))["score"] < 1
    scene.objects["tube0"]["pose"][0] = scene.objects["tube0"]["center_m"][0] = 0.4
    refresh_capture()
    second = compile_scene(scene, "tube_initial_state", "object_fact_units")
    assert (
        second["structured_reference"]["facts"][0]["value"] == "on_table_not_inserted"
    )


def test_asset_semantic_record_applies_on_matching_asset_identity(monkeypatch):
    import agentbench.initial_scene as module

    scene = current_scene(
        "fold_clothes", {"garment": measured_object("Top_Long", (0, 0, 1), index=3)}
    )
    scene.objects["garment"]["kind"] = "Garment"
    registry = dict(
        schema="agentbench.initial-asset-semantics.v1",
        assets=[
            dict(
                kind="Garment",
                category="Top_Long",
                category_idx=3,
                metadata_fingerprint=fingerprint(scene.objects["garment"]["metadata"]),
                traits={"color": "pink"},
                evidence=[],
            )
        ],
    )
    real_read = module.read_json
    monkeypatch.setattr(
        module,
        "read_json",
        lambda path: (
            deepcopy(registry)
            if Path(path).name == "initial_asset_semantics.v1.json"
            else real_read(path)
        ),
    )
    # Asset identity fixes appearance; no per-image review is required.
    scene._populate_semantics()
    assert scene.trait("garment", "color") == "pink"
    changed = current_scene(
        "fold_clothes", {"garment": measured_object("Top_Long", (0, 0, 1), index=3)}
    )
    changed.objects["garment"]["kind"] = "Garment"
    changed.objects["garment"]["metadata"]["changed_current_geometry"] = True
    changed._populate_semantics()
    with pytest.raises(SceneFactMissing, match="trait_missing"):
        changed.trait("garment", "color")


OFFLINE_ROOT = (
    Path(__file__).resolve().parents[3]
    / "agentbench-initial-dynamic-20261014/offline-25"
)
OFFLINE_A = [
    row
    for path in sorted(OFFLINE_ROOT.glob("*.items.json"))
    for row in json.loads(path.read_text())
    if row["dimension"] == "A"
]


@pytest.mark.parametrize(
    "row",
    OFFLINE_A or [None],
    ids=[row["question_id"] for row in OFFLINE_A] or ["actual-captures-unavailable"],
)
def test_real_current_25_a_truth_roundtrips_public_v2_schema_and_rejects_wrong_answer(
    row,
):
    if row is None:
        pytest.skip(
            "Actual 25 captures are acceptance artifacts, not a simulator dependency"
        )
    assert row["truth_status"] == "verified"
    assert row["structured_reference"]["version"] == RUNTIME_VERSION
    answer = exact_answer(row)
    public = export_runtime_question({}, row["scoring_type"])
    schema = public["answer_schema"]
    assert set(schema["required"]) <= set(answer) <= set(schema["properties"])
    assert grade(row, answer)["score"] == 1
    assert grade(row, wrong_answer(row))["score"] < 1


def test_task_initial_state_facts_apply_by_task_and_selector():
    garment = measured_object("Top_Long", (0, 0, 1), index=9)
    garment["kind"] = "Garment"
    scene = current_scene("fold_clothes", {"target": garment})
    scene._apply_state_facts()
    assert scene.trait("target", "folding_state") == "spread out"
    box_scene = current_scene(
        "pack_objects_into_box",
        {
            "box": measured_object("box", (0, 0, 1)),
            "shoe": measured_object("shoe", (0.1, 0, 1)),
        },
    )
    box_scene._apply_state_facts()
    assert box_scene.trait("box", "opening_state") == "open"
    assert "opening_state" not in box_scene.objects["shoe"]["semantic"]
    mugs = current_scene("hang_mugs", {"mug0": measured_object("mug", (0, 0, 1))})
    mugs._apply_state_facts()
    assert mugs.trait("mug0", "handle_visible") is True
    other = current_scene("stack_bowls", {"bowl0": measured_object("bowl", (0, 0, 1))})
    other._apply_state_facts()
    assert set(other.objects["bowl0"]["semantic"]) == {"kind"}
