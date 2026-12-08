"""Measured-reset B/C contracts: no previous gold or model/simulator calls."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from agentbench.initial_scene import SceneFactMissing
from agentbench.initial_task_rules import compile_task_reference, load_task_rules
from agentbench.instructions import load_table, model_instruction
from agentbench.structured_reference import compile_item
from agentbench.structured_protocol import (
    VERSION,
    RUNTIME_VERSION,
    export_runtime_question,
)
from agentbench.structured_scoring import grade_structured_item


class PoisonedItem(dict):
    def __getitem__(self, key):
        if key in {"reference", "structured_reference"}:
            raise AssertionError("Previous gold was accessed")
        return super().__getitem__(key)

    def get(self, key, *args):
        if key in {"reference", "structured_reference"}:
            raise AssertionError("Previous gold was accessed")
        return super().get(key, *args)


class FakeScene:
    def __init__(self, task, objects=None, instruction=None):
        rules = load_task_rules()
        self.task_name = task
        self.objects = deepcopy(objects or {})
        registered = model_instruction(task, self.objects)
        self.instruction = instruction or (
            registered["text"]
            if registered is not None
            else rules["tasks"][task]["instructions"][0]
        )
        self.registration = {}
        self.task_state = {}
        self.source_proof = {
            "task_source_sha256": rules["tasks"][task]["source_sha256"],
            "snapshot_sha256": "a" * 64,
            "measured_truth_sha256": "b" * 64,
        }
        self.snapshot = SimpleNamespace(public={"instruction": self.instruction})

    def labels(self, *, prefix=None, category=None, kind=None):
        categories = [category] if isinstance(category, str) else category
        return [
            label
            for label, obj in sorted(self.objects.items())
            if (prefix is None or label.startswith(prefix))
            and (not categories or obj["category"] in categories)
            and (kind is None or obj.get("kind") == kind)
        ]

    def head_order(self, labels, axis=0):
        return sorted(labels, key=lambda label: self.objects[label]["pose"][axis])

    def trait(self, label, name):
        try:
            return self.objects[label]["semantic"][name]
        except KeyError:
            raise SceneFactMissing("unknown_trait", labels=[label]) from None

    def pose(self, label):
        return self.objects[label]["pose"][:]

    def relative(self, a, b, axis="x"):
        index = 0 if axis == "x" else 1
        return (
            ("left" if self.pose(a)[index] < self.pose(b)[index] else "right")
            if axis == "x"
            else ("above" if self.pose(a)[index] < self.pose(b)[index] else "below")
        )

    def visible_labels(self, labels, view="any", readable=False):
        return [
            label
            for label in labels
            if self.objects[label].get("readable" if readable else "visible", True)
        ]

    def predicate(self, name, args):
        cell = self.objects[args["label_A"]]["semantic"].get("cell")
        if name == "is_A_point_above_B_point_by_z_range":
            return cell is not None
        if name == "is_A_xy_close_to_B_support_point":
            assert args["threshold"] == 0.05
            return cell == int(args["B_tag"].split("/")[-1])
        raise SceneFactMissing("fixture_unknown_predicate")


def obj(category, index=0, x=0, **traits):
    return {
        "kind": "Rigid",
        "category": category,
        "category_idx": index,
        "pose": [x, 0, 0.8, 1, 0, 0, 0],
        "scale": [1, 1, 1],
        "metadata": {},
        "semantic": {"kind": category, **traits},
    }


def item_and_public(qid, scene):
    rule = load_task_rules()["questions"][qid]
    item = PoisonedItem(
        task_name=scene.task_name,
        question_id=qid,
        dimension=rule["dimension"],
        scoring_type=rule["scoring_type"],
    )
    return item, {
        "public_instruction_en": scene.instruction,
        "question_en": rule["question_en"],
    }


def test_fixed_rule_does_not_access_old_gold_and_checks_source():
    scene = FakeScene("build_tower")
    item, public = item_and_public("build_tower.revised.board_support", scene)
    result = compile_task_reference(scene, item, public)
    assert result["reference"]["required_units"][0]["canonical_fact"] == {
        "slot": "support_relation",
        "subject": "support_blocks",
        "value": "below",
    }
    scene.source_proof["task_source_sha256"] = "0" * 64
    with pytest.raises(SceneFactMissing, match="source"):
        compile_task_reference(scene, item, public)


def test_press_reference_changes_with_current_cards():
    scene = FakeScene(
        "press_by_number",
        {
            "num0": obj("number_card", 3, -1, digit=3),
            "num1": obj("number_card", 5, 1, digit=5),
        },
    )
    item, public = item_and_public("press_by_number.revised.press_requirements", scene)
    first = compile_task_reference(scene, item, public)
    facts = [u["canonical_fact"] for u in first["reference"]["required_units"]]
    assert [f["value"] for f in facts[:2]] == [3, 5]
    scene.objects["num0"]["category_idx"] = 7
    scene.objects["num0"]["semantic"]["digit"] = 7
    second = compile_task_reference(scene, item, public)
    assert second["reference"] != first["reference"]
    assert first["requirements"]["readable"] == [
        {"label": "num0", "view": "any"},
        {"label": "num1", "view": "any"},
    ]


def scene_for(task):
    objects = {}
    instruction = None
    if task == "arrange_largest_number":
        objects = {
            f"digit_{i}": obj("number", value, i, digit=value)
            for i, value in enumerate([4, 8, 2, 6])
        }
        objects.update({f"mat_{i}": obj("cube_cushion", 0, i) for i in range(4)})
    elif task == "build_tower":
        objects = {f"block{i}": obj("wooden_block", i, i) for i in range(8)}
    elif task == "classify_objects_by_language":
        categories = ["watch", "pepper", "wooden_toy"]
        objects = {
            f"cat{i}_0": obj(category, 0, i, kind=category)
            for i, category in enumerate(categories)
        }
        objects.update(
            {
                f"basket{i}": obj("basket", i, i, color=color)
                for i, color in enumerate(["white", "blue", "red"])
            }
        )
    elif task == "cover_blocks":
        objects = {
            color: obj("cube", i, i, color=color)
            for i, color in enumerate(["blue", "red", "green"])
        }
    elif task == "fold_clothes":
        objects = {"clothes": {**obj("Top_Long", 9), "kind": "Garment"}}
    elif task == "hang_mugs":
        objects = {
            f"mug{i}": obj("mug", i, i, color=color)
            for i, color in enumerate(["red", "blue", "green"])
        }
    elif task == "imitate_sorting_sequence":
        for group in ("aim", "t"):
            objects.update(
                {
                    f"{group}{i}": obj(category, i, i, kind=category)
                    for i, category in enumerate(
                        ["watch", "phone", "toy_car", "figurine", "camera"]
                    )
                }
            )
    elif task == "insert_key":
        objects = {"key": obj("key"), "slot": obj("key_slot")}
    elif task == "insert_tubes":
        objects = {f"tube{i}": obj("test_tube", 0, i) for i in range(3)}
        objects["slot"] = obj("test_tube_slot")
    elif task == "make_toast":
        objects = {f"bread_{i}": obj("bread_slice", 0, i) for i in range(4)}
        objects.update(toaster=obj("toaster"), bread_shelf=obj("bread_shelf"))
    elif task == "pack_objects_into_box":
        objects = {
            label: obj(label, 0, i)
            for i, label in enumerate(["car", "hammer", "shoe", "electric_toothbrush"])
        }
        objects["box"] = obj("box")
    elif task == "pick_from_conveyor_by_image":
        objects = {"basket": obj("basket"), "photo": obj("photo")}
    elif task == "play_stacking_toy":
        objects = {
            f"block{i}": obj("stackingblocks", index, i)
            for i, index in enumerate([2, 2, 2, 2, 1, 1, 1, 0, 0, 3])
        }
        objects["stack_base"] = obj("stack_base")
    elif task == "play_tic_tac_toe":
        objects = {f"player_piece{i}": obj("piece", 0, i) for i in range(5)}
        objects.update({f"opponent_piece{i}": obj("piece", 1, i) for i in range(4)})
        objects["checkerboard"] = obj("checkerboard")
    elif task == "plug_in_charger":
        objects = {"charger": obj("charger"), "socket": obj("socket")}
    elif task == "pour_by_language":
        bc, rc = ["red", "turquoise", "violet"], ["white", "brown", "black"]
        objects = {
            f"bottle_{i}": obj("wine_bottle", i, i, color=color)
            for i, color in enumerate(bc)
        }
        palette = {"black": 0, "white": 1, "brown": 2}
        objects.update(
            {
                f"bowl_{i}": obj("wine_bowl", palette[color], i, color=color)
                for i, color in enumerate(rc)
            }
        )
    elif task == "pour_liquid_into_cup":
        objects = {"bottle": obj("bottle", 0, -1), "cup": obj("mug", 0, 1)}
    elif task == "press_by_number":
        objects = {
            "num0": obj("number_card", 3, -1, digit=3),
            "num1": obj("number_card", 5, 1, digit=5),
        }
    elif task == "push_T":
        objects = {"t": obj("t"), "target_t": obj("t_cushion")}
    elif task == "put_bottles_into_dustbin":
        objects = {
            f"bottle{i}": obj("bottle", i, i, color=color)
            for i, color in enumerate(["pink", "white", "green", "brown"])
        }
        objects["dustbin"] = obj("dustbin", 0, -1)
    elif task == "solve_equation":
        objects = {f"mat{i}": obj("pad", 0, i) for i in range(5)}
        objects.update(
            t1=obj("minus", 0, 1, symbol="-"),
            t2=obj("number", 7, 2, symbol="7"),
            t3=obj("equal", 0, 3, symbol="="),
            t4=obj("number", 1, 4, symbol="1"),
        )
    elif task == "sort_nesting_dolls_by_size":
        objects = {f"doll{i}": obj("doll", i, i) for i in range(5)}
        for i, rank in enumerate([2, 0, 4, 1, 3]):
            objects[f"doll{i}"]["metadata"] = {
                "geometry": {
                    "aligned_bbox": {
                        "extents": [
                            0.02 + rank * 0.01,
                            0.02 + rank * 0.01,
                            0.05 + rank * 0.02,
                        ]
                    }
                }
            }
    elif task == "stack_bowls":
        objects = {f"bowl{i}": obj("bowl", 7, i) for i in range(3)}
    elif task == "store_tools_in_toolbox":
        objects = {
            label: obj(label, 0, i)
            for i, label in enumerate(
                ["hammer", "pliers", "wrench", "tape_measure", "toolbox"]
            )
        }
    elif task == "sweep_blocks":
        objects = {f"cube_{i}": obj("small_cube", 0, i) for i in range(3)}
        objects.update(broom=obj("broom"), broom_shovel=obj("broom_shovel"))
    scene = FakeScene(task, objects, instruction)
    if task in ("pack_objects_into_box", "play_stacking_toy"):
        target = "box" if task == "pack_objects_into_box" else "stack_base"
        labels = [label for label in scene.objects if label != target]
        scene.registration = {
            "check_list": [
                [
                    ["is_A_in_B", {"label_A": label, "label_B": target}]
                    for label in labels
                ]
            ]
        }
    return scene


@pytest.mark.parametrize("qid", list(load_task_rules()["questions"]))
def test_all_63_registered_task_questions_compile_fresh_valid_references(qid):
    rule = load_task_rules()["questions"][qid]
    scene = scene_for(rule["task_name"])
    item, public = item_and_public(qid, scene)
    result = compile_task_reference(scene, item, public)
    compiled = compile_item(
        {**item, "reference": result["reference"], "truth_mode": "runtime"}
    )
    assert compiled["structured_reference"]["version"] == RUNTIME_VERSION
    if rule["dimension"] == "C":
        assert compiled["structured_reference"]["variants"]
    else:
        assert result["reference"]
    assert result["provenance"]["snapshot_sha256"] == "a" * 64


def plan_item(scene):
    qid = next(
        qid
        for qid, row in load_task_rules()["questions"].items()
        if row["task_name"] == scene.task_name and row["dimension"] == "C"
    )
    item, public = item_and_public(qid, scene)
    result = compile_task_reference(scene, item, public)
    return compile_item(
        {
            **item,
            "reference": result["reference"],
            "truth_mode": "runtime",
            "instance_id": "fixture",
            "layout_id": 1,
            "aggregation_group": scene.task_name,
            "eligibility": {"status": "eligible"},
        }
    )


def answer_for_variant(item, index=0):
    nodes = item["structured_reference"]["variants"][index]["nodes"]
    return {
        "steps": [
            {
                k: deepcopy(n[k])
                for k in ("id", "action", "object", "goal", "parameters")
            }
            for n in nodes
        ],
        "dependencies": deepcopy(
            item["structured_reference"]["variants"][index]["edges"]
        ),
        "order": "parallel",
    }


def grade(item, answer):
    import json

    return grade_structured_item(
        item,
        {
            "instance_id": "fixture",
            "status": "normal",
            "answer_text": json.dumps(answer),
        },
    )


@pytest.mark.parametrize(
    "task,key",
    [
        ("press_by_number", "count"),
        ("arrange_largest_number", "key"),
        ("arrange_largest_number", "direction"),
    ],
)
def test_v2_omitted_semantic_parameters_cannot_receive_full_score(task, key):
    item = plan_item(scene_for(task))
    answer = answer_for_variant(item)
    assert grade(item, answer)["score"] == 1
    for row in answer["steps"]:
        row["parameters"].pop(key, None)
    assert grade(item, answer)["score"] < 1


def test_press_uses_two_confirmations_and_rejects_original_conflicting_instruction():
    scene = scene_for("press_by_number")
    item = plan_item(scene)
    nodes = item["structured_reference"]["variants"][0]["nodes"]
    assert [n["goal"] for n in nodes] == [
        "card_count",
        "confirm",
        "card_count",
        "confirm",
        "arm_home",
    ]
    original = load_table()["tasks"][scene.task_name]["native"]
    scene.instruction = original
    qid = "press_by_number.revised.press_requirements"
    source, public = item_and_public(qid, scene)
    with pytest.raises(SceneFactMissing, match="instruction"):
        compile_task_reference(scene, source, public)


def test_conveyor_plan_uses_current_instruction_lift_and_no_future_target():
    scene = scene_for("pick_from_conveyor_by_image")
    first = plan_item(scene)
    scene.task_state["future_target"] = "private_hidden_gold"
    second = plan_item(scene)
    assert first["reference"] == second["reference"]
    nodes = first["structured_reference"]["variants"][0]["nodes"]
    assert nodes[0]["action"] == "lift"
    assert nodes[0]["parameters"] == {
        "height_delta_m": 0.08,
        "comparison": "greater_than",
    }
    assert "private_hidden_gold" not in str(first)
    assert grade(first, answer_for_variant(first))["score"] == 1


def test_every_current_bowl_base_and_bread_pair_is_a_coherent_alternative():
    bowls = plan_item(scene_for("stack_bowls"))
    assert len(bowls["structured_reference"]["variants"]) == 3
    assert all(
        grade(bowls, answer_for_variant(bowls, i))["score"] == 1 for i in range(3)
    )
    bread = plan_item(scene_for("make_toast"))
    assert len(bread["structured_reference"]["variants"]) == 6
    assert all(
        grade(bread, answer_for_variant(bread, i))["score"] == 1 for i in range(6)
    )
    wrong = answer_for_variant(bread)
    for row in wrong["steps"]:
        if row["goal"] == "toaster_slot":
            row["object"]["head_index"] = 999
    assert grade(bread, wrong)["score"] < 1


def test_runtime_export_is_separate_from_unchanged_v1_protocol():
    question = export_runtime_question(
        {"question_en": "Give a plan."}, "C_plan_partial"
    )
    assert question["answer_protocol_version"] == RUNTIME_VERSION
    assert VERSION == "agentbench.structured-vqa.v1"
    assert "lift" in question["response_contract"]["actions"]
    assert "basket_above_initial_height" in question["response_contract"]["goals"]


def test_occupied_board_uses_current_head_image_numbering_not_native_index():
    scene = scene_for("play_tic_tac_toe")
    scene.objects["player_piece0"]["semantic"]["cell"] = 0
    scene.objects["checkerboard"]["pose"][3:] = [0, 0, 0, 1]
    from itertools import product

    points = list(product([-0.1, 0, 0.1], [-0.1, 0, 0.1]))
    scene.frame = {
        "object_metadata": {
            "checkerboard": {
                "kind": "Rigid",
                "instance_config": {},
                "metadata": {
                    "passive": {
                        "support": {
                            f"cell/{i}": {
                                "center": [[x, y, 0, 1, 0, 0, 0]],
                                "radius": [0.04],
                            }
                            for i, (x, y) in enumerate(points)
                        }
                    }
                },
            }
        },
        "object_states": {},
        "reward_state": {},
    }
    scene.measured_truth = {
        "objects": {
            "checkerboard": {
                "exists": True,
                "pose": scene.pose("checkerboard"),
                "pose_world": scene.pose("checkerboard"),
            }
        },
        "other_objects": {},
        "environment_origin_world": [0, 0, 0],
    }
    scene.snapshot.public["measurements"] = {
        "cameras": {
            "cam_head": {
                "T_environment_camera_opencv": [
                    [1, 0, 0, 0],
                    [0, 1, 0, 0],
                    [0, 0, 1, 0],
                    [0, 0, 0, 1],
                ],
                "intrinsic_matrix": [[100, 0, 50], [0, 100, 50], [0, 0, 1]],
            }
        }
    }
    item, public = item_and_public(
        "play_tic_tac_toe.revised.available_placement_cells", scene
    )
    result = compile_task_reference(scene, item, public)
    assert result["reference"]["value"] == list(range(1, 9))


def test_unknown_trait_does_not_reuse_previous_binding():
    scene = scene_for("classify_objects_by_language")
    scene.objects["basket1"]["semantic"].pop("color")
    item, public = item_and_public(
        "classify_objects_by_language.revised.category_basket_targets", scene
    )
    with pytest.raises(SceneFactMissing):
        compile_task_reference(scene, item, public)


def test_known_category_selector_matches_current_generic_inventory_role():
    item = plan_item(scene_for("pack_objects_into_box"))
    answer = answer_for_variant(item)
    assert grade(item, answer)["score"] == 1
    for row in answer["steps"]:
        if "category" in row["object"]:
            row["object"]["kind"] = row["object"].pop("category")
    assert grade(item, answer)["score"] == 1


def test_invalid_canonical_dag_and_stale_mirror_fail_before_inference():
    item = plan_item(scene_for("press_by_number"))
    ref = deepcopy(item["reference"])
    ref["canonical_plan"]["variants"][0]["edges"].append(["n5", "n1"])
    ref["variants"][0]["edges"].append(["n5", "n1"])
    with pytest.raises(ValueError):
        compile_item({**item, "reference": ref})
    ref = deepcopy(item["reference"])
    ref["variants"][0]["nodes"][0]["id"] = "different"
    with pytest.raises(ValueError, match="mirror"):
        compile_item({**item, "reference": ref})


def test_current_demo_native_labels_do_not_require_target_prefix_or_future_order():
    scene = scene_for("imitate_sorting_sequence")
    item, public = item_and_public(
        "imitate_sorting_sequence.revised.demonstration_correspondence", scene
    )
    result = compile_task_reference(scene, item, public)
    assert len(result["reference"]["required_units"]) == 5
    assert set(result["required_object_labels"]) == {
        f"{group}{i}" for group in ("aim", "t") for i in range(5)
    }
    first = plan_item(scene)
    scene.task_state["target_label"] = [[f"t{i}"] for i in reversed(range(5))]
    scene.task_state["aim_label"] = [[f"aim{i}"] for i in reversed(range(5))]
    assert first["reference"] == plan_item(scene)["reference"]


def test_pour_instruction_uses_current_native_palette_not_reviewer_synonym():
    scene = scene_for("pour_by_language")
    scene.objects["bottle_1"]["semantic"]["color"] = "cyan"
    scene.objects["bottle_2"]["semantic"]["color"] = "purple"
    item, public = item_and_public(
        "pour_by_language.revised.bottle_bowl_binding", scene
    )
    result = compile_task_reference(scene, item, public)
    facts = [unit["canonical_fact"] for unit in result["reference"]["required_units"]]
    assert [f["subject"]["color"] for f in facts] == ["red", "cyan", "purple"]
    scene.objects["bottle_0"]["category_idx"] = 2
    with pytest.raises(SceneFactMissing, match="instruction_scene_binding"):
        compile_task_reference(scene, item, public)


def test_doll_order_uses_measured_bbox_and_current_scale_without_size_trait():
    scene = scene_for("sort_nesting_dolls_by_size")
    item, public = item_and_public(
        "sort_nesting_dolls_by_size.revised.final_size_order", scene
    )
    assert compile_task_reference(scene, item, public)["reference"]["value"] == [
        2,
        4,
        1,
        5,
        3,
    ]
    scene.objects["doll1"]["scale"] = [4, 4, 4]
    second = compile_task_reference(scene, item, public)
    assert second["reference"]["value"] == [4, 1, 5, 3, 2]
    assert second["requirements"]["semantic"] == []
    scene.objects["doll1"]["metadata"] = {}
    with pytest.raises(SceneFactMissing, match="geometry_size_missing"):
        compile_task_reference(scene, item, public)


def test_empty_cells_use_real_interpreter_and_native_occupancy_radius():
    from itertools import product
    from agentbench.initial_scene import SceneFacts

    scene = scene_for("play_tic_tac_toe")
    cells = list(product([-0.1, 0, 0.1], [-0.1, 0, 0.1]))
    board_pose = scene.pose("checkerboard")
    scene.objects["player_piece0"]["pose"][:3] = [-0.06, -0.1, board_pose[2] + 0.01]
    scene.frame = {
        "native_step_id": 0,
        "object_metadata": {
            "checkerboard": {
                "kind": "Rigid",
                "instance_config": {},
                "metadata": {
                    "passive": {
                        "support": {
                            f"cell/{i}": {
                                "center": [[x, y, 0, 1, 0, 0, 0]],
                                "radius": [0.04],
                            }
                            for i, (x, y) in enumerate(cells)
                        }
                    }
                },
            }
        },
        "object_states": {},
        "reward_state": {},
    }
    scene.measured_truth = {
        "objects": {
            label: {
                "exists": True,
                "pose": scene.pose(label),
                "pose_world": scene.pose(label),
            }
            for label in scene.objects
        },
        "other_objects": {},
        "environment_origin_world": [0, 0, 0],
    }
    scene.snapshot.public["measurements"] = {
        "cameras": {
            "cam_head": {
                "T_environment_camera_opencv": [
                    [1, 0, 0, 0],
                    [0, 1, 0, 0],
                    [0, 0, 1, 0],
                    [0, 0, 0, 1],
                ],
                "intrinsic_matrix": [[100, 0, 50], [0, 100, 50], [0, 0, 1]],
            }
        }
    }
    scene.predicate = SceneFacts.predicate.__get__(scene)
    item, public = item_and_public(
        "play_tic_tac_toe.revised.available_placement_cells", scene
    )
    assert compile_task_reference(scene, item, public)["reference"]["value"] == list(
        range(2, 10)
    )
    scene.measured_truth["objects"]["player_piece0"]["pose"][2] = board_pose[2] + 0.03
    assert compile_task_reference(scene, item, public)["reference"]["value"] == list(
        range(1, 10)
    )


def test_dustbin_conditional_handover_variants_do_not_penalize_valid_choice():
    item = plan_item(scene_for("put_bottles_into_dustbin"))
    assert len(item["structured_reference"]["variants"]) == 16
    for index in (0, 1, 7, 15):
        assert grade(item, answer_for_variant(item, index))["score"] == 1


@pytest.mark.parametrize(
    "target",
    [{}, {"kind": "basket"}, {"kind": "basket", "color": "black", "position": "left"}],
)
def test_v2_mandatory_target_requires_all_current_binding_fields(target):
    item = plan_item(scene_for("classify_objects_by_language"))
    answer = answer_for_variant(item)
    assert grade(item, answer)["score"] == 1
    answer["steps"][0]["parameters"]["target"] = target
    assert grade(item, answer)["score"] < 1


def test_multiple_current_category_members_have_public_individual_ids_and_macros():
    scene = scene_for("classify_objects_by_language")
    for group, count in ((0, 2), (1, 3), (2, 2)):
        exemplar = scene.objects[f"cat{group}_0"]
        for i in range(1, count):
            obj_copy = deepcopy(exemplar)
            obj_copy["pose"][0] += i * 0.2
            scene.objects[f"cat{group}_{i}"] = obj_copy
    item = plan_item(scene)
    answer = answer_for_variant(item)
    placements = [row for row in answer["steps"] if row["action"] == "place"]
    assert [p["object"]["head_index"] for p in placements] == [1, 2, 1, 2, 3, 1, 2]
    correct = grade(item, answer)
    assert correct["score"] == 1
    assert correct["normalization"]["protocol"] == RUNTIME_VERSION
    duplicate = deepcopy(answer)
    duplicate["steps"][1]["object"] = deepcopy(duplicate["steps"][0]["object"])
    assert grade(item, duplicate)["score"] < 1
    missing = deepcopy(answer)
    omitted = missing["steps"].pop(1)["id"]
    missing["dependencies"] = [
        edge for edge in missing["dependencies"] if omitted not in edge
    ]
    assert grade(item, missing)["score"] < 1
    macro_steps, macro_edges = [], []
    for index, exemplar in enumerate((placements[0], placements[2], placements[5])):
        macro_id = f"all_category_{index}"
        macro_steps.append(
            {
                "id": macro_id,
                "action": "for_each",
                "object": {
                    "all": {
                        "kind": "task_object",
                        "category": exemplar["object"]["category"],
                    }
                },
                "parameters": {
                    "body": [
                        {
                            "id": "place",
                            "action": "place",
                            "object": {"var": "item"},
                            "goal": "inside_basket",
                            "parameters": deepcopy(exemplar["parameters"]),
                        }
                    ]
                },
            }
        )
        macro_edges.append([macro_id, "reset"])
    macro_steps.append(
        {
            "id": "reset",
            "action": "reset",
            "object": {"kind": "robot_arm"},
            "goal": "arm_home",
        }
    )
    macro = {"steps": macro_steps, "dependencies": macro_edges, "order": "parallel"}
    assert grade(item, macro)["score"] == 1


def test_historical_v1_normalization_protocol_remains_v1():
    item = {
        "instance_id": "fixture",
        "task_name": "build_tower",
        "layout_id": 1,
        "question_id": "build_tower.revised.material_count",
        "dimension": "A",
        "aggregation_group": "A1",
        "scoring_type": "scalar_exact",
        "reference": {"value": 8},
        "eligibility": {"status": "eligible"},
    }
    result = grade(compile_item(item), {"count": 8})
    assert result["score"] == 1
    assert result["scorer_revision"] == VERSION
    assert result["normalization"]["protocol"] == VERSION


def canonical_plan(task):
    scene = scene_for(task)
    qid = next(
        qid
        for qid, row in load_task_rules()["questions"].items()
        if row["task_name"] == task and row["dimension"] == "C"
    )
    item, public = item_and_public(qid, scene)
    plan = compile_task_reference(scene, item, public)["reference"]["canonical_plan"]
    variant = plan["variants"][0]
    return variant["nodes"], {tuple(edge) for edge in variant["edges"]}


def chained(nodes, edges):
    return all(
        (before["id"], after["id"]) in edges for before, after in zip(nodes, nodes[1:])
    )


def test_pack_plan_completes_objects_in_the_registered_order_then_resets():
    nodes, edges = canonical_plan("pack_objects_into_box")
    places = [n for n in nodes if n["goal"] == "inside_box"]
    orients = [n for n in nodes if n["goal"] == "front_faces_left"]
    assert [n["instance_id"] for n in places] == [
        "shoe",
        "hammer",
        "car",
        "electric_toothbrush",
    ]
    # Objects follow the registered order; one object's place and orient are
    # unordered (user decision, 2026-10-19), and both precede the next object.
    for i, (place, orient) in enumerate(zip(places, orients)):
        assert place["instance_id"] == orient["instance_id"]
        assert (place["id"], orient["id"]) not in edges
        assert (orient["id"], place["id"]) not in edges
        for step in (place, orient):
            for following in (places[i + 1:i + 2] + orients[i + 1:i + 2]):
                assert (step["id"], following["id"]) in edges
    assert nodes[-1]["action"] == "reset"
    assert {(places[-1]["id"], nodes[-1]["id"]), (orients[-1]["id"], nodes[-1]["id"])} <= edges


def test_store_plan_follows_the_registered_tool_order():
    nodes, edges = canonical_plan("store_tools_in_toolbox")
    places = [n for n in nodes if n["action"] == "place"]
    assert [n["instance_id"] for n in places] == [
        "tape_measure",
        "hammer",
        "pliers",
        "wrench",
    ]
    assert chained(places + [nodes[-1]], edges) and nodes[-1]["action"] == "reset"


def test_stacking_plan_finishes_each_group_before_the_next():
    nodes, edges = canonical_plan("play_stacking_toy")
    group_of = {f"block{i}": g for i, g in enumerate([0, 0, 0, 0, 1, 1, 1, 2, 2, 3])}
    places = [n for n in nodes if n["action"] == "place"]
    aligns = [n for n in nodes if n["action"] == "align"]
    for place in places:
        for align in aligns:
            if group_of[align["instance_id"]] == group_of[place["instance_id"]] + 1:
                assert (place["id"], align["id"]) in edges
    assert nodes[-1]["action"] == "reset"
    assert all((place["id"], nodes[-1]["id"]) in edges for place in places)


def test_fold_plan_is_left_right_bottom_then_reset():
    nodes, edges = canonical_plan("fold_clothes")
    assert [(n["goal"], n["object"].get("part")) for n in nodes] == [
        ("fold_sleeve", "left_sleeve"),
        ("fold_sleeve", "right_sleeve"),
        ("compact_garment", None),
        ("arm_home", None),
    ]
    assert chained(nodes, edges)


def test_pour_plan_rights_each_bottle_before_the_next_pour():
    nodes, edges = canonical_plan("pour_by_language")
    assert [n["goal"] for n in nodes] == [
        "liquid_into_receiver",
        "flow_stopped",
        "target_orientation",
    ] * 3 + ["arm_home"]
    assert all(
        n["parameters"] == {"direction": "upright"}
        for n in nodes
        if n["goal"] == "target_orientation"
    )
    assert chained(nodes, edges)


def test_arrange_plan_resets_after_every_digit_is_placed():
    nodes, edges = canonical_plan("arrange_largest_number")
    places = [n for n in nodes if n["action"] == "place"]
    assert len(places) == 4 and nodes[-1]["action"] == "reset"
    assert all((place["id"], nodes[-1]["id"]) in edges for place in places)


@pytest.mark.parametrize(
    "task",
    [
        "arrange_largest_number",
        "fold_clothes",
        "pack_objects_into_box",
        "play_stacking_toy",
        "pour_by_language",
        "store_tools_in_toolbox",
    ],
)
def test_reference_plan_answer_scores_full_and_reversed_order_does_not(task):
    item = plan_item(scene_for(task))
    answer = answer_for_variant(item)
    assert grade(item, answer)["score"] == 1
    answer["dependencies"] = [[after, before] for before, after in answer["dependencies"]]
    assert grade(item, answer)["score"] < 1
