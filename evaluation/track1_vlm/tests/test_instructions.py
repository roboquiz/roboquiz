import copy
import json
from pathlib import Path

import pytest

from agentbench.instructions import (
    InstructionError,
    check_native,
    layout_objects,
    load_table,
    model_instruction,
    registered_order,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "src/agentbench/data"

SEVENTEEN = {
    "imitate_sorting_sequence",
    "classify_objects_by_language",
    "pour_by_language",
    "arrange_largest_number",
    "solve_equation",
    "pack_objects_into_box",
    "hang_mugs",
    "cover_blocks",
    "press_by_number",
    "play_stacking_toy",
    "fold_clothes",
    "store_tools_in_toolbox",
    "stack_bowls",
    "pick_from_conveyor_by_image",
    "push_T",
    "insert_key",
    "build_tower",
}


def objs(*rows):
    return {
        label: dict(category=category, category_idx=index)
        for label, category, index in rows
    }


# Object tables as they appear in our layouts (e.g. pour_by_language/110,
# classify_objects_by_language/101, play_stacking_toy/100).
OBJECTS = {
    "pour_by_language": objs(
        ("bottle_0", "wine_bottle", 2),
        ("bottle_1", "wine_bottle", 0),
        ("bottle_2", "wine_bottle", 1),
        ("bowl_0", "wine_bowl", 0),
        ("bowl_1", "wine_bowl", 1),
        ("bowl_2", "wine_bowl", 2),
    ),
    "classify_objects_by_language": objs(
        ("cat0_0", "watch", 5),
        ("cat0_1", "watch", 6),
        ("cat1_0", "pepper", 0),
        ("cat1_1", "pepper", 1),
        ("cat2_0", "wooden_toy", 3),
    ),
    "arrange_largest_number": objs(
        *[(f"digit_{i}", "number", d) for i, d in enumerate([9, 8, 2, 3])]
    ),
    "pack_objects_into_box": objs(
        ("box", "box", 0),
        ("car", "car", 7),
        ("electric_toothbrush", "electric_toothbrush", 2),
        ("hammer", "hammer", 3),
        ("shoe", "shoe", 3),
    ),
    "store_tools_in_toolbox": objs(
        ("toolbox", "toolbox", 0),
        ("hammer", "hammer", 5),
        ("pliers", "pliers", 0),
        ("tape_measure", "tape_measure", 0),
        ("wrench", "wrench", 0),
    ),
    "play_stacking_toy": objs(
        *[
            (f"block{i}", "stackingblocks", index)
            for i, index in enumerate([2, 2, 2, 2, 1, 1, 1, 0, 0, 3])
        ]
    ),
}

# The final-draft wording (design doc section 2) on these layouts.
GOLDEN = {
    "stack_bowls": "Stack the three bowls together.",
    "push_T": "Push the T-shaped block to align it precisely with the gray T-shaped pad.",
    "imitate_sorting_sequence": "Observe the object placement order, remember it, then place the corresponding objects into the basket in the same order.",
    "hang_mugs": "Hang all the mugs on the mug rack.",
    "cover_blocks": "Cover the blocks from left to right, remember their colors, then uncover them in the order: red, green, and blue.",
    "pick_from_conveyor_by_image": "Lift the basket more than 8 cm, identify the target object on the conveyor according to the image on the board, pick it up, and place it into the basket.",
    "insert_key": "Pick up the key, hand it over to the other hand, insert it into the keyhole, then turn it.",
    "classify_objects_by_language": "Put watch objects into the left basket, pepper objects into the middle basket, and wooden_toy objects into the right basket, then reset the robot arm.",
    "build_tower": "Build a stable multi-layer tower with the wooden blocks and boards.",
    "solve_equation": "Complete the equation by placing the correct missing number or operator on its corresponding empty pad, then reset the robot arm.",
    "arrange_largest_number": "Arrange all four digits on the pads from left to right in descending numerical order, then reset the robot arm.",
    "pour_by_language": "First pour the liquid from the violet bottle into the black bowl. Next do red → white, and finally turquoise → brown. Return each bottle upright after pouring, then reset the robot arm.",
    "press_by_number": "First press the left red button as many times as its own card shows, then press blue once to confirm. Next do the right red button’s card count and confirm once with blue; reset the arm.",
    "pack_objects_into_box": "Place the shoe, hammer, toy car, and electric toothbrush into the box in that order, keeping their front sides facing left. Complete and release each object into the box before completing the next, then reset the robot arm.",
    "store_tools_in_toolbox": "Place the tape measure, hammer, pliers, and wrench into their matching toolbox slots in that order. Finish placing and releasing each tool before starting the next, then reset the robot arm.",
    "play_stacking_toy": "Place all 4 rectangular pieces onto their matching peg first, then complete the 3 square, 2 star-shaped, and 1 circular groups in that order. Finish one whole group before starting the next, then reset the robot arm.",
    "fold_clothes": "Fold the left sleeve, then the right sleeve, and finally the bottom part, using the reference fold lines and target regions; then reset the robot arm.",
}

# Native instructions as the RoboDojo-eval runtime produces them on these layouts.
NATIVE = {
    "stack_bowls": GOLDEN["stack_bowls"],
    "push_T": GOLDEN["push_T"],
    "imitate_sorting_sequence": GOLDEN["imitate_sorting_sequence"],
    "hang_mugs": GOLDEN["hang_mugs"],
    "cover_blocks": GOLDEN["cover_blocks"],
    "pick_from_conveyor_by_image": GOLDEN["pick_from_conveyor_by_image"],
    "insert_key": GOLDEN["insert_key"],
    "classify_objects_by_language": GOLDEN["classify_objects_by_language"],
    "build_tower": "Build a tower using the wooden blocks and wooden boards.",
    "solve_equation": "Complete the equation by selecting the correct missing number or operator and placing it on the pad, then reset the robot arm.",
    "arrange_largest_number": "Arrange the numbers from left to right to form the largest possible number, and place them on the pad.",
    "pour_by_language": "Pour the liquid from the first violet bottle into the first black bowl, from the second red bottle into the second white bowl, and from the third turquoise bottle into the third brown bowl. Then reset the robot arm.",
    "press_by_number": "Press the two red buttons the required number of times according to the number cards, then press the blue button to confirm.",
    "pack_objects_into_box": "Place all the objects into the box with their front sides facing left.",
    "store_tools_in_toolbox": "Place each tool into its matching position in the toolbox, then reset the robot arm.",
    "play_stacking_toy": "Place all stacking toy pieces onto the correct pegs.",
    "fold_clothes": "Fold the clothes neatly.",
}


def test_table_covers_exactly_the_17_robodojo_tasks():
    table = load_table()
    assert set(table["tasks"]) == SEVENTEEN
    assert set(GOLDEN) == SEVENTEEN and set(NATIVE) == SEVENTEEN


@pytest.mark.parametrize("task", sorted(SEVENTEEN))
def test_model_instruction_is_the_final_draft_wording(task):
    result = model_instruction(task, OBJECTS.get(task, {}))
    assert result["text"] == GOLDEN[task]
    check_native(task, NATIVE[task], OBJECTS.get(task, {}))


def test_nine_tasks_change_and_eight_keep_the_runtime_wording():
    changed = {t for t in SEVENTEEN if GOLDEN[t] != NATIVE[t]}
    assert changed == {
        "build_tower",
        "solve_equation",
        "arrange_largest_number",
        "pour_by_language",
        "press_by_number",
        "pack_objects_into_box",
        "store_tools_in_toolbox",
        "play_stacking_toy",
        "fold_clothes",
    }


def test_five_digit_layouts_say_five_and_other_counts_fail():
    five = objs(*[(f"digit_{i}", "number", d) for i, d in enumerate([1, 4, 7, 0, 5])])
    result = model_instruction("arrange_largest_number", five)
    assert result["text"].startswith("Arrange all five digits")
    assert result["parameters"] == {"digit_count": 5}
    three = objs(*[(f"digit_{i}", "number", d) for i, d in enumerate([1, 4, 7])])
    with pytest.raises(InstructionError, match="digit_count_unsupported:3"):
        model_instruction("arrange_largest_number", three)


def test_pour_pairs_follow_the_layout_palette():
    result = model_instruction("pour_by_language", OBJECTS["pour_by_language"])
    assert result["parameters"]["pairs"] == [
        ["violet", "black"],
        ["red", "white"],
        ["turquoise", "brown"],
    ]
    swapped = NATIVE["pour_by_language"].replace("first violet", "first red")
    with pytest.raises(InstructionError, match="native_text_changed"):
        check_native("pour_by_language", swapped, OBJECTS["pour_by_language"])
    unknown = copy.deepcopy(OBJECTS["pour_by_language"])
    unknown["bowl_2"]["category_idx"] = 9
    with pytest.raises(InstructionError, match="pour_color_unknown:bowl_2"):
        model_instruction("pour_by_language", unknown)


def test_native_text_drift_fails_closed():
    with pytest.raises(InstructionError, match="native_text_changed"):
        check_native("stack_bowls", "Stack the bowls.", {})
    with pytest.raises(InstructionError, match="native_text_changed"):
        check_native(
            "classify_objects_by_language",
            GOLDEN["classify_objects_by_language"].replace("watch", "car"),
            OBJECTS["classify_objects_by_language"],
        )


def test_ordered_tasks_need_each_registered_object_exactly_once():
    missing = copy.deepcopy(OBJECTS["pack_objects_into_box"])
    del missing["shoe"]
    with pytest.raises(InstructionError, match="ordered_object_unbound:shoe"):
        model_instruction("pack_objects_into_box", missing)
    repeated = copy.deepcopy(OBJECTS["store_tools_in_toolbox"])
    repeated["hammer_2"] = dict(category="hammer", category_idx=5)
    with pytest.raises(InstructionError, match="ordered_object_unbound:hammer"):
        model_instruction("store_tools_in_toolbox", repeated)
    assert registered_order("pack_objects_into_box") == [
        "shoe",
        "hammer",
        "car",
        "electric_toothbrush",
    ]


def test_stacking_groups_follow_4321_and_reject_other_sizes():
    result = model_instruction("play_stacking_toy", OBJECTS["play_stacking_toy"])
    assert [g["category_idx"] for g in result["parameters"]["groups"]] == [2, 1, 0, 3]
    wrong = objs(
        *[
            (f"block{i}", "stackingblocks", index)
            for i, index in enumerate([2, 2, 2, 1, 1, 1, 0, 0, 3, 3])
        ]
    )
    with pytest.raises(InstructionError, match="group_sizes_unsupported"):
        model_instruction("play_stacking_toy", wrong)


def test_unregistered_tasks_pass_through():
    assert model_instruction("make_toast", {}) is None
    check_native("make_toast", "anything", {})


def test_stacking_shape_names_match_the_asset_trait_table():
    table = load_table()["tasks"]["play_stacking_toy"]["shape_by_category_idx"]
    assets = json.loads((DATA / "initial_asset_semantics.v1.json").read_text())["assets"]
    shapes = {
        str(a["category_idx"]): a["traits"]["shape"]
        for a in assets
        if a["category"] == "stackingblocks"
    }
    assert shapes == table


def test_source_hashes_match_the_audited_task_rules():
    rules = json.loads((DATA / "initial_task_rules.v2.json").read_text())["tasks"]
    for task, entry in load_table()["tasks"].items():
        assert entry["source_sha256"] == rules[task]["source_sha256"], task


def test_layout_objects_flattens_groups_and_rejects_repeated_labels():
    layout = {
        "Background": {"category_name": "studio.hdr", "intensity": 1000},
        "Geometry": {"toolbox": [{"label": "toolbox", "category": "toolbox", "category_idx": 0}]},
        "Rigid": {
            "hammer": [{"label": "hammer", "category": "hammer", "category_idx": 5}],
            "pliers": {"label": "pliers", "category": "pliers", "category_idx": 0},
        },
    }
    assert layout_objects(layout) == {
        "toolbox": dict(category="toolbox", category_idx=0),
        "hammer": dict(category="hammer", category_idx=5),
        "pliers": dict(category="pliers", category_idx=0),
    }
    layout["Rigid"]["wrench"] = [{"label": "hammer", "category": "wrench", "category_idx": 0}]
    with pytest.raises(InstructionError, match="label_repeated:hammer"):
        layout_objects(layout)


