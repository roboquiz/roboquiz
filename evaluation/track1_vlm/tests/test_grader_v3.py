"""Model-neutral regressions for legitimate spellings rejected by grader v2.

These use typed frozen references and never invoke a model or simulator.
"""

import copy
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from agentbench.structured_reference import compile_item
from agentbench.structured_scoring import GRADER_REVISION, grade_structured_item
from agentbench import grading_equivalence as eq


def item(task, kind, reference, dimension="A"):
    return compile_item(
        dict(
            task_name=task,
            dimension=dimension,
            question_id=task + ".revised.v3_regression",
            scoring_type=kind,
            instance_id=task + ":v3",
            layout_id=1,
            aggregation_group=dimension,
            truth_mode="runtime",
            eligibility={"status": "eligible"},
            reference=reference,
        )
    )


def grade(row, answer):
    before = copy.deepcopy((row, answer))
    result = grade_structured_item(
        row,
        dict(
            instance_id=row["instance_id"],
            status="normal",
            answer_text=json.dumps(answer),
        ),
    )
    assert (row, answer) == before
    assert result["status"] == "scored", result
    return result


def facts_item(task, facts):
    return item(
        task,
        "object_fact_units",
        {
            "required_units": [
                dict(
                    id="u" + str(i),
                    text_en=f["slot"],
                    canonical_fact=f,
                    reference_answer=f["value"],
                )
                for i, f in enumerate(facts)
            ]
        },
    )


def registered_scene(row, asset_name="toy_car", variant=None):
    entries = [
        e
        for e in eq.TABLES["verified_asset_contexts"]
        if e["task_name"] == row["task_name"]
        and (variant is None or e["assets"].get(asset_name) == variant)
    ]
    entry = entries[0]
    output = copy.deepcopy(row)
    output["truth_status"] = "verified"
    output["initial_truth_provenance"] = dict(
        mode="runtime",
        status="verified",
        snapshot_sha256=entry["snapshot_sha256"],
        bindings_sha256=entry["bindings_sha256"],
        generator=dict(
            task_source_sha256=entry["source_task_sha256"],
            native_source_receipt_sha256=entry["source_native_receipt_sha256"],
        ),
    )
    return output


class GraderV3Tests(unittest.TestCase):
    def test_revision(self):
        self.assertEqual(GRADER_REVISION, "agentbench.lenient-matching.v3")

    def test_registered_canonical_compounds_keep_explicit_meaning_and_conflicts(self):
        expected = [
            dict(slot="position_goal", subject="T_block", value="match_pad"),
            dict(slot="orientation_goal", subject="T_block", value="match_pad_outline"),
            dict(slot="movement_method", subject="T_block", value="push_on_table"),
        ]
        base = facts_item("push_T", expected)
        row = item("push_T", "structured_semantic_units", base["reference"], "B")
        facts = [
            dict(slot="position_goal", subject="movable T block", value="match_pad"),
            dict(slot="orientation_goal", subject="movable T block", value="match_pad"),
            dict(
                slot="movement_method", subject="movable T block", value="push_on_table"
            ),
            dict(
                slot="outlines_coincide",
                subject="movable T block and gray T pad",
                value=True,
            ),
        ]
        self.assertEqual(grade(row, {"facts": facts})["score"], 1)
        reverse = copy.deepcopy(facts)
        reverse[-1]["subject"] = "gray T pad and movable T block"
        self.assertEqual(grade(row, {"facts": reverse})["score"], 1)
        self.assertLess(grade(row, {"facts": facts[:-1]})["score"], 1)
        for subject, value in (
            ("movable T block", True),
            ("gray T pad and gray T pad", True),
            ("cup and gray T pad", True),
            ("not movable T block and gray T pad", True),
            ("movable T block or gray T pad", True),
            ("movable T block and gray T pad", False),
            ("movable T block and gray T pad", "true"),
        ):
            bad = copy.deepcopy(facts)
            bad[-1].update(subject=subject, value=value)
            with self.subTest(subject=subject, value=value):
                self.assertLess(grade(row, {"facts": bad})["score"], 1)
        for conflict in (
            dict(
                slot="outlines_coincide",
                subject="movable T block and gray T pad",
                value=False,
            ),
            dict(
                slot="orientation_goal",
                subject="movable T block",
                value="not match_pad_outline",
            ),
        ):
            with self.subTest(conflict=conflict):
                self.assertLess(grade(row, {"facts": facts + [conflict]})["score"], 1)
        single = [
            dict(slot="position_goal", subject="T_block", value="match_pad_outline"),
            facts[2],
        ]
        self.assertEqual(grade(row, {"facts": single})["score"], 1)
        single[0]["value"] = "match_pad"
        self.assertLess(grade(row, {"facts": single})["score"], 1)

        base = facts_item(
            "store_tools_in_toolbox",
            [
                dict(slot="slot_rule", subject="tools", value="matching_shape"),
                dict(
                    slot="slot_alignment",
                    subject="tools",
                    value="orientation_matches_recess",
                ),
            ],
        )
        tools = item(
            "store_tools_in_toolbox",
            "structured_semantic_units",
            base["reference"],
            "B",
        )
        compound = dict(
            slot="slot_rule", subject="tool", value="matching_oriented_tool_recess"
        )
        self.assertEqual(grade(tools, {"facts": [compound]})["score"], 1)
        for subject, value in (
            ("cup", "matching_oriented_tool_recess"),
            ("tool", "not matching_oriented_tool_recess"),
            ("tool", "matching_shape"),
        ):
            self.assertLess(
                grade(tools, {"facts": [dict(compound, subject=subject, value=value)]})[
                    "score"
                ],
                1,
            )
        conflict = dict(
            slot="slot_alignment",
            subject="tool",
            value="not orientation_matches_recess",
        )
        self.assertLess(grade(tools, {"facts": [compound, conflict]})["score"], 1)

    def test_at_position_qualifiers_keep_unique_object_identity(self):
        row = facts_item(
            "imitate_sorting_sequence",
            [dict(slot="correspondence", subject="toy_car", value="toy_car")],
        )
        good = dict(
            slot="correspondence",
            subject="yellow toy car at top-right",
            value="yellow toy car at lower-center",
        )
        self.assertEqual(grade(row, {"facts": [good]})["score"], 1)
        for text in (
            "cup at top-right",
            "toy car or cup at top-right",
            "not toy car at top-right",
            "cup near toy car at top-right",
        ):
            self.assertEqual(
                grade(row, {"facts": [dict(good, subject=text)]})["score"], 0
            )
            self.assertEqual(
                grade(row, {"facts": [dict(good, value=text)]})["score"], 0
            )
        button = facts_item(
            "press_by_number",
            [dict(slot="press_count", subject="left_red_button", value=1)],
        )
        for subject in (
            "left red button at right",
            "left red button at top-right",
            "left red button at blue corner",
        ):
            self.assertEqual(
                grade(
                    button,
                    {"facts": [dict(slot="press_count", subject=subject, value=1)]},
                )["score"],
                0,
            )
        self.assertFalse(eq.value_matches("red cup at top-right", "blue cup"))

    def test_typed_asset_colors_are_separate_from_alternative_objects(self):
        row = registered_scene(
            facts_item(
                "imitate_sorting_sequence",
                [dict(slot="correspondence", subject="figurine", value="figurine")],
            )
        )
        value = {
            "kind": "plush rabbit",
            "color": "cream and blue",
            "group": "foreground execution group",
        }
        fact = dict(
            slot="correspondence",
            subject={"kind": "plush rabbit", "group": "far demonstration group"},
            value=value,
        )
        self.assertEqual(grade(row, {"facts": [fact]})["score"], 1)
        wearing = {
            "kind": "plush doll wearing blue clothing",
            "group": "foreground execution group",
        }
        self.assertEqual(
            grade(row, {"facts": [dict(fact, subject=wearing, value=wearing)]})[
                "score"
            ],
            1,
        )
        for bad_value in (
            dict(value, kind="cup", name="plush rabbit"),
            dict(value, category="phone"),
            {"kind": "cup", "name": "plush rabbit"},
            {"kind": "plush rabbit", "category": "phone"},
            dict(value, kind="plush rabbit or toy car"),
            dict(value, kind="not plush rabbit"),
            {"kind": "cube wearing blue clothing", "name": "plush doll"},
            {"kind": "cup in plush doll"},
            {"kind": "plush doll wearing blue clothing", "category": "cup"},
        ):
            self.assertEqual(
                grade(row, {"facts": [dict(fact, value=bad_value)]})["score"], 0
            )

    def test_camera_appearance_requires_both_black_and_rectangular_identity(self):
        row = registered_scene(
            facts_item(
                "imitate_sorting_sequence",
                [
                    dict(
                        slot="correspondence",
                        subject="action_camera",
                        value="action_camera",
                    )
                ],
            )
        )
        for value in (
            "far black rectangular object",
            "foreground black rectangular device",
            {"kind": "rectangular object", "color": "black"},
        ):
            self.assertEqual(
                grade(
                    row,
                    {
                        "facts": [
                            dict(slot="correspondence", subject=value, value=value)
                        ]
                    },
                )["score"],
                1,
            )
        for value in (
            "rectangular object",
            "black object",
            "blue rectangular object",
            "black battery",
            "black remote control",
            "not black rectangular object",
            "black rectangular object or phone",
            {"kind": "battery", "color": "black", "name": "black rectangular object"},
        ):
            self.assertEqual(
                grade(
                    row,
                    {
                        "facts": [
                            dict(slot="correspondence", subject=value, value=value)
                        ]
                    },
                )["score"],
                0,
            )

    def test_complete_selected_quantities_use_only_verified_instruction_groups(self):
        base = facts_item(
            "play_stacking_toy",
            [
                dict(slot="scope", subject="toy_pieces", value="all_movable"),
                dict(
                    slot="support_target", subject="toy_pieces", value="compatible_peg"
                ),
            ],
        )
        row = item(
            "play_stacking_toy", "structured_semantic_units", base["reference"], "B"
        )
        groups = [
            dict(shape=s, count=c)
            for s, c in (
                ("star-shaped", 4),
                ("rectangular", 3),
                ("square", 2),
                ("circular", 1),
            )
        ]
        row["truth_status"] = "verified"
        row["initial_truth_provenance"] = dict(
            mode="runtime",
            status="verified",
            generator=dict(model_instruction=dict(parameters=dict(groups=groups))),
        )
        facts = [
            f
            for group in groups
            for f in (
                dict(
                    slot="selected_quantity",
                    subject={"kind": group["shape"] + " piece"},
                    value=group["count"],
                ),
                dict(
                    slot="destination",
                    subject={"kind": group["shape"] + " piece"},
                    value="compatible_peg",
                ),
            )
        ]
        self.assertEqual(grade(row, {"facts": facts})["score"], 1)
        for change in (
            "missing_group",
            "wrong_count",
            "boolean_count",
            "float_count",
            "duplicate_conflict",
            "extra_shape",
            "visible_counts",
            "instance_counts",
            "opposite_scope",
            "wrong_total",
        ):
            bad = copy.deepcopy(facts)
            if change == "missing_group":
                del bad[0]
            elif change == "wrong_count":
                bad[0]["value"] = 3
            elif change == "boolean_count":
                bad[0]["value"] = True
            elif change == "float_count":
                bad[0]["value"] = 4.0
            elif change == "duplicate_conflict":
                bad.append(dict(bad[0], value=3))
            elif change == "extra_shape":
                bad.append(
                    dict(
                        slot="selected_quantity",
                        subject={"kind": "triangle piece"},
                        value=1,
                    )
                )
            elif change == "visible_counts":
                for f in bad:
                    if f["slot"] == "selected_quantity":
                        f["slot"] = "visible_count"
            elif change == "instance_counts":
                bad[0]["subject"]["head_index"] = 1
            elif change == "opposite_scope":
                bad.append(
                    dict(slot="scope", subject="toy_pieces", value="some_movable")
                )
            else:
                bad.append(dict(slot="selected_quantity", subject="pieces", value=9))
            with self.subTest(change=change):
                self.assertLess(grade(row, {"facts": bad})["score"], 1)
        for change in (
            "no_provenance",
            "unverified",
            "nonruntime",
            "incomplete_groups",
            "duplicate_groups",
        ):
            bad_row = copy.deepcopy(row)
            if change == "no_provenance":
                del bad_row["initial_truth_provenance"]
            elif change == "unverified":
                bad_row["initial_truth_provenance"]["status"] = "unverified"
            elif change == "nonruntime":
                bad_row["truth_mode"] = "static"
            elif change == "incomplete_groups":
                bad_row["initial_truth_provenance"]["generator"]["model_instruction"][
                    "parameters"
                ]["groups"].pop()
            else:
                bad_row["initial_truth_provenance"]["generator"]["model_instruction"][
                    "parameters"
                ]["groups"].append(groups[0])
            with self.subTest(change=change):
                self.assertLess(
                    grade(compile_item(bad_row), {"facts": facts})["score"], 1
                )
        destinations = [f for f in facts if f["slot"] == "destination"]
        for reset in (
            dict(
                scope="all_movable_pieces", completed_operation="place", goal="arm_home"
            ),
            dict(after="all_piece_groups_placed", goal="arm_home"),
        ):
            explicit = destinations + [
                dict(slot="reset_after", subject="robot arm", value=reset)
            ]
            self.assertEqual(grade(row, {"facts": explicit})["score"], 1)
            self.assertLess(
                grade(
                    row,
                    {
                        "facts": explicit
                        + [
                            dict(
                                slot="scope", subject="toy_pieces", value="some_movable"
                            )
                        ]
                    },
                )["score"],
                1,
            )
        for reset in (
            dict(after="all_piece_groups_placed", scope="one_star_piece"),
            dict(scope="all_movable_pieces", after="one_piece_placed"),
        ):
            self.assertLess(
                grade(
                    row,
                    {
                        "facts": destinations
                        + [dict(slot="reset_after", subject="robot arm", value=reset)]
                    },
                )["score"],
                1,
            )
        self.assertLess(
            grade(
                row,
                {
                    "facts": destinations
                    + [
                        dict(
                            slot="scope",
                            subject="star-shaped pieces",
                            value="all_movable",
                        )
                    ]
                },
            )["score"],
            1,
        )

    def test_verified_scoring_context_resets_and_isolates_threads(self):
        def scene(task, layout, verified=True):
            return dict(
                task_name=task,
                layout_id=layout,
                truth_mode="runtime",
                truth_status="verified",
                initial_truth_provenance=dict(
                    mode="runtime", status="verified" if verified else "unverified"
                ),
            )

        first, second = scene("play_stacking_toy", 100000), scene(
            "imitate_sorting_sequence", 100001
        )
        self.assertIsNone(eq._SCENE_CONTEXT.get())

        with eq.scoring_context(first):
            self.assertEqual(eq._SCENE_CONTEXT.get()["task"], "play_stacking_toy")
            with eq.scoring_context(second):
                self.assertEqual(eq._SCENE_CONTEXT.get()["layout"], 100001)
            self.assertEqual(eq._SCENE_CONTEXT.get()["task"], "play_stacking_toy")
            with eq.scoring_context(scene("imitate_sorting_sequence", 100000, False)):
                self.assertIsNone(eq._SCENE_CONTEXT.get())
        self.assertIsNone(eq._SCENE_CONTEXT.get())
        with self.assertRaises(RuntimeError):
            with eq.scoring_context(first):
                raise RuntimeError("test reset")
        self.assertIsNone(eq._SCENE_CONTEXT.get())
        barrier = Barrier(2)

        def check(row):
            with eq.scoring_context(row):
                barrier.wait(timeout=5)
                return eq._SCENE_CONTEXT.get()["task"]

        with ThreadPoolExecutor(max_workers=2) as pool:
            outputs = list(pool.map(check, (first, second)))
        self.assertEqual(outputs, ["play_stacking_toy", "imitate_sorting_sequence"])
        self.assertIsNone(eq._SCENE_CONTEXT.get())

    def test_asset_variants_require_verified_receipt_and_context_does_not_leak(self):
        row = item("imitate_sorting_sequence", "multiset_f1", {"value": ["toy_car"]})
        jeep_sha = "209bb64992a45ec32cca0831f018e82a521a711fb0a555893ae3138027f9215f"
        sedan_sha = "e6a2bde953423413cbb9be003c40eb7b1c2f5296c94a87ef1ce11e0a82609ffd"
        jeep, sedan = registered_scene(row, variant=jeep_sha), registered_scene(
            row, variant=sedan_sha
        )
        untouched = copy.deepcopy(jeep)
        receipt = eq.asset_context_receipt(jeep)
        self.assertTrue(receipt["registered"])
        self.assertEqual(receipt["assets"]["toy_car"], jeep_sha)
        self.assertEqual(receipt["equivalences_sha256"], eq.SHA256)
        receipt["assets"]["toy_car"] = "mutated caller copy"
        self.assertEqual(eq.asset_context_receipt(jeep)["assets"]["toy_car"], jeep_sha)
        self.assertEqual(jeep, untouched)
        self.assertEqual(grade(jeep, {"values": ["toy truck"]})["score"], 1)
        self.assertEqual(grade(sedan, {"values": ["toy truck"]})["score"], 0)
        self.assertEqual(grade(row, {"values": ["toy truck"]})["score"], 0)
        for change in (
            "snapshot",
            "bindings",
            "source",
            "receipt",
            "unverified",
            "nonruntime",
            "other_task",
            "unknown_truth",
            "missing_truth",
        ):
            bad = copy.deepcopy(jeep)
            provenance = bad["initial_truth_provenance"]
            if change == "snapshot":
                provenance["snapshot_sha256"] = "0" * 64
            elif change == "bindings":
                provenance["bindings_sha256"] = "0" * 64
            elif change == "source":
                provenance["generator"]["task_source_sha256"] = "0" * 64
            elif change == "receipt":
                provenance["generator"]["native_source_receipt_sha256"] = "0" * 64
            elif change == "unverified":
                provenance["status"] = "unverified"
            elif change == "nonruntime":
                provenance["mode"] = "static"
            elif change == "unknown_truth":
                bad["truth_status"] = "unknown"
            elif change == "missing_truth":
                del bad["truth_status"]
            else:
                bad["task_name"] = "pick_from_conveyor_by_image"
            with self.subTest(change=change):
                self.assertFalse(eq.asset_context_receipt(bad)["registered"])
                self.assertEqual(grade(bad, {"values": ["toy truck"]})["score"], 0)
        perception = copy.deepcopy(jeep)
        del perception["initial_truth_provenance"]["generator"]
        self.assertEqual(grade(perception, {"values": ["toy truck"]})["score"], 1)
        figurine = item(
            "imitate_sorting_sequence", "multiset_f1", {"value": ["figurine"]}
        )
        rabbit = registered_scene(
            figurine,
            asset_name="figurine",
            variant="d7307a2c6011ede2c527542472bec9b606621abddd4bd0201e01c2450b01e14f",
        )
        monkey = registered_scene(
            figurine,
            asset_name="figurine",
            variant="210994a2c0dc9d26b23e48b37316d8139dbbb704131fcd5adda2ad0fa03a2829",
        )
        for scene, correct, wrong in (
            (rabbit, "plush rabbit", "plush monkey"),
            (monkey, "plush monkey", "plush rabbit"),
        ):
            self.assertEqual(grade(scene, {"values": [correct]})["score"], 1)
            for value in (wrong, "stuffed toy bear"):
                self.assertEqual(grade(scene, {"values": [value]})["score"], 0)
            self.assertEqual(grade(scene, {"values": ["plush toy"]})["score"], 1)
        self.assertEqual(grade(figurine, {"values": ["plush rabbit"]})["score"], 0)
        barrier = Barrier(2)

        def check(scene):
            with eq.scoring_context(scene):
                barrier.wait(timeout=5)
                return "toy truck" in eq.asset_names(
                    "imitate_sorting_sequence", "toy_car"
                )

        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(list(pool.map(check, (jeep, sedan))), [True, False])
        with eq.scoring_context(jeep):
            self.assertIn(
                "toy truck", eq.asset_names("imitate_sorting_sequence", "toy_car")
            )
            with eq.scoring_context(sedan):
                self.assertNotIn(
                    "toy truck", eq.asset_names("imitate_sorting_sequence", "toy_car")
                )
            self.assertIn(
                "toy truck", eq.asset_names("imitate_sorting_sequence", "toy_car")
            )
        self.assertNotIn(
            "toy truck", eq.asset_names("imitate_sorting_sequence", "toy_car")
        )

    def test_aliases_for_one_canonical_value_are_not_competing_answers(self):
        row = item("pick_from_conveyor_by_image", "enum_exact", {"value": "toy"})
        for text in ("Stuffed toy dog", "Plush toy dog", "blue toy dog", "toy dog"):
            with self.subTest(text=text):
                result = grade(row, {"value": text})
                self.assertTrue(result["format_compliant"])
                self.assertEqual(result["score"], 1)
        for text in ("not a toy dog", "toy dog or cup", "teddy bear", "dog", "bottle"):
            with self.subTest(text=text):
                self.assertEqual(grade(row, {"value": text})["score"], 0)

    def test_registered_state_sentence_has_no_arbitrary_keyword_fallback(self):
        row = item("fold_clothes", "enum_exact", {"value": "spread out"})
        for text in (
            "Unfolded, lying flat on the table with both sleeves extended.",
            "Unfolded and spread out on the table, with both sleeves extended.",
            "The garment is unfolded and lying flat on the table.",
        ):
            with self.subTest(text=text):
                self.assertEqual(grade(row, {"value": text})["score"], 1)
        for text in (
            "The garment is not unfolded and lying flat on the table.",
            "Folded, lying flat on the table with both sleeves extended.",
            "Unfolded or folded.",
            "The picture next to the unfolded garment.",
            "Unfolded and crumpled on the table.",
        ):
            with self.subTest(text=text):
                self.assertEqual(grade(row, {"value": text})["score"], 0)

    def test_registered_part_sentences_keep_object_and_target_roles(self):
        rows = (
            (
                "hang_mugs",
                "handle_opening",
                (
                    "The mug’s handle opening must engage with the rack hook.",
                    "The opening in the mug's handle must engage with the rack hook.",
                ),
                (
                    "The mug's rim must engage with the rack hook.",
                    "The mug's handle opening must not engage with the rack hook.",
                    "The rack's handle opening must engage with the mug.",
                    "The mug's handle opening or rim must engage with the rack hook.",
                ),
            ),
            (
                "play_stacking_toy",
                "piece_opening",
                (
                    "The toy piece’s central hole must align with the peg.",
                    "The hole in the center of the toy piece must align with the peg.",
                ),
                (
                    "The toy piece's outer edge must align with the peg.",
                    "The toy piece's central hole must not align with the peg.",
                    "The peg's central hole must align with the toy piece.",
                    "The toy piece's central hole and outer edge must align with the peg.",
                ),
            ),
        )
        for task, value, correct, wrong in rows:
            row = item(task, "enum_exact", {"value": value})
            for text in correct:
                with self.subTest(task=task, text=text):
                    self.assertEqual(grade(row, {"value": text})["score"], 1)
            for text in wrong:
                with self.subTest(task=task, text=text):
                    self.assertEqual(grade(row, {"value": text})["score"], 0)

    def test_number_card_selectors_follow_public_head_image_order(self):
        row = facts_item(
            "press_by_number",
            [
                dict(slot="card_value", subject="left_card", value=1),
                dict(slot="card_value", subject="right_card", value=9),
            ],
        )
        answer = {
            "facts": [
                dict(
                    slot="card_value",
                    subject={"kind": "number_card", "head_index": 1},
                    value=1,
                ),
                dict(
                    slot="card_value",
                    subject={"kind": "number_card", "head_index": 2},
                    value=9,
                ),
            ]
        }
        self.assertEqual(grade(row, answer)["score"], 1)
        for changed in (
            {"kind": "button", "head_index": 1},
            {"kind": "number_card", "head_index": True},
            {"kind": "number_card", "head_index": 3},
            {"kind": "number_card", "head_index": 1, "position": "right"},
            {"kind": "number_card", "head_index": 1, "color": "red"},
        ):
            bad = copy.deepcopy(answer)
            bad["facts"][0]["subject"] = changed
            with self.subTest(selector=changed):
                self.assertLess(grade(row, bad)["score"], 1)
        swapped = copy.deepcopy(answer)
        swapped["facts"][0]["value"], swapped["facts"][1]["value"] = 9, 1
        self.assertEqual(grade(row, swapped)["score"], 0)
        # The value cannot make a contradictory selector become right_card:
        # head_index 1 still denotes the left card even if position says right.
        conflict = {
            "facts": [
                dict(
                    slot="card_value",
                    subject={
                        "kind": "number_card",
                        "head_index": 1,
                        "position": "right",
                    },
                    value=9,
                )
            ]
        }
        self.assertEqual(grade(row, conflict)["score"], 0)

    def test_selector_attribute_order_does_not_change_identity(self):
        row = facts_item(
            "press_by_number",
            [
                dict(slot="press_count", subject="left_red_button", value=2),
                dict(slot="press_count", subject="right_red_button", value=3),
            ],
        )
        answer = {
            "facts": [
                dict(
                    slot="press_count",
                    subject={"kind": "button", "color": "red", "position": "left"},
                    value=2,
                ),
                dict(
                    slot="press_count",
                    subject={"position": "right", "color": "red", "kind": "button"},
                    value=3,
                ),
            ]
        }
        self.assertEqual(grade(row, answer)["score"], 1)
        answer["facts"][0]["subject"]["color"] = "blue"
        self.assertLess(grade(row, answer)["score"], 1)
        for subject in (
            "left red button on the right",
            "left red button in the blue group",
        ):
            bad = {"facts": [dict(slot="press_count", subject=subject, value=2)]}
            self.assertEqual(grade(row, bad)["score"], 0)

    def test_format_errors_still_zero_whole_answer(self):
        row = item("pick_from_conveyor_by_image", "enum_exact", {"value": "toy"})
        self.assertEqual(
            grade(row, {"value": "Plush toy dog", "explanation": "toy"})["score"], 0
        )
        result = grade_structured_item(
            row,
            dict(
                instance_id=row["instance_id"],
                status="normal",
                answer_text='```json\n{"value":"Plush toy dog"}\n```',
            ),
        )
        self.assertFalse(result["format_compliant"])
        self.assertEqual(result["score"], 0)

    def test_composite_subject_requires_both_correct_object_roles(self):
        row = facts_item(
            "push_T",
            [dict(slot="outlines_coincide", subject="T_block_and_pad", value=False)],
        )
        good = dict(
            slot="outlines_coincide",
            subject="the movable T block and the gray T pad",
            value=False,
        )
        self.assertEqual(grade(row, {"facts": [good]})["score"], 1)
        reversed_subject = dict(good, subject="the gray T pad and the movable T block")
        self.assertEqual(grade(row, {"facts": [reversed_subject]})["score"], 1)
        implicit_target = dict(good, subject="the movable T block")
        self.assertEqual(grade(row, {"facts": [implicit_target]})["score"], 1)
        for subject in (
            "movable T block and cup",
            "cup and gray T pad",
            "movable T block or gray T pad",
            "movable T block and not gray T pad",
            "gray T pad and gray T pad",
            "the gray T pad",
        ):
            with self.subTest(subject=subject):
                bad = dict(good, subject=subject)
                self.assertEqual(grade(row, {"facts": [bad]})["score"], 0)

    def test_relative_direction_grammar_keeps_anchor_and_opposite_direction(self):
        row = facts_item(
            "push_T",
            [dict(slot="relative_position", subject="T_block_to_pad", value="left")],
        )

        def answer(value):
            return {
                "facts": [
                    dict(
                        slot="relative_position", subject="movable T block", value=value
                    )
                ]
            }

        for value in (
            "To the left of and slightly above the gray T pad in the head-camera view.",
            "above and to the left of the gray T pad",
            "left of gray T pad",
        ):
            with self.subTest(value=value):
                self.assertEqual(grade(row, answer(value))["score"], 1)
        for value in (
            "left and right of the gray T pad",
            "right and above the gray T pad",
            "left and above the gray cup",
            "not left of the gray T pad",
        ):
            with self.subTest(value=value):
                self.assertEqual(grade(row, answer(value))["score"], 0)
        tools = facts_item(
            "store_tools_in_toolbox",
            [dict(slot="relative_position", subject="hammer", value="left")],
        )
        reversed_actor = {
            "facts": [
                dict(
                    slot="relative_position",
                    subject="gray T pad to movable T block",
                    value="left",
                )
            ]
        }
        self.assertEqual(grade(row, reversed_actor)["score"], 0)

        def tool_answer(value):
            return {
                "facts": [dict(slot="relative_position", subject="hammer", value=value)]
            }

        self.assertEqual(
            grade(tools, tool_answer({"relation": "left_of", "reference": "toolbox"}))[
                "score"
            ],
            1,
        )
        for value in (
            {"relation": "right_of", "reference": "toolbox"},
            {"relation": "left_of", "reference": "cup"},
            {"relation": "left_of", "reference": "toolbox", "negated": True},
        ):
            with self.subTest(value=value):
                self.assertEqual(grade(tools, tool_answer(value))["score"], 0)

    def test_relative_and_coincidence_roles_disambiguate_by_requested_slot(self):
        row = facts_item(
            "push_T",
            [
                dict(slot="relative_position", subject="T_block_to_pad", value="right"),
                dict(slot="outlines_coincide", subject="T_block_and_pad", value=False),
            ],
        )
        for subject in ("movable T block", "the movable T block and the gray T pad"):
            answer = {
                "facts": [
                    dict(
                        slot="relative_position",
                        subject="movable T block",
                        value="right of gray T pad",
                    ),
                    dict(slot="outlines_coincide", subject=subject, value=False),
                ]
            }
            self.assertEqual(grade(row, answer)["score"], 1)

    def test_different_color_direction_and_boolean_are_not_synonyms(self):
        for value, wrong in (
            ("blue", "blue with red"),
            ("left", "left slightly right"),
        ):
            row = item("fold_clothes", "enum_exact", {"value": value})
            self.assertEqual(grade(row, {"value": wrong})["score"], 0)
        row = facts_item(
            "press_by_number",
            [dict(slot="press_count", subject="left_red_button", value=1)],
        )
        self.assertEqual(
            grade(
                row,
                {
                    "facts": [
                        dict(slot="press_count", subject="left_red_button", value=True)
                    ]
                },
            )["score"],
            0,
        )

    def test_typed_part_and_bound_macro_part_are_legitimate_selectors(self):
        from agentbench.structured_scoring import _substitute

        self.assertTrue(eq.value_matches({"part": "handle"}, "handle_opening"))
        self.assertFalse(eq.value_matches({"part": "rim"}, "handle_opening"))
        bound = {"kind": "mug", "color": "white", "head_index": 1}
        self.assertEqual(
            _substitute({"var": "item", "part": "handle"}, bound),
            dict(bound, part="handle"),
        )
        conflict = _substitute({"var": "item", "color": "red"}, bound)
        self.assertIn("var", conflict)  # The wrong color is never rewritten white.

    def test_open_candidate_role_accepts_typed_concrete_object_not_container(self):
        row = facts_item(
            "pick_from_conveyor_by_image",
            [
                dict(
                    slot="selection_criterion",
                    subject="arriving_candidate",
                    value="visual_reference_match",
                ),
                dict(
                    slot="destination",
                    subject="selected_candidate",
                    value="inside_basket",
                ),
            ],
        )
        good = {
            "facts": [
                dict(
                    slot="selection_criterion",
                    subject={"kind": "plush dog"},
                    value="visual_reference_match",
                ),
                dict(
                    slot="destination",
                    subject={"kind": "plush dog"},
                    value={"kind": "basket", "color": "light blue", "part": "interior"},
                ),
            ]
        }
        self.assertEqual(grade(row, good)["score"], 1)
        for target in (
            {"kind": "box"},
            {"kind": "cup", "name": "basket"},
            {"kind": "basket", "part": "exterior"},
        ):
            bad = copy.deepcopy(good)
            bad["facts"][1]["value"] = target
            self.assertLess(grade(row, bad)["score"], 1)
        bad = copy.deepcopy(good)
        bad["facts"][0]["subject"] = {"kind": "basket"}
        self.assertLess(grade(row, bad)["score"], 1)
        bad["facts"][0]["subject"] = {"kind": "basket", "name": "plush dog"}
        self.assertLess(grade(row, bad)["score"], 1)

    def test_shape_separator_is_not_a_different_category(self):
        for name in ("star_shaped_piece", "star-shaped piece", "star shaped piece"):
            with self.subTest(name=name):
                self.assertTrue(
                    eq.selector_matches(
                        {"kind": name}, {"kind": "toy_piece", "category": "star-shaped"}
                    )
                )
        self.assertFalse(
            eq.selector_matches(
                {"kind": "starfish_piece"},
                {"kind": "toy_piece", "category": "star-shaped"},
            )
        )
        obj = {"kind": "toy_piece", "category": "star", "color": "red", "head_index": 1}
        node = dict(
            id="n1",
            action="place",
            object=obj,
            goal="peg_engaged",
            parameters={"target": {"kind": "peg"}, "part": "piece_opening"},
            mandatory_parameters=["target", "part"],
            instance_id="star1",
        )
        plan = dict(
            version="agentbench.initial-plan.v2",
            domain={},
            inventory=[dict(id="star1", kind="toy_piece", aliases=[], selector=obj)],
            variants=[dict(id="default", nodes=[node], edges=[])],
        )
        row = item(
            "play_stacking_toy",
            "C_plan_partial",
            {"canonical_plan": plan, "variants": copy.deepcopy(plan["variants"])},
            "C",
        )
        for name in (
            "star shaped piece",
            "not star shaped piece",
            "no star shaped piece",
            "star or square piece",
            "toy pieces except star shaped piece",
        ):
            answer = {
                "steps": [
                    dict(
                        id="all",
                        action="for_each",
                        object={"all": {"kind": name}},
                        goal="peg_engaged",
                        parameters={
                            "body": [
                                dict(
                                    id="place",
                                    action="place",
                                    object={"var": "item"},
                                    goal="peg_engaged",
                                    parameters=node["parameters"],
                                )
                            ]
                        },
                    )
                ]
            }
            with self.subTest(name=name):
                self.assertEqual(
                    grade(row, answer)["score"], 1 if name == "star shaped piece" else 0
                )

    def test_grasp_details_and_assembled_tower_restatement_are_bounded(self):
        self.assertTrue(
            eq.grasp_detail({"held_part": "body", "free_part": {"part": "handle"}})
        )
        self.assertTrue(
            eq.grasp_detail(
                {
                    "facts": [
                        dict(slot="free_part", subject="mug", value={"part": "handle"})
                    ]
                }
            )
        )
        self.assertFalse(
            eq.grasp_detail(
                {"facts": [dict(slot="destination", subject="mug", value="box")]}
            )
        )
        self.assertFalse(
            eq.grasp_detail({"facts": [dict(slot="free_part", value="handle")]})
        )
        self.assertTrue(
            eq.actions_equivalent("establish_base", "place", "stable_supports")
        )
        self.assertFalse(
            eq.actions_equivalent("establish_base", "place", "supported_tower")
        )
        self.assertTrue(
            eq.assembled_goal_subject(
                {"name": "assembled wooden-block-and-board tower"}, "supported_tower"
            )
        )
        self.assertFalse(
            eq.assembled_goal_subject({"kind": "bottle"}, "supported_tower")
        )
        self.assertFalse(
            eq.assembled_goal_subject(
                {"name": "assembled tower", "color": "red"}, "supported_tower"
            )
        )

    def test_material_presence_lists_accept_typed_singular_categories(self):
        row = facts_item(
            "build_tower",
            [
                dict(slot="material", subject="building_blocks", value=True),
                dict(slot="material", subject="wooden_boards", value=True),
            ],
        )

        def answer(values):
            return {"facts": [dict(slot="material", subject="tower", value=values)]}

        self.assertEqual(
            grade(
                row,
                answer(
                    [
                        {"kind": "rectangular wooden block", "color": "white"},
                        {"kind": "flat wooden board", "color": "light tan"},
                    ]
                ),
            )["score"],
            1,
        )
        self.assertEqual(grade(row, answer(["wooden board"]))["score"], 0.5)
        self.assertEqual(grade(row, answer(["cup on a wooden board"]))["score"], 0)
        for values in (
            ["not wooden block", "not wooden board"],
            ["no wooden blocks", "no wooden boards"],
            [{"kind": "not wooden block"}, {"kind": "not wooden board"}],
            ["wooden block or cup", "wooden board or cup"],
        ):
            with self.subTest(values=values):
                self.assertEqual(grade(row, answer(values))["score"], 0)
        self.assertEqual(
            grade(
                row,
                answer(
                    [
                        "the four white rectangular blocks",
                        "the two flat, light-colored wooden boards",
                    ]
                ),
            )["score"],
            1,
        )

    def test_complete_subtype_support_union_does_not_invent_all_movable(self):
        row = facts_item(
            "play_stacking_toy",
            [
                dict(slot="scope", subject="toy_pieces", value="all_movable"),
                dict(
                    slot="support_target", subject="toy_pieces", value="compatible_peg"
                ),
            ],
        )
        row = item(
            "play_stacking_toy", "structured_semantic_units", row["reference"], "B"
        )
        facts = [
            dict(
                slot="destination",
                subject={"kind": shape + "_piece"},
                value="compatible_peg",
            )
            for shape in ("star_shaped", "rectangular", "square", "circular")
        ]
        self.assertEqual(grade(row, {"facts": facts})["score"], 0.5)
        self.assertEqual(grade(row, {"facts": facts[:-1]})["score"], 0)
        bad = copy.deepcopy(facts)
        bad[0]["value"] = "inside_basket"
        self.assertEqual(grade(row, {"facts": bad})["score"], 0)
        bad = copy.deepcopy(facts)
        bad[0]["subject"]["head_index"] = 1
        self.assertEqual(grade(row, {"facts": bad})["score"], 0)
        bad = copy.deepcopy(facts)
        bad[0]["subject"]["kind"] = "unknown star gadget"
        self.assertEqual(grade(row, {"facts": bad})["score"], 0)

    def test_hang_plan_keeps_explicit_grasp_and_preparation_with_same_object(self):
        mug = {"kind": "mug", "color": "white", "head_index": 1}
        plan = dict(
            version="agentbench.initial-plan.v2",
            domain={},
            inventory=[
                dict(id="mug0", kind="mug", aliases=[], selector=mug),
            ],
            variants=[
                dict(
                    id="default",
                    edges=[],
                    nodes=[
                        dict(
                            id="n1",
                            action="hang",
                            goal="hang_by_handle",
                            object=mug,
                            instance_id="mug0",
                            mandatory_parameters=["target", "part"],
                            parameters={
                                "target": {"kind": "rack_hook", "free": True},
                                "part": "handle_opening",
                            },
                        )
                    ],
                )
            ],
        )
        row = item(
            "hang_mugs",
            "C_plan_partial",
            {"canonical_plan": plan, "variants": copy.deepcopy(plan["variants"])},
            "C",
        )
        body = [
            dict(
                id="select_hook",
                action="select",
                object={"kind": "peg", "group": "mug rack", "free": True},
                goal="compatible_peg",
                parameters={"count": 1},
            ),
            dict(
                id="pick",
                action="pick",
                object={"var": "item"},
                goal="secure_grasp",
                parameters={"held_part": "body", "free_part": {"part": "handle"}},
            ),
            dict(
                id="align",
                action="align",
                object={"var": "item", "part": "handle"},
                goal="hang_by_handle",
                parameters={"target": {"kind": "peg", "free": True}},
            ),
            dict(
                id="hang",
                action="hang",
                object={"var": "item"},
                goal="hang_by_handle",
                parameters={
                    "target": {"kind": "peg", "free": True},
                    "contact_part": {"part": "handle"},
                },
            ),
        ]
        answer = {
            "steps": [
                dict(
                    id="all_mugs",
                    action="for_each",
                    object={"all": {"kind": "mug"}},
                    goal="hang_by_handle",
                    parameters={"body": body},
                )
            ]
        }
        self.assertEqual(grade(row, answer)["score"], 1)
        for change in (
            "wrong_part",
            "wrong_target",
            "boolean_count",
            "bound_color_conflict",
        ):
            bad = copy.deepcopy(answer)
            steps = bad["steps"][0]["parameters"]["body"]
            if change == "wrong_part":
                steps[3]["parameters"]["contact_part"] = {"part": "rim"}
            elif change == "wrong_target":
                steps[3]["parameters"]["target"] = {"kind": "basket", "free": True}
            elif change == "boolean_count":
                steps[0]["parameters"]["count"] = True
            else:
                steps[2]["object"]["color"] = "red"
            with self.subTest(change=change):
                self.assertLess(grade(row, bad)["score"], 1)

    def test_conveyor_explicit_predicates_keep_roles_parameters_and_causal_order(self):
        candidate = {"kind": "plush_dog", "group": "conveyor"}
        definitions = [
            (
                "lift",
                {"kind": "basket"},
                "basket_above_initial_height",
                {"height_delta_m": 0.08, "comparison": "greater_than"},
                ["height_delta_m", "comparison"],
            ),
            ("match", {"kind": "arriving_candidate"}, "reference_image_match", {}, []),
            ("observe", {"kind": "conveyor"}, "candidate_arrival", {}, []),
            (
                "condition",
                {"kind": "arriving_candidate"},
                "reachable_candidate",
                {},
                [],
            ),
            ("pick", {"kind": "arriving_candidate"}, "matching_candidate", {}, []),
            (
                "place",
                {"kind": "selected_candidate"},
                "inside_basket",
                {"target": {"kind": "basket"}},
                ["target"],
            ),
        ]
        nodes = [
            dict(
                id=f"n{i}",
                action=a,
                object=o,
                goal=g,
                parameters=p,
                mandatory_parameters=m,
                instance_id=None,
            )
            for i, (a, o, g, p, m) in enumerate(definitions, 1)
        ]
        edges = [
            ["n1", "n2"],
            ["n1", "n3"],
            ["n3", "n4"],
            ["n2", "n5"],
            ["n4", "n5"],
            ["n5", "n6"],
        ]
        plan = dict(
            version="agentbench.initial-plan.v2",
            domain={},
            inventory=[],
            variants=[dict(id="default", nodes=nodes, edges=edges)],
        )
        row = item(
            "pick_from_conveyor_by_image",
            "C_plan_partial",
            {"canonical_plan": plan, "variants": copy.deepcopy(plan["variants"])},
            "C",
        )
        steps = [
            dict(
                id="lift",
                action="lift",
                object={"kind": "basket"},
                goal="basket_above_initial_height",
                parameters={"height_delta_m": 0.08, "comparison": "greater_than"},
            ),
            dict(
                id="arrive",
                action="wait",
                object=candidate,
                goal="candidate_arrival",
                parameters={},
            ),
            dict(
                id="match",
                action="select",
                object=candidate,
                goal="matching_candidate",
                parameters={
                    "count": 1,
                    "selection_criterion": "visual_reference_match",
                    "reference": {"kind": "image", "group": "board"},
                },
            ),
            dict(
                id="reach",
                action="wait",
                object=candidate,
                goal="reachable_candidate",
                parameters={},
            ),
            dict(
                id="pick",
                action="pick",
                object=candidate,
                goal="secure_grasp",
                parameters={"count": 1},
            ),
            dict(
                id="place",
                action="place",
                object=candidate,
                goal="inside_basket",
                parameters={"target": {"kind": "basket"}},
            ),
        ]
        self.assertEqual(grade(row, {"steps": steps})["score"], 1)
        string_reference = copy.deepcopy(steps)
        string_reference[2]["parameters"]["reference"] = "board_image"
        self.assertEqual(grade(row, {"steps": string_reference})["score"], 1)
        for change in (
            "missing_criterion",
            "wrong_reference",
            "pick_before_match",
            "wrong_goal",
            "different_candidate",
            "wrong_source",
            "boolean_count",
            "conflicting_position",
            "conflicting_group",
            "different_placement",
            "placement_position",
            "placement_group",
            "placement_before_pick",
        ):
            bad = copy.deepcopy(steps)
            if change == "missing_criterion":
                del bad[2]["parameters"]["selection_criterion"]
            elif change == "wrong_reference":
                bad[2]["parameters"]["reference"] = {"kind": "image", "group": "cup"}
            elif change == "pick_before_match":
                bad[2], bad[4] = bad[4], bad[2]
            elif change == "wrong_goal":
                bad[2]["goal"] = "compatible_peg"
            elif change == "different_candidate":
                bad[4]["object"] = {"kind": "figurine", "group": "conveyor"}
            elif change == "wrong_source":
                bad[1]["object"] = {"kind": "plush_dog", "group": "table"}
            elif change == "conflicting_position":
                bad[2]["object"] = dict(bad[2]["object"], position="left")
                bad[4]["object"] = dict(bad[4]["object"], position="right")
            elif change == "conflicting_group":
                bad[4]["object"] = dict(bad[4]["object"], group="table")
            elif change == "different_placement":
                bad[5]["object"] = dict(bad[5]["object"], kind="figurine")
            elif change == "placement_position":
                bad[4]["object"] = dict(bad[4]["object"], position="left")
                bad[5]["object"] = dict(bad[5]["object"], position="right")
            elif change == "placement_group":
                bad[5]["object"] = dict(bad[5]["object"], group="table")
            elif change == "placement_before_pick":
                bad[4], bad[5] = bad[5], bad[4]
            else:
                bad[4]["parameters"]["count"] = True
            with self.subTest(change=change):
                self.assertLess(grade(row, {"steps": bad})["score"], 1)

    def test_imitation_macro_tracks_only_explicitly_selected_counterpart(self):
        obj = {
            "kind": "task_object",
            "category": "watch",
            "group": "foreground",
            "head_index": 1,
        }
        nodes = [
            dict(
                id="n1",
                action="observe",
                object={"kind": "demonstration_group"},
                goal="remember_demonstration_order",
                parameters={},
                mandatory_parameters=[],
                instance_id=None,
            ),
            dict(
                id="n2",
                action="match",
                object=obj,
                goal="matching_foreground_counterpart",
                parameters={},
                mandatory_parameters=[],
                instance_id="watch",
            ),
            dict(
                id="n3",
                action="place",
                object=obj,
                goal="inside_near_basket_in_observed_order",
                parameters={"sequence_direction": "forward"},
                mandatory_parameters=["sequence_direction"],
                instance_id="watch",
            ),
        ]
        plan = dict(
            version="agentbench.initial-plan.v2",
            domain={},
            inventory=[
                dict(id="watch", kind="task_object", aliases=["watch"], selector=obj)
            ],
            variants=[
                dict(id="default", nodes=nodes, edges=[["n1", "n2"], ["n2", "n3"]])
            ],
        )
        row = item(
            "imitate_sorting_sequence",
            "C_plan_partial",
            {"canonical_plan": plan, "variants": copy.deepcopy(plan["variants"])},
            "C",
        )
        body = [
            dict(
                id="select",
                action="select",
                object={"group": "foreground objects"},
                goal="matching_foreground_counterpart",
                parameters={
                    "count": 1,
                    "target": {"var": "item"},
                    "selection_rule": "visual_reference_match",
                },
            ),
            dict(
                id="pick",
                action="pick",
                object={"group": "matching_foreground_counterpart"},
                goal="secure_grasp",
                parameters={},
            ),
            dict(
                id="place",
                action="place",
                object={"group": "matching_foreground_counterpart"},
                goal="inside_near_basket_in_observed_order",
                parameters={"target": {"kind": "basket"}},
            ),
        ]
        answer = {
            "steps": [
                dict(
                    id="observe",
                    action="observe",
                    object={"group": "background objects"},
                    goal="remember_demonstration_order",
                    parameters={},
                ),
                dict(
                    id="repeat",
                    action="for_each",
                    object={"all": {"group": "demonstrated objects in observed order"}},
                    goal="preserve_observed_order",
                    parameters={"body": body},
                ),
            ]
        }
        self.assertEqual(grade(row, answer)["score"], 1)
        for change in (
            "missing_rule",
            "wrong_target",
            "wrong_group",
            "place_before_selection",
            "move_demonstration",
            "wrong_count",
        ):
            bad = copy.deepcopy(answer)
            macro = bad["steps"][1]
            steps = macro["parameters"]["body"]
            if change == "missing_rule":
                del steps[0]["parameters"]["selection_rule"]
            elif change == "wrong_target":
                steps[0]["parameters"]["target"] = {"kind": "cup"}
            elif change == "wrong_group":
                macro["object"]["all"]["group"] = "conveyor objects"
            elif change == "place_before_selection":
                steps[0], steps[2] = steps[2], steps[0]
            elif change == "move_demonstration":
                steps[2]["object"] = {"var": "item"}
            else:
                steps[0]["parameters"]["count"] = 2
            with self.subTest(change=change):
                self.assertLess(grade(row, bad)["score"], 1)
        self.assertFalse(eq.selector_matches(dict(obj, group="demonstration"), obj))
        self.assertTrue(
            eq.selector_matches(
                {"group": "rear demonstration objects"}, {"kind": "demonstration_group"}
            )
        )
        self.assertFalse(
            eq.selector_matches(
                {"group": "unknown objects"}, {"kind": "demonstration_group"}
            )
        )

    def test_bound_material_members_can_fulfil_class_level_reference(self):
        inventory = [
            dict(
                id="b1",
                kind="building_material",
                aliases=["block"],
                selector={
                    "kind": "building_material",
                    "category": "block",
                    "color": "white",
                },
            ),
            dict(
                id="b2",
                kind="building_material",
                aliases=["block"],
                selector={
                    "kind": "building_material",
                    "category": "block",
                    "color": "white",
                },
            ),
            dict(
                id="board",
                kind="building_material",
                aliases=["board"],
                selector={"kind": "building_material", "category": "board"},
            ),
        ]
        nodes = [
            dict(
                id=f"n{i}",
                action="place",
                object={"kind": "building_material"},
                goal=goal,
                parameters={},
                mandatory_parameters=[],
                instance_id=None,
            )
            for i, goal in enumerate(("stable_supports", "supported_tower"), 1)
        ]
        plan = dict(
            version="agentbench.initial-plan.v2",
            domain={},
            inventory=inventory,
            variants=[dict(id="default", nodes=nodes, edges=[["n1", "n2"]])],
        )
        row = item(
            "build_tower",
            "C_plan_partial",
            {"canonical_plan": plan, "variants": copy.deepcopy(plan["variants"])},
            "C",
        )
        answer = {
            "steps": [
                dict(
                    id="base",
                    action="establish_base",
                    object={"all": {"kind": "block", "color": "white"}},
                    goal="stable_supports",
                    parameters={},
                ),
                dict(
                    id="board",
                    action="place",
                    object={"kind": "board"},
                    goal="supported_tower",
                    parameters={},
                ),
                dict(
                    id="finish",
                    action="complete",
                    object={"group": "assembled wooden blocks and boards"},
                    goal="supported_tower",
                    parameters={},
                ),
            ]
        }
        self.assertEqual(grade(row, answer)["score"], 1)
        wrong = copy.deepcopy(answer)
        wrong["steps"][0]["goal"] = "supported_tower"
        self.assertLess(grade(row, wrong)["score"], 1)
        self.assertTrue(
            eq.class_selector_matches(
                {"group": "outermost white blocks in the initial head image"},
                {"kind": "building_material"},
            )
        )
        self.assertFalse(
            eq.class_selector_matches(
                {"name": "cup near wooden blocks"}, {"kind": "building_material"}
            )
        )
        self.assertFalse(
            eq.class_selector_matches(
                {"kind": "wooden block"},
                {"kind": "building_material", "color": "white"},
            )
        )

    def test_explicit_symbol_and_pad_placement_can_state_both_obligations(self):
        obj = {"kind": "equation_symbol"}
        nodes = [
            dict(
                id="n1",
                action="select",
                object=obj,
                goal="valid_missing_symbol",
                parameters={"symbol": "+"},
                mandatory_parameters=["symbol"],
                instance_id=None,
            ),
            dict(
                id="n2",
                action="place",
                object=obj,
                goal="empty_equation_pad",
                parameters={"symbol": "+", "pad_index": 2},
                mandatory_parameters=["symbol", "pad_index"],
                instance_id=None,
            ),
        ]
        plan = dict(
            version="agentbench.initial-plan.v2",
            domain={},
            inventory=[],
            variants=[dict(id="default", nodes=nodes, edges=[["n1", "n2"]])],
        )
        row = item(
            "solve_equation",
            "C_plan_partial",
            {"canonical_plan": plan, "variants": copy.deepcopy(plan["variants"])},
            "C",
        )
        answer = {
            "steps": [
                dict(
                    id="place",
                    action="place",
                    object={"symbol": "+"},
                    goal="valid_missing_symbol",
                    parameters={"symbol": "+", "pad_index": 2},
                )
            ]
        }
        self.assertEqual(grade(row, answer)["score"], 1)
        for change in ("missing_pad", "wrong_pad", "wrong_symbol", "not_place"):
            bad = copy.deepcopy(answer)
            p = bad["steps"][0]
            if change == "missing_pad":
                del p["parameters"]["pad_index"]
            elif change == "wrong_pad":
                p["parameters"]["pad_index"] = 3
            elif change == "wrong_symbol":
                p["parameters"]["symbol"] = "-"
            else:
                p["action"] = "select"
            with self.subTest(change=change):
                self.assertLess(grade(row, bad)["score"], 1)


if __name__ == "__main__":
    unittest.main()
