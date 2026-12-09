"""Fresh initial B/C references from measured scenes and finite audited rules.

Previous grading references are intentionally not an input. Physical facts and
visual answerability are different: requirements describe the latter, without
approving unknown pixels or hiding a missing truth dependency.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

from .initial_scene import SceneFactMissing
from .instructions import InstructionError, load_table, model_instruction, table_sha256
from .storage import file_sha, fingerprint, read_json

RULES_PATH = Path(__file__).parent / "data/initial_task_rules.v2.json"


def load_task_rules():
    rules = read_json(RULES_PATH)
    if rules.get("schema") != "agentbench.initial-task-rules.v2":
        raise ValueError("unsupported_initial_task_rules")
    return rules


def audited_sources(contract):
    """Task-module digests the references were audited against: the original audit and any later source
    revision reviewed for this table (``reviewed_sources``: sha256 plus the review of what changed)."""
    return {contract["source_sha256"], *(row["sha256"] for row in contract.get("reviewed_sources", []))}


def fact(slot, subject, value):
    return {"slot": slot, "subject": subject, "value": copy.deepcopy(value)}


def unit_reference(facts):
    if not facts:
        raise SceneFactMissing("empty_initial_semantic_reference")
    identities = [(f["slot"], fingerprint(f["subject"])) for f in facts]
    if len(identities) != len(set(identities)):
        raise SceneFactMissing("ambiguous_initial_semantic_subjects")
    return {
        "required_units": [
            {
                "id": f"u{i}",
                "text_en": f["slot"] + " for " + str(f["subject"]),
                "canonical_fact": copy.deepcopy(f),
                "reference_answer": copy.deepcopy(f["value"]),
            }
            for i, f in enumerate(facts, 1)
        ],
        "exempt_tokens": [],
    }


class Dependencies:
    def __init__(self):
        self.labels, self.exempt = set(), set()
        self.requirements = {"visible": [], "readable": [], "semantic": []}

    def use(self, labels, *, view=None, readable=False, traits=()):
        labels = list(labels)
        self.labels.update(labels)
        for label in labels:
            if view:
                self.requirements["visible"].append({"label": label, "view": view})
            if readable:
                self.requirements["readable"].append(
                    {"label": label, "view": view or "any"}
                )
            for trait in traits:
                self.requirements["semantic"].append({"label": label, "trait": trait})

    def output(self):
        return {
            kind: list({fingerprint(row): row for row in rows}.values())
            for kind, rows in self.requirements.items()
        }


def require_labels(scene, *, prefix=None, category=None, minimum=1):
    labels = scene.labels(prefix=prefix, category=category)
    if len(labels) < minimum:
        raise SceneFactMissing("initial_required_inventory_missing", labels=labels)
    return labels


def exact_object(scene, label):
    if label not in scene.objects:
        raise SceneFactMissing("current_object_missing", labels=[label])
    return label


def registered_instruction(scene):
    """The model-facing instruction for this scene, or None outside the 17 tasks."""
    try:
        return model_instruction(scene.task_name, scene.objects)
    except InstructionError as error:
        raise SceneFactMissing(str(error)) from None


def instruction_for(scene, contract):
    registered = registered_instruction(scene)
    if registered is not None:
        return registered["text"]
    if contract.get("instructions"):
        if scene.instruction not in contract["instructions"]:
            raise SceneFactMissing("unsupported_current_task_instruction")
        return scene.instruction
    raise SceneFactMissing("task_instruction_generator_missing")


def position_names(scene, labels):
    ordered = scene.head_order(labels)
    if len(ordered) == 1:
        names = ["middle"]
    elif len(ordered) == 2:
        names = ["left", "right"]
    elif len(ordered) == 3:
        names = ["left", "middle", "right"]
    else:
        raise SceneFactMissing("unsupported_named_position_cardinality", labels=labels)
    return dict(zip(ordered, names))


def press_counts(scene, dependencies):
    labels = [exact_object(scene, "num0"), exact_object(scene, "num1")]
    dependencies.use(labels, view="any", readable=True, traits=["digit"])
    values = [scene.trait(label, "digit") for label in labels]
    if any(type(value) is not int or value < 0 for value in values):
        raise SceneFactMissing("invalid_current_card_count", labels=labels)
    # These assets use direct category indices in the audited native task;
    # do not silently turn a two-digit index into a modulo-ten press count.
    if any(
        scene.objects[label]["category_idx"] != value
        for label, value in zip(labels, values)
    ):
        raise SceneFactMissing("card_symbol_native_count_mismatch", labels=labels)
    return values


def predicate(scene, name, args):
    if not hasattr(scene, "predicate"):
        raise SceneFactMissing("initial_geometry_predicate_unavailable")
    value = scene.predicate(name, args)
    value = value.value if hasattr(value, "value") else value
    if type(value) is not bool:
        raise SceneFactMissing("initial_geometry_predicate_unknown")
    return value


def demonstration_groups(scene):
    groups = load_task_rules()["tasks"]["imitate_sorting_sequence"]["object_groups"]
    return tuple(
        [exact_object(scene, label) for label in groups[group]]
        for group in ("demonstration", "foreground")
    )


def available_cells(scene, dependencies):
    board = exact_object(scene, "checkerboard")
    pieces = require_labels(scene, prefix="player_piece") + require_labels(
        scene, prefix="opponent_piece"
    )
    dependencies.use([board], view="cam_head")
    dependencies.use(pieces)
    occupied = set()
    for piece in pieces:
        on_plane = predicate(
            scene,
            "is_A_point_above_B_point_by_z_range",
            {"label_A": piece, "label_B": board, "z_lower": 0.0, "z_upper": 0.02},
        )
        if not on_plane:
            continue
        # Match the current native empty-cell query, including its 5 cm
        # exclusion radius; an off-centre piece still blocks that cell.
        cells = [
            i
            for i in range(9)
            if predicate(
                scene,
                "is_A_xy_close_to_B_support_point",
                {
                    "label_A": piece,
                    "label_B": board,
                    "B_tag": f"cell/{i}",
                    "threshold": 0.05,
                },
            )
        ]
        if len(cells) > 1 or occupied.intersection(cells):
            raise SceneFactMissing(
                "ambiguous_or_duplicate_board_occupancy", labels=[piece]
            )
        occupied.update(cells)
    if not occupied:
        return list(range(1, 10))
    public_order = _public_cell_order(scene, board)
    return [
        index + 1
        for index, native_cell in enumerate(public_order)
        if native_cell not in occupied
    ]


def _public_cell_order(scene, board):
    """The question numbers current head-image rows, not native cell indices."""
    import numpy as np
    from .process_semantics import PredicateInterpreter

    try:
        interpreter = PredicateInterpreter(scene.frame, scene.measured_truth)
        camera = scene.snapshot.public["measurements"]["cameras"]["cam_head"]
        transform = np.asarray(camera["T_environment_camera_opencv"], dtype=float)
        intrinsic = np.asarray(camera["intrinsic_matrix"], dtype=float)
        pixels = {}
        for native in range(9):
            points, _ = interpreter.points(
                board, f"cell/{native}", kind="support", side="passive"
            )
            if len(points) != 1:
                raise SceneFactMissing(
                    "ambiguous_current_board_cell_center", labels=[board]
                )
            optical = np.linalg.solve(transform, np.r_[points[0][:3], 1.0])[:3]
            if not np.isfinite(optical).all() or optical[2] <= 0:
                raise SceneFactMissing(
                    "board_cell_projection_unavailable", labels=[board]
                )
            pixel = intrinsic @ optical
            pixels[native] = (pixel[:2] / pixel[2]).tolist()
        by_y = sorted(pixels, key=lambda i: pixels[i][1])
        rows = [by_y[start : start + 3] for start in (0, 3, 6)]
        if any(
            min(pixels[i][1] for i in lower) - max(pixels[i][1] for i in upper) <= 2
            for upper, lower in zip(rows, rows[1:])
        ):
            raise SceneFactMissing("ambiguous_head_board_row_numbering", labels=[board])
        output = []
        for row in rows:
            ordered = sorted(row, key=lambda i: pixels[i][0])
            if any(
                pixels[b][0] - pixels[a][0] <= 2 for a, b in zip(ordered, ordered[1:])
            ):
                raise SceneFactMissing(
                    "ambiguous_head_board_column_numbering", labels=[board]
                )
            output.extend(ordered)
        return output
    except SceneFactMissing:
        raise
    except (KeyError, AttributeError, ValueError, TypeError):
        raise SceneFactMissing(
            "current_head_cell_numbering_evidence_missing", labels=[board]
        ) from None


def equation(scene, dependencies):
    mats = require_labels(scene, prefix="mat")
    ids = {int(label[3:]) for label in mats if label[3:].isdigit()}
    targets = [label for label in scene.labels(prefix="t") if label[1:].isdigit()]
    present = {int(label[1:]): label for label in targets}
    has_tens = 5 in ids
    needed = {0, 1, 2, 4} | ({5} if has_tens else set())
    missing = sorted(needed - set(present))
    if len(missing) != 1 or not needed <= ids:
        raise SceneFactMissing("equation_requires_one_supported_empty_pad")
    dependencies.use(targets, view="any", readable=True, traits=["symbol"])
    dependencies.use(mats, view="cam_head")
    values = {
        index: scene.trait(label, "symbol")
        for index, label in present.items()
        if index in needed
    }
    missing_id = missing[0]
    operators = {
        "+": lambda a, b: a + b,
        "-": lambda a, b: a - b if a >= b else None,
        "*": lambda a, b: a * b,
        "/": lambda a, b: a // b if b and a % b == 0 else None,
    }
    accepted = []
    for candidate in (
        list(operators) if missing_id == 1 else [str(i) for i in range(10)]
    ):
        proposed = dict(values, **{})
        proposed[missing_id] = candidate
        try:
            a, b, result = int(proposed[0]), int(proposed[2]), int(proposed[4])
            if has_tens:
                result = result * 10 + int(proposed[5])
            operation = operators[proposed[1]]
        except (ValueError, KeyError, TypeError):
            raise SceneFactMissing(
                "current_equation_symbol_mapping_invalid", labels=targets
            ) from None
        if operation(a, b) == result:
            accepted.append(candidate)
    if not accepted:
        raise SceneFactMissing("current_equation_has_no_valid_symbol")
    ordered_mats = scene.head_order(mats)
    pad = f"mat{missing_id}"
    if pad not in ordered_mats:
        raise SceneFactMissing("current_empty_equation_pad_missing")
    tokens = [
        (
            "?"
            if int(label[3:]) == missing_id
            else "=" if int(label[3:]) == 3 else values.get(int(label[3:]))
        )
        for label in ordered_mats
    ]
    if any(token is None for token in tokens):
        raise SceneFactMissing("unsupported_current_equation_layout")
    # The source formula's logical positions must match this actual display.
    if [int(label[3:]) for label in ordered_mats] != sorted(ids):
        raise SceneFactMissing("current_equation_display_order_changed", labels=mats)
    return {
        "accepted_symbols": accepted,
        "equation_tokens": tokens,
        "empty_pad": pad,
        "pad_index": ordered_mats.index(pad) + 1,
    }


def doll_order(scene, dependencies):
    labels = require_labels(scene, prefix="doll")
    dependencies.use(labels, view="cam_head")
    initial = scene.head_order(labels)
    volumes = {}
    for label in labels:
        obj = scene.objects[label]
        extents = (
            obj.get("metadata", {})
            .get("geometry", {})
            .get("aligned_bbox", {})
            .get("extents")
        )
        scale = obj.get("scale")
        if (
            not isinstance(extents, list)
            or len(extents) != 3
            or not isinstance(scale, list)
            or len(scale) != 3
        ):
            raise SceneFactMissing("current_doll_geometry_size_missing", labels=[label])
        dimensions = [float(e) * float(s) for e, s in zip(extents, scale)]
        if any(not math.isfinite(x) or x <= 0 for x in dimensions):
            raise SceneFactMissing("invalid_current_doll_geometry_size", labels=[label])
        volumes[label] = math.prod(dimensions)
    ordered = sorted(labels, key=lambda label: volumes[label])
    if any(abs(volumes[b] - volumes[a]) <= 1e-9 for a, b in zip(ordered, ordered[1:])):
        raise SceneFactMissing("ambiguous_current_doll_size_order", labels=labels)
    return initial, ordered


def _dynamic_b(scene, rule, dependencies):
    builder = rule["builder"]
    if builder == "visible_goal_relative_order":
        labels = require_labels(scene, category="number")
        readable = scene.visible_labels(labels, readable=True)
        dependencies.use(readable, view="any", readable=True, traits=["digit"])
        dependencies.labels.update(labels)
        dependencies.exempt.update(set(labels) - set(readable))
        values = [scene.trait(label, "digit") for label in readable]
        exempt = [
            scene.trait(label, "digit") for label in labels if label not in readable
        ]
        if not values or set(values).intersection(exempt):
            raise SceneFactMissing("unreadable_or_ambiguous_digit_order", labels=labels)
        return {"value": sorted(values, reverse=True), "exempt_tokens": exempt}
    if builder == "category_basket_targets":
        baskets = require_labels(scene, prefix="basket", minimum=3)
        positions = position_names(scene, baskets)
        dependencies.use(baskets, view="cam_head", traits=["color"])
        facts = []
        for i in range(3):
            labels = require_labels(scene, prefix=f"cat{i}")
            category = scene.trait(labels[0], "kind")
            if any(scene.trait(label, "kind") != category for label in labels):
                raise SceneFactMissing("category_group_not_homogeneous", labels=labels)
            dependencies.use(labels, view="any", traits=["kind"])
            target = exact_object(scene, f"basket{i}")
            if positions[target] != ["left", "middle", "right"][i]:
                raise SceneFactMissing(
                    "instruction_native_basket_position_mismatch", labels=baskets
                )
            facts.append(
                fact(
                    "category_target",
                    category,
                    {
                        "basket_color": scene.trait(target, "color"),
                        "basket_position": positions[target],
                    },
                )
            )
        return unit_reference(facts)
    if builder == "uncover_target_order":
        labels = require_labels(scene, category="cube")
        positions = position_names(scene, labels)
        dependencies.use(labels, view="cam_head", traits=["color"])
        colors = {scene.trait(label, "color"): positions[label] for label in labels}
        if len(colors) != len(labels) or not {"red", "green", "blue"} <= set(colors):
            raise SceneFactMissing("unsupported_block_color_inventory", labels=labels)
        return {
            "value": [colors[color] for color in ("red", "green", "blue")],
            "exempt_tokens": [],
        }
    if builder == "demonstration_correspondence":
        aims, targets = demonstration_groups(scene)
        dependencies.use([*aims, *targets], view="any", traits=["kind"])
        facts = []
        for aim in aims:
            source = scene.objects[aim]
            matches = [
                label
                for label in targets
                if (
                    scene.objects[label]["category"],
                    scene.objects[label]["category_idx"],
                )
                == (source["category"], source["category_idx"])
            ]
            if len(matches) != 1:
                raise SceneFactMissing(
                    "ambiguous_current_demo_correspondence", labels=[aim, *matches]
                )
            facts.append(
                fact(
                    "correspondence",
                    scene.trait(aim, "kind"),
                    scene.trait(matches[0], "kind"),
                )
            )
        return unit_reference(facts)
    if builder == "available_placement_cells":
        return {"value": available_cells(scene, dependencies), "exempt_tokens": []}
    if builder == "bottle_bowl_binding":
        bottles = require_labels(scene, prefix="bottle_")
        bowls = require_labels(scene, prefix="bowl_")
        bpos, rpos = position_names(scene, bottles), position_names(scene, bowls)
        dependencies.use([*bottles, *bowls], view="cam_head", traits=["color"])
        facts = []
        for i in range(3):
            bottle, bowl = exact_object(scene, f"bottle_{i}"), exact_object(
                scene, f"bowl_{i}"
            )
            facts.append(
                fact(
                    "category_target",
                    {
                        "kind": "bottle",
                        "color": scene.trait(bottle, "color"),
                        "position": bpos[bottle],
                    },
                    {
                        "kind": "bowl",
                        "color": scene.trait(bowl, "color"),
                        "position": rpos[bowl],
                    },
                )
            )
        return unit_reference(facts)
    if builder == "outflow_target":
        bowls = scene.head_order(require_labels(scene, prefix="bowl_"))
        dependencies.use(bowls, view="cam_head")
        return unit_reference(
            [
                fact(
                    "outflow_target",
                    {"kind": "bowl", "head_index": i},
                    "opening_or_interior",
                )
                for i, _ in enumerate(bowls, 1)
            ]
        )
    if builder == "source_receiver_binding":
        bottle, cup = exact_object(scene, "bottle"), exact_object(scene, "cup")
        dependencies.use([bottle, cup], view="cam_head")
        side = scene.relative(bottle, cup)
        return unit_reference(
            [
                fact("source", "liquid_transfer", f"{side}_bottle"),
                fact(
                    "receiver",
                    "liquid_transfer",
                    f"{'right' if side == 'left' else 'left'}_handled_cup",
                ),
            ]
        )
    if builder == "press_requirements":
        left, right = press_counts(scene, dependencies)
        return unit_reference(
            [
                fact("press_count", "left_red_button", left),
                fact("press_count", "right_red_button", right),
                fact("confirm_after", "blue_button", "each_red_phase_complete"),
            ]
        )
    if builder == "objects_and_destination":
        bottles = require_labels(scene, prefix="bottle")
        bin_label = exact_object(scene, "dustbin")
        dependencies.use([*bottles, bin_label], view="cam_head")
        dependencies.use(bottles, traits=["color"])
        sides = {scene.relative(bin_label, label) for label in bottles}
        if len(sides) != 1:
            raise SceneFactMissing(
                "dustbin_position_requires_explicit_current_binding",
                labels=[bin_label, *bottles],
            )
        destination = f"inside_{sides.pop()}_dustbin"
        return unit_reference(
            [
                fact(
                    "destination", f"{scene.trait(label, 'color')}_bottle", destination
                )
                for label in bottles
            ]
        )
    if builder == "missing_symbol":
        values = equation(scene, dependencies)["accepted_symbols"]
        return {"value": values[0], "accepted_values": values, "exempt_tokens": []}
    if builder == "final_size_order":
        initial, ordered = doll_order(scene, dependencies)
        return {
            "value": [initial.index(label) + 1 for label in ordered],
            "exempt_tokens": [],
        }
    raise SceneFactMissing("initial_task_rule_builder_missing")


def compile_task_reference(scene, item, public):
    """Return a fresh private reference and its current evidence dependencies."""
    rules = load_task_rules()
    qid = item["question_id"]
    if qid not in rules["questions"]:
        raise SceneFactMissing("initial_task_question_not_registered")
    rule = rules["questions"][qid]
    if (
        any(
            item[key] != rule[key] for key in ("task_name", "dimension", "scoring_type")
        )
        or scene.task_name != rule["task_name"]
    ):
        raise SceneFactMissing("initial_task_question_scope_changed")
    if public.get("question_en") != rule["question_en"]:
        raise SceneFactMissing("initial_task_public_question_changed")
    contract = rules["tasks"][scene.task_name]
    if scene.source_proof.get("task_source_sha256") not in audited_sources(contract):
        raise SceneFactMissing("initial_task_source_not_audited")
    if (
        public.get("public_instruction_en", public.get("instruction"))
        != scene.instruction
    ):
        raise SceneFactMissing("current_instruction_not_in_public_input")
    if instruction_for(scene, contract) != scene.instruction:
        raise SceneFactMissing("current_instruction_scene_binding_mismatch")
    dependencies = Dependencies()
    if rule["builder"] == "fixed_facts":
        reference = unit_reference(rule["facts"])
    elif rule["builder"] == "fixed_value":
        reference = {"value": copy.deepcopy(rule["value"]), "exempt_tokens": []}
    elif rule["builder"] == "complete_plan":
        from .initial_plan_rules import compile_initial_plan

        reference = compile_initial_plan(scene, dependencies)
    else:
        reference = _dynamic_b(scene, rule, dependencies)
    provenance = {
        **copy.deepcopy(scene.source_proof),
        "method": "audited_current_initial_task_rule",
        "compiler": rules["version"],
        "registry_sha256": file_sha(RULES_PATH),
        "question_id": qid,
        "instruction_sha256": fingerprint(scene.instruction),
        "compiled_reference_sha256": fingerprint(reference),
    }
    registered = registered_instruction(scene)
    if registered is not None:
        provenance["model_instruction"] = {
            "table_version": load_table()["version"],
            "table_sha256": table_sha256(),
            "parameters": copy.deepcopy(registered["parameters"]),
        }
    return {
        "reference": reference,
        "required_object_labels": sorted(dependencies.labels),
        "exempt_object_labels": sorted(dependencies.exempt),
        "requirements": dependencies.output(),
        "provenance": provenance,
    }
