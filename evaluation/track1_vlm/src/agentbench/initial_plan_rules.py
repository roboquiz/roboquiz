"""Finite complete-plan recipes instantiated from the current reset scene.

This is the initial C question, separate from the one-next-action process C3.
References never contain a future demonstrated order or future opponent move.
"""

from __future__ import annotations

import copy
from itertools import combinations

from .initial_scene import SceneFactMissing
from .initial_task_rules import (
    available_cells,
    demonstration_groups,
    equation,
    exact_object,
    position_names,
    press_counts,
    registered_instruction,
    require_labels,
)

PLAN_VERSION = "agentbench.initial-plan.v2"


def _labels(value):
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [label for child in value for label in _labels(child)]
    return []


def _atoms(tree):
    if (
        isinstance(tree, list)
        and len(tree) == 2
        and isinstance(tree[0], str)
        and isinstance(tree[1], dict)
    ):
        yield tree
    elif isinstance(tree, list):
        for child in tree:
            yield from _atoms(child)


# RoboQuiz's simulator scores some tasks through a prompt adapter instead of the native check list, which then
# registers nothing; their targets are the scene's movable pieces of the kind the container takes.
PROMPT_SCORED_TARGETS = {"stack_base": ("Rigid", "stackingblocks")}


def targets(scene, container):
    """Current registered bindings, rather than a previous layout's inventory."""
    labels = set()
    atoms = list(_atoms(scene.registration.get("check_list", [[]])[0]))
    for name, args in atoms:
        if container in _labels(args.get("label_B")):
            labels.update(_labels(args.get("label_A", args.get("label_A_list"))))
    if not atoms and container in PROMPT_SCORED_TARGETS:
        kind, category = PROMPT_SCORED_TARGETS[container]
        labels = {label for label, obj in scene.objects.items() if obj["kind"] == kind and obj["category"] == category}
    labels.intersection_update(scene.objects)
    labels.discard(container)
    if not labels:
        raise SceneFactMissing(
            "registered_current_plan_targets_missing", labels=[container]
        )
    return sorted(labels)


class Plan:
    def __init__(self, scene, dependencies):
        self.scene, self.dependencies = scene, dependencies
        self.inventory, self.nodes, self.edges = {}, [], []
        self.domain, self.variants = {}, None

    def bind(self, labels, kind, **attributes):
        labels = list(labels)
        head_indices = {}
        if len(labels) > 1:
            try:
                if set(self.scene.visible_labels(labels, view="cam_head")) == set(
                    labels
                ):
                    head_indices = {
                        label: i
                        for i, label in enumerate(self.scene.head_order(labels), 1)
                    }
            except SceneFactMissing:
                # A generic for_each plan remains expressible; do not invent
                # image identities or visibility for a hidden/ambiguous group.
                pass
        selectors = []
        for label in labels:
            exact_object(self.scene, label)
            selector = {"kind": kind, **attributes}
            semantic = self.scene.objects[label].get("semantic", {})
            for trait in ("color", "digit", "symbol"):
                if trait in semantic and trait not in selector:
                    selector[trait] = copy.deepcopy(semantic[trait])
            public_type = semantic.get("kind")
            if kind in ("task_object", "building_material", "tool") and public_type:
                selector.setdefault("category", public_type)
            if kind == "toy_piece" and semantic.get("shape"):
                # Grader v2 (2026-10-21): the public piece shape lets a step
                # naming "the star" bind to a star piece, so the instructed
                # group order is checked instead of matching pieces blindly.
                selector.setdefault("category", semantic["shape"])
            if label in head_indices:
                selector["head_index"] = head_indices[label]
                self.dependencies.use([label], view="cam_head")
            if (
                label in self.inventory
                and self.inventory[label]["selector"] != selector
            ):
                raise SceneFactMissing("plan_inventory_role_conflict", labels=[label])
            self.inventory[label] = {
                "id": label,
                "kind": kind,
                "aliases": [public_type] if public_type and public_type != kind else [],
                "selector": selector,
            }
            self.dependencies.use([label])
            selectors.append(selector)
        return selectors

    def add(
        self,
        action,
        kind,
        goal,
        *,
        object=None,
        parameters=None,
        mandatory=(),
        instance=None,
        after=(),
    ):
        nid = f"n{len(self.nodes) + 1}"
        node = {
            "id": nid,
            "action": action,
            "object": copy.deepcopy(object or {"kind": kind}),
            "goal": goal,
            "parameters": copy.deepcopy(parameters or {}),
            "mandatory_parameters": list(mandatory),
            "instance_id": instance,
        }
        self.nodes.append(node)
        self.edges.extend([[before, nid] for before in after])
        return nid

    def each(
        self, labels, kind, action, goal, *, parameters=None, mandatory=(), after=()
    ):
        selectors = self.bind(labels, kind)
        return [
            self.add(
                action,
                kind,
                goal,
                object=selector,
                parameters=parameters,
                mandatory=mandatory,
                instance=label,
                after=after,
            )
            for label, selector in zip(labels, selectors)
        ]

    def reset(self, after):
        return self.add("reset", "robot_arm", "arm_home", after=after)

    def finish(self):
        variants = self.variants or [
            {"id": "default", "nodes": self.nodes, "edges": self.edges}
        ]
        canonical = {
            "version": PLAN_VERSION,
            "variants": variants,
            "inventory": list(self.inventory.values()),
            "domain": self.domain,
        }
        # The vendor manifest validator receives a readable mirror generated
        # from the SAME fresh nodes, not an independently cached previous DAG.
        raw_variants = [
            {
                "id": v["id"],
                "edges": copy.deepcopy(v["edges"]),
                "nodes": [
                    {
                        "id": n["id"],
                        "text_en": f"{n['action']} {n['object']} to {n['goal']}",
                        "critical_fact_ids": [],
                    }
                    for n in v["nodes"]
                ],
            }
            for v in variants
        ]
        return {
            "canonical_plan": canonical,
            "variants": raw_variants,
            "grounded_facts": [
                {"id": "current_instruction", "value": self.scene.instruction},
                {"id": "current_inventory", "value": sorted(self.inventory)},
            ],
            "reference_answer_en": "The finite high-level plan is defined by the current canonical DAG.",
            "candidate_ids_are_private": True,
        }


def in_registered_order(scene, labels):
    """Order the scene labels by the categories the model-facing instruction names."""
    order = (registered_instruction(scene) or {}).get("parameters", {}).get(
        "registered_order"
    )
    if not order:
        raise SceneFactMissing("registered_order_missing")
    rank = {}
    for label in labels:
        category = scene.objects[label]["category"]
        if category not in order or category in rank.values():
            raise SceneFactMissing("registered_order_object_unbound", labels=[label])
        rank[label] = category
    if len(rank) != len(order):
        raise SceneFactMissing("registered_order_object_unbound", labels=list(labels))
    return sorted(labels, key=lambda label: order.index(rank[label]))


def compile_initial_plan(scene, dependencies):
    task, p = scene.task_name, Plan(scene, dependencies)
    if task == "arrange_largest_number":
        labels = require_labels(scene, category="number")
        rank = p.add(
            "sort",
            "digit_block",
            "descending_digit_order",
            parameters={"key": "digit_value", "direction": "descending"},
            mandatory=["key", "direction"],
        )
        places = p.each(
            labels,
            "digit_block",
            "place",
            "pads_in_descending_order",
            parameters={"target": {"kind": "pad"}},
            mandatory=["target"],
            after=[rank],
        )
        p.reset(places)
    elif task == "build_tower":
        labels = require_labels(scene, prefix="block")
        p.bind(labels, "building_material")
        base = p.add("place", "building_material", "stable_supports")
        p.add("place", "building_material", "supported_tower", after=[base])
    elif task == "classify_objects_by_language":
        ends = []
        baskets = require_labels(scene, prefix="basket", minimum=3)
        positions = position_names(scene, baskets)
        dependencies.use(baskets, view="cam_head", traits=["color"])
        for i in range(3):
            labels = require_labels(scene, prefix=f"cat{i}")
            category = scene.trait(labels[0], "kind")
            dependencies.use(labels, traits=["kind"])
            target = exact_object(scene, f"basket{i}")
            color = scene.trait(target, "color")
            dependencies.use([target])
            # Bind the whole current category group. When its members are
            # observable, head indices distinguish legal individual steps;
            # binding one label at a time loses that public identity.
            for label, selector in zip(
                labels, p.bind(labels, "task_object", category=category)
            ):
                ends.append(
                    p.add(
                        "place",
                        "task_object",
                        "inside_basket",
                        object=selector,
                        parameters={
                            "target": {
                                "kind": "basket",
                                "color": color,
                                "position": positions[target],
                            }
                        },
                        mandatory=["target"],
                        instance=label,
                    )
                )
        p.reset(ends)
    elif task == "cover_blocks":
        dependencies.use(require_labels(scene, category="cube", minimum=3))
        previous = p.add("observe", "block", "remember_initial_colors")
        for position in ("left", "middle", "right"):
            previous = p.add(
                "cover",
                "block",
                "cover_block",
                object={"kind": "block", "position": position},
                after=[previous],
            )
        for color in ("red", "green", "blue"):
            previous = p.add(
                "uncover",
                "block",
                "uncover_block",
                object={"kind": "block", "color": color},
                after=[previous],
            )
    elif task == "fold_clothes":
        labels = scene.labels(kind="Garment")
        if not labels:
            raise SceneFactMissing("current_garment_missing")
        dependencies.use(labels)
        order = (registered_instruction(scene) or {}).get("parameters", {}).get(
            "registered_order"
        )
        if order != ["left_sleeve", "right_sleeve", "bottom"]:
            raise SceneFactMissing("registered_order_missing")
        previous = []
        for part in order:
            if part == "bottom":
                node = p.add("fold", "garment", "compact_garment", after=previous)
            else:
                node = p.add(
                    "fold",
                    "garment",
                    "fold_sleeve",
                    object={"kind": "garment", "part": part},
                    after=previous,
                )
            previous = [node]
        p.reset(previous)
    elif task == "hang_mugs":
        p.each(
            require_labels(scene, prefix="mug"),
            "mug",
            "hang",
            "hang_by_handle",
            parameters={
                "target": {"kind": "rack_hook", "free": True},
                "part": "handle_opening",
            },
            mandatory=["target", "part"],
        )
    elif task == "imitate_sorting_sequence":
        aims, labels = demonstration_groups(scene)
        dependencies.use(aims)
        observe = p.add(
            "observe", "demonstration_group", "remember_demonstration_order"
        )
        ends = []
        for label, selector in zip(
            labels, p.bind(labels, "task_object", group="foreground")
        ):
            match = p.add(
                "match",
                "task_object",
                "matching_foreground_counterpart",
                object=selector,
                instance=label,
                after=[observe],
            )
            ends.append(
                p.add(
                    "place",
                    "task_object",
                    "inside_near_basket_in_observed_order",
                    object=selector,
                    parameters={"sequence_direction": "forward"},
                    mandatory=["sequence_direction"],
                    instance=label,
                    after=[match],
                )
            )
        p.add(
            "sort",
            "execution_group",
            "preserve_observed_order",
            parameters={"sequence_direction": "forward"},
            mandatory=["sequence_direction"],
            after=ends,
        )
    elif task == "insert_key":
        dependencies.use([exact_object(scene, "key"), exact_object(scene, "slot")])
        pick = p.add("pick", "key", "hold_key")
        handover = p.add("handover", "key", "other_hand", after=[pick])
        insert = p.add(
            "insert",
            "key",
            "key_slot",
            parameters={"target": {"kind": "slot"}},
            mandatory=["target"],
            after=[handover],
        )
        p.add("turn", "key", "turn_while_inserted", after=[insert])
    elif task == "insert_tubes":
        labels = require_labels(scene, prefix="tube")
        labels = [
            label
            for label in labels
            if scene.objects[label]["category"] in ("test_tube", "tube")
        ]
        if not labels:
            raise SceneFactMissing("current_tube_inventory_missing")
        p.each(
            labels,
            "tube",
            "insert",
            "free_compatible_rack_opening",
            parameters={"target": {"kind": "rack_opening", "free": True}},
            mandatory=["target"],
        )
    elif task == "make_toast":
        labels = [
            label
            for label in require_labels(scene, prefix="bread_")
            if label[6:].isdigit()
        ]
        if len(labels) < 2:
            raise SceneFactMissing(
                "current_bread_slice_inventory_missing", labels=labels
            )
        p.bind(labels, "bread_slice")
        # Every actual pair is legal; never freeze the previous layout's first
        # two slices as a mandatory choice.
        select = p.add(
            "select",
            "bread_slice",
            "two_distinct_bread_slices",
            parameters={"count": 2},
            mandatory=["count"],
        )
        variants = []
        for first, second in combinations(labels, 2):
            nodes = [copy.deepcopy(p.nodes[0])]
            for index, label in enumerate((first, second), 2):
                nodes.append(
                    {
                        "id": f"n{index}",
                        "action": "place",
                        "object": {"kind": "bread_slice"},
                        "goal": "toaster_slot",
                        "parameters": {"target": {"kind": "toaster_slot"}},
                        "mandatory_parameters": ["target"],
                        "instance_id": label,
                    }
                )
                nodes[-1]["object"] = copy.deepcopy(p.inventory[label]["selector"])
            nodes.append(
                {
                    "id": "n4",
                    "action": "press",
                    "object": {"kind": "toaster_lever"},
                    "goal": "toaster_lever_down",
                    "parameters": {},
                    "mandatory_parameters": [],
                    "instance_id": None,
                }
            )
            variants.append(
                {
                    "id": f"pair:{first}:{second}",
                    "nodes": nodes,
                    "edges": [
                        [select, "n2"],
                        [select, "n3"],
                        ["n2", "n4"],
                        ["n3", "n4"],
                    ],
                }
            )
        p.variants = variants
    elif task == "pack_objects_into_box":
        labels = in_registered_order(scene, targets(scene, "box"))
        previous = []
        for label, selector in zip(labels, p.bind(labels, "task_object")):
            # Objects go in the registered order; for one object, placing it
            # and turning its front to the left may happen in either order
            # (user decision, 2026-10-19).
            place = p.add(
                "place",
                "task_object",
                "inside_box",
                object=selector,
                parameters={"target": {"kind": "box"}},
                mandatory=["target"],
                instance=label,
                after=previous,
            )
            orient = p.add(
                "orient",
                "task_object",
                "front_faces_left",
                object=selector,
                instance=label,
                after=previous,
            )
            previous = [place, orient]
        p.reset(previous)
    elif task == "pick_from_conveyor_by_image":
        dependencies.use(
            [exact_object(scene, "basket"), exact_object(scene, "photo")], view="any"
        )
        lift = p.add(
            "lift",
            "basket",
            "basket_above_initial_height",
            parameters={"height_delta_m": 0.08, "comparison": "greater_than"},
            mandatory=["height_delta_m", "comparison"],
        )
        match = p.add(
            "match", "arriving_candidate", "reference_image_match", after=[lift]
        )
        arrival = p.add("observe", "conveyor", "candidate_arrival", after=[lift])
        reach = p.add(
            "condition", "arriving_candidate", "reachable_candidate", after=[arrival]
        )
        pick = p.add(
            "pick", "arriving_candidate", "matching_candidate", after=[match, reach]
        )
        p.add(
            "place",
            "selected_candidate",
            "inside_basket",
            parameters={"target": {"kind": "basket"}},
            mandatory=["target"],
            after=[pick],
        )
    elif task == "play_stacking_toy":
        labels = targets(scene, "stack_base")
        groups = (registered_instruction(scene) or {}).get("parameters", {}).get(
            "groups"
        )
        if not groups:
            raise SceneFactMissing("registered_order_missing")
        rank = {group["category_idx"]: i for i, group in enumerate(groups)}
        if any(scene.objects[label]["category_idx"] not in rank for label in labels):
            raise SceneFactMissing("registered_order_object_unbound", labels=labels)
        labels = sorted(
            labels, key=lambda label: (rank[scene.objects[label]["category_idx"]], label)
        )
        selectors = dict(zip(labels, p.bind(labels, "toy_piece")))
        select = p.add("select", "toy_piece", "all_movable_pieces")
        before, places = [select], []
        for i in range(len(groups)):
            current = []
            for label in labels:
                if rank[scene.objects[label]["category_idx"]] != i:
                    continue
                align = p.add(
                    "align",
                    "toy_piece",
                    "piece_opening_to_peg",
                    object=selectors[label],
                    parameters={"target": {"kind": "compatible_peg"}},
                    mandatory=["target"],
                    instance=label,
                    after=before,
                )
                current.append(
                    p.add(
                        "place",
                        "toy_piece",
                        "peg_engaged",
                        object=selectors[label],
                        parameters={"target": {"kind": "compatible_peg"}},
                        mandatory=["target"],
                        instance=label,
                        after=[align],
                    )
                )
            if current:
                before = current
                places.extend(current)
        p.reset(places)
    elif task == "play_tic_tac_toe":
        cells = available_cells(scene, dependencies)
        if not cells:
            raise SceneFactMissing("initial_game_already_full")
        own = p.add("select", "game", "assigned_own_pieces")
        move = p.add("place", "game", "empty_cell", after=[own])
        rounds = (len(cells) - 1) // 2
        p.domain["remaining_game_rounds"] = rounds
        previous = move
        for _ in range(rounds):
            wait = p.add("wait", "game", "opponent_turn", after=[previous])
            previous = p.add("place", "game", "empty_cell", after=[wait])
        p.add("complete", "game", "board_full", after=[previous])
    elif task == "plug_in_charger":
        dependencies.use(
            [exact_object(scene, "charger"), exact_object(scene, "socket")]
        )
        select = p.add(
            "select",
            "charger",
            "compatible_socket",
            parameters={"target": {"kind": "power_strip_socket"}},
            mandatory=["target"],
        )
        grip = p.add("grasp", "charger", "body_with_prongs_free", after=[select])
        align = p.add("align", "charger", "prongs_to_socket", after=[grip])
        p.add(
            "insert",
            "charger",
            "socket_engaged",
            parameters={"target": {"kind": "power_strip_socket"}},
            mandatory=["target"],
            after=[align],
        )
    elif task == "pour_by_language":
        previous, stops = None, []
        bottles = require_labels(scene, prefix="bottle_")
        for bottle in bottles:
            index = int(bottle.split("_")[-1])
            bowl = exact_object(scene, f"bowl_{index}")
            color = scene.trait(bottle, "color")
            target_color = scene.trait(bowl, "color")
            dependencies.use([bottle, bowl], traits=["color"])
            selector = p.bind([bottle], "bottle", color=color)[0]
            pour = p.add(
                "pour",
                "bottle",
                "liquid_into_receiver",
                object=selector,
                parameters={"target": {"kind": "bowl", "color": target_color}},
                mandatory=["target"],
                instance=bottle,
                after=[previous] if previous else [],
            )
            stop = p.add(
                "stop_flow",
                "bottle",
                "flow_stopped",
                object=selector,
                instance=bottle,
                after=[pour],
            )
            previous = p.add(
                "orient",
                "bottle",
                "target_orientation",
                object=selector,
                parameters={"direction": "upright"},
                mandatory=["direction"],
                instance=bottle,
                after=[stop],
            )
            stops.append(previous)
        p.reset(stops)
    elif task == "pour_liquid_into_cup":
        dependencies.use([exact_object(scene, "bottle"), exact_object(scene, "cup")])
        grip = p.add("grasp", "bottle", "hold_bottle")
        align = p.add(
            "align",
            "bottle",
            "liquid_into_receiver",
            parameters={"target": {"kind": "cup"}},
            mandatory=["target"],
            after=[grip],
        )
        pour = p.add(
            "pour",
            "bottle",
            "liquid_into_receiver",
            parameters={"target": {"kind": "cup"}},
            mandatory=["target"],
            after=[align],
        )
        p.add("stop_flow", "bottle", "flow_stopped", after=[pour])
    elif task == "press_by_number":
        counts = press_counts(scene, dependencies)
        previous = None
        for side, count in zip(("left", "right"), counts):
            if count:
                previous = p.add(
                    "press",
                    "button",
                    "card_count",
                    object={"kind": "button", "position": side, "color": "red"},
                    parameters={"count": count},
                    mandatory=["count"],
                    after=[previous] if previous else [],
                )
            previous = p.add(
                "press",
                "button",
                "confirm",
                object={"kind": "button", "color": "blue"},
                parameters={"count": 1},
                mandatory=["count"],
                after=[previous] if previous else [],
            )
        p.reset([previous])
    elif task == "push_T":
        dependencies.use([exact_object(scene, "t"), exact_object(scene, "target_t")])
        push = p.add("push", "T_block", "slide_on_table")
        position = p.add(
            "align",
            "T_block",
            "target_position",
            parameters={"target": {"kind": "T_pad"}},
            mandatory=["target"],
            after=[push],
        )
        p.add(
            "align",
            "T_block",
            "target_orientation",
            parameters={"target": {"kind": "T_pad"}},
            mandatory=["target"],
            after=[position],
        )
    elif task == "put_bottles_into_dustbin":
        labels = require_labels(scene, prefix="bottle")
        dependencies.use([exact_object(scene, "dustbin")])
        selectors = p.bind(labels, "bottle")
        variants = []
        # The instruction makes handover conditional. Each coherent variant
        # chooses its own subset; optional operations neither lose precision
        # nor become secretly mandatory for all four current bottles.
        for mask in range(2 ** len(labels)):
            p.nodes, p.edges = [], []
            for i, (label, selector) in enumerate(zip(labels, selectors)):
                previous = p.add(
                    "pick", "bottle", "hold_bottle", object=selector, instance=label
                )
                if mask & (1 << i):
                    previous = p.add(
                        "handover",
                        "bottle",
                        "other_hand",
                        object=selector,
                        instance=label,
                        after=[previous],
                    )
                p.add(
                    "place",
                    "bottle",
                    "inside_dustbin",
                    object=selector,
                    parameters={"target": {"kind": "dustbin"}},
                    mandatory=["target"],
                    instance=label,
                    after=[previous],
                )
            variants.append(
                {
                    "id": f"handover_subset:{mask}",
                    "nodes": copy.deepcopy(p.nodes),
                    "edges": copy.deepcopy(p.edges),
                }
            )
        p.variants = variants
    elif task == "solve_equation":
        facts = equation(scene, dependencies)
        solve = p.add(
            "sort",
            "equation",
            "solve_initial_equation",
            parameters={"equation_tokens": facts["equation_tokens"]},
            mandatory=["equation_tokens"],
        )
        variants = []
        for symbol in facts["accepted_symbols"]:
            select = {
                "id": "n2",
                "action": "select",
                "object": {"kind": "equation_symbol"},
                "goal": "valid_missing_symbol",
                "parameters": {"symbol": symbol},
                "mandatory_parameters": ["symbol"],
                "instance_id": None,
            }
            place = {
                "id": "n3",
                "action": "place",
                "object": {"kind": "equation_symbol"},
                "goal": "empty_equation_pad",
                "parameters": {"symbol": symbol, "pad_index": facts["pad_index"]},
                "mandatory_parameters": ["symbol", "pad_index"],
                "instance_id": None,
            }
            reset = {
                "id": "n4",
                "action": "reset",
                "object": {"kind": "robot_arm"},
                "goal": "arm_home",
                "parameters": {},
                "mandatory_parameters": [],
                "instance_id": None,
            }
            variants.append(
                {
                    "id": "symbol:" + symbol,
                    "nodes": [copy.deepcopy(p.nodes[0]), select, place, reset],
                    "edges": [[solve, "n2"], ["n2", "n3"], ["n3", "n4"]],
                }
            )
        p.variants = variants
    elif task == "sort_nesting_dolls_by_size":
        p.bind(require_labels(scene, prefix="doll"), "doll")
        size = p.add(
            "sort",
            "doll",
            "physical_size_ascending",
            parameters={"key": "physical_size", "direction": "ascending"},
            mandatory=["key", "direction"],
        )
        row = p.add("reposition", "doll", "single_row", after=[size])
        p.add(
            "sort",
            "doll",
            "ascending_size_left_to_right",
            parameters={"key": "physical_size", "direction": "ascending"},
            mandatory=["key", "direction"],
            after=[row],
        )
    elif task == "stack_bowls":
        labels = require_labels(scene, prefix="bowl", minimum=2)
        p.bind(labels, "bowl")
        variants = []
        for base in labels:
            nodes = [
                {
                    "id": "n1",
                    "action": "establish_base",
                    "object": copy.deepcopy(p.inventory[base]["selector"]),
                    "goal": "supported_base_bowl",
                    "parameters": {},
                    "mandatory_parameters": [],
                    "instance_id": base,
                }
            ]
            for index, label in enumerate(
                (label for label in labels if label != base), 2
            ):
                nodes.append(
                    {
                        "id": f"n{index}",
                        "action": "place",
                        "object": copy.deepcopy(p.inventory[label]["selector"]),
                        "goal": "one_aligned_stable_stack",
                        "parameters": {},
                        "mandatory_parameters": [],
                        "instance_id": label,
                    }
                )
            variants.append(
                {
                    "id": "base:" + base,
                    "nodes": nodes,
                    "edges": [["n1", n["id"]] for n in nodes[1:]],
                }
            )
        p.variants = variants
    elif task == "store_tools_in_toolbox":
        labels = in_registered_order(
            scene,
            [
                exact_object(scene, label)
                for label in ("hammer", "pliers", "wrench", "tape_measure")
            ],
        )
        previous = []
        for label in labels:
            selector = p.bind([label], "tool", category=label)[0]
            previous = [
                p.add(
                    "place",
                    "tool",
                    "matching_oriented_tool_recess",
                    object=selector,
                    parameters={"target": {"kind": "matching_toolbox_recess"}},
                    mandatory=["target"],
                    instance=label,
                    after=previous,
                )
            ]
        p.reset(previous)
    elif task == "sweep_blocks":
        dependencies.use(
            [exact_object(scene, "broom"), exact_object(scene, "broom_shovel")]
        )
        labels = require_labels(scene, prefix="cube")
        pick = p.add("pick", "broom", "hold_broom")
        handover = p.add("handover", "broom", "right_hand", after=[pick])
        p.each(
            labels,
            "block",
            "sweep",
            "bristle_sweep_into_dustpan",
            parameters={"target": {"kind": "dustpan"}},
            mandatory=["target"],
            after=[handover],
        )
    else:
        raise SceneFactMissing("initial_complete_plan_task_not_registered")
    return p.finish()
