"""Read-only legal high-level actions for all 16 native task families.

Boolean projections use the audited interpreter rather than flattened atoms.
Stateful predicates are only their original calls at the cutoff; no replay.
Unknown obligations block the whole legal set, never become ``False``.
"""

from __future__ import annotations

import copy
import itertools

from ..process_semantics import (
    PredicateInterpreter,
    _TaskEvaluator,
    _Unknown,
    _atoms,
    _canonical_program,
    _combine,
    _object_program,
    _program,
    _programs,
    _project,
    load_task_spec,
)
from ..storage import fingerprint

CLEANUP = {"all_robot_back_to_origin", "is_robot_back_to_origin", "is_all_gripper_open"}
STABILITY = {
    "is_not_moved",
    "is_functional_point_not_moved",
    "is_functional_point_not_moved_for_steps",
}
SUBJECT = ("label", "label_A", "label_A_list", "label_list", "labels")


def action(skill, obj=None, **parameter):
    return dict(skill=skill, object=obj, parameter=parameter)


def _single(value):
    return value[0] if isinstance(value, list) and len(value) == 1 else value


def actual_success(view):
    env = view["frames"][-1].get("reward_state", {}).get("environment", {})
    if _single(env.get("end_flag")) is True and _single(env.get("success")) is True:
        return True
    proof = view.get("formal_outcome", {})
    return bool(
        isinstance(proof, dict)
        and proof.get("outcome") == "success"
        and proof.get("verified") is True
        and proof.get("native_step_id") == view["frames"][-1].get("native_step_id")
        and proof.get("sha256")
    )


class RuleContext:
    def __init__(self, view, mapping):
        self.view, self.mapping = view, mapping
        self.reverse = {value: key for key, value in mapping.items()}
        self.frame = view["frames"][-1]
        self.registration = (
            view.get("registration") or view["frames"][0]["reward_state"]
        )
        self.interpreter = PredicateInterpreter(
            self.frame,
            view["truths"][-1],
            initial_frame=view["frames"][0],
            initial_truth=view["truths"][0],
            particles=view.get("particles"),
        )
        self.actions = []
        self.facts = {}

    def known(self, value, reason="native_condition_unknown"):
        if value.value is None:
            raise _Unknown(reason + ":" + ",".join(value.reasons))
        return value.value

    def programs(self, collection="check_list"):
        return _programs(self.registration, collection)

    def evaluate(self, program, *, ignore=()):
        projected = _project(program, ignore=ignore)
        if projected is None:
            raise _Unknown("native_program_projection_empty")
        return _program(self.interpreter, projected)

    def goal(self, *, index=0, collection="check_list", stability=True):
        return self.evaluate(
            self.programs(collection)[index],
            ignore=CLEANUP | (set() if stability else STABILITY),
        )

    def object_goal(
        self, program, label, *, names=None, ignore=CLEANUP, subject_keys=SUBJECT
    ):
        projected = _project(program, ignore=ignore, names=names)
        if projected is None:
            raise _Unknown("native_object_program_missing:" + label)
        value = _object_program(
            self.interpreter, projected, label, subject_keys=subject_keys
        )
        if value is None:
            raise _Unknown("native_object_obligation_missing:" + label)
        return value

    def public(self, label):
        label = self.interpreter.label(label)
        if label not in self.mapping:
            raise _Unknown("native_public_binding_missing:" + label)
        return self.mapping[label]

    def add(self, skill, native=None, **parameter):
        self.actions.append(
            action(
                skill, self.public(native) if native is not None else None, **parameter
            )
        )

    def cleanup(self, program):
        """Choose only genuinely outstanding registered cleanup operations."""
        relevant = list(_atoms(program))
        open_atoms = [atom for atom in relevant if atom[0] == "is_all_gripper_open"]
        back_atoms = [
            atom
            for atom in relevant
            if atom[0] in {"all_robot_back_to_origin", "is_robot_back_to_origin"}
        ]
        if open_atoms:
            opened = self.known(
                _combine(
                    (self.interpreter.evaluate(*atom) for atom in open_atoms), "all"
                ),
                "cleanup_open_unknown",
            )
            if not opened:
                self.add("RELEASE_GRIPPERS")
                return
        if back_atoms:
            returned = self.known(
                _combine(
                    (self.interpreter.evaluate(*atom) for atom in back_atoms), "all"
                ),
                "cleanup_return_unknown",
            )
            if not returned:
                self.add("RETURN_ARMS")
                return
        # WAIT is justified by known completed geometry and a still-pending
        # registered success/sequence check, never by unknown stability.
        if self.known(
            self.evaluate(program, ignore=CLEANUP), "pending_native_check_unknown"
        ):
            self.add("WAIT")
        else:
            raise _Unknown("cleanup_registered_goal_not_ready")

    def obligation(self, name, obj=None):
        """Accept only archive-verified, cutoff/source-bound obligation proofs."""
        key = name if obj is None else name + ":" + obj
        record = self.view.get("obligations", {}).get(key)
        if not isinstance(record, dict):
            return None
        sources = set(self.view.get("verified_obligation_source_hashes", []))
        if (
            record.get("archive_verified") is not True
            or record.get("source_sha256") not in sources
            or record.get("cutoff_step") != self.frame.get("native_step_id")
        ):
            return None
        if type(record.get("value")) is not bool:
            return None
        return record["value"]


def _arrange(c):
    goal = c.programs()[0]
    pairs = {}
    for name, args in _atoms(goal):
        if name == "is_AB_xy_distance_within_threshold":
            pairs[c.interpreter.label(args["label_A"])] = c.interpreter.label(
                args["label_B"]
            )
    if not pairs:
        raise _Unknown("digit_pad_bindings_missing")
    for label, target in pairs.items():
        good = c.known(c.object_goal(goal, label), "digit_pose_unknown")
        if not good:
            c.add("PLACE_DIGIT_ON_PAD", label, target=c.public(target))
    if not c.actions:
        c.cleanup(goal)


def _classify(c):
    goal = c.programs()[0]
    bindings = {}
    for name, args in _atoms(goal):
        if name == "is_all_A_in_B":
            values = args.get("label_A_list", args.get("label_A"))
            values = (
                _single(values) if values and isinstance(values[0], list) else values
            )
            if not isinstance(values, list):
                values = [values]
            for label in values:
                bindings[c.interpreter.label(label)] = c.interpreter.label(
                    args["label_B"]
                )
    if not bindings:
        raise _Unknown("category_container_bindings_missing")
    for label, target in bindings.items():
        good = c.known(
            c.object_goal(
                goal,
                label,
                names={
                    "is_all_A_in_B",
                    "is_all_A_z_lower_than_B_bbox_zmax",
                    "is_A_in_B",
                    "is_A_z_lower_than_B_bbox_zmax",
                },
            ),
            "category_instance_location_unknown",
        )
        if not good:
            c.add("SORT_INTO_CONTAINER", label, target=c.public(target))
    if not c.actions:
        if not c.known(c.goal(), "complete_category_goal_unknown"):
            raise _Unknown("category_goal_not_explained_by_instance_locations")
        c.cleanup(goal)


def _imitation(c):
    evaluator = _TaskEvaluator(
        load_task_spec("imitate_sorting_sequence"),
        c.view["frames"],
        c.view["truths"],
        c.view.get("particles", {}),
        c.registration,
    )
    special = evaluator.special()
    c.facts["sequence_state"] = special["stage_id"]
    if special["reasons"]:
        raise _Unknown(";".join(special["reasons"]))
    for row in special["actions"]:
        skill = row["skill"]
        if skill == "RESET_ARMS":
            c.cleanup(c.programs()[-1])
        else:
            params = dict(row.get("parameter") or {})
            if "target" in params:
                params["target"] = c.public(params["target"])
            c.add(skill, row["object"], **params)
    c.interpreter.results.extend(evaluator.interpreter.results)


def _cover(c):
    initial = c.programs()
    remaining = c.frame["reward_state"].get("check_list", [[]])[0]
    consumed = len(initial) - len(remaining)
    if consumed < 0 or _canonical_program(initial[consumed:]) != _canonical_program(
        remaining
    ):
        raise _Unknown("cover_native_queue_not_suffix")
    program = initial[min(consumed, len(initial) - 1)]
    for name, args in _atoms(program):
        if name not in {
            "is_A_covered_by_any_of_B",
            "is_A_not_covered_by_any_of_B",
            "is_axis_up",
        }:
            continue
        good = c.known(c.interpreter.evaluate(name, args), "cover_geometry_unknown")
        if good:
            continue
        if name == "is_axis_up":
            c.add("INVERT_CUP", args["label"])
        else:
            c.add(
                (
                    "COVER_BLOCK"
                    if name == "is_A_covered_by_any_of_B"
                    else "UNCOVER_BLOCK"
                ),
                args["label_A"],
            )
    if not c.actions:
        c.cleanup(program)


def _press(c):
    initial = c.programs()
    remaining = c.frame["reward_state"]["check_list"][0]
    consumed = len(initial) - len(remaining)
    if consumed < 0 or _canonical_program(initial[consumed:]) != _canonical_program(
        remaining
    ):
        raise _Unknown("button_native_queue_not_suffix")
    queries = c.frame["reward_state"].get("query_list", [[]])[0]
    if len(queries) != 3 or any(len(q) < 3 for q in queries):
        raise _Unknown("button_query_counters_unavailable")
    nleft, nright = queries[0][1], queries[1][1]
    if any(type(value) is not int or value < 0 for value in (nleft, nright, consumed)):
        raise _Unknown("button_native_counts_invalid")
    # Every consumed down has to agree with the separately registered edge
    # counter. Native queue up>.9 is not query rearm>.95.
    expected = [
        min((consumed + 1) // 2, nleft),
        min(max(0, (consumed - (2 * nleft + 2) + 1) // 2), nright),
        int(consumed >= 2 * nleft + 1) + int(consumed >= 2 * nleft + 2 * nright + 3),
    ]
    if [q[2] for q in queries] != expected:
        raise _Unknown("button_query_and_native_segment_mismatch")
    if not remaining:
        raise _Unknown("native_button_checks_complete_without_proven_terminal_success")
    atoms = list(_atoms(remaining[0]))
    buttons = [
        atom
        for atom in atoms
        if atom[0] in {"is_joint_position_above_ratio", "is_joint_position_below_ratio"}
    ]
    if len(buttons) != 1:
        raise _Unknown("button_active_goal_not_unique")
    name, args = buttons[0]
    label = c.interpreter.label(args["label"])
    if name == "is_joint_position_above_ratio" and c.known(
        c.interpreter.evaluate(name, args), "button_release_height_unknown"
    ):
        c.cleanup(remaining[0])
        return
    # A down phase without an above query cache must first rearm by release.
    if name == "is_joint_position_below_ratio":
        cache = (
            c.frame["reward_state"]
            .get("parser", {})
            .get("joint_ratio_transition_state", [{}])[0]
        )
        phase = next(
            (
                row.get("value")
                for row in cache.get("entries", [])
                if row.get("key") == [label, "press", 0.95, 0.5]
            ),
            None,
        )
        if phase != "above":
            above = c.known(
                c.interpreter.evaluate(
                    "is_joint_position_above_ratio", dict(args, percentage=0.95)
                ),
                "button_rearm_state_unknown",
            )
            if not above:
                c.add("RELEASE_BUTTON", label, tag="press")
                return
    c.add(
        "RELEASE_BUTTON" if name == "is_joint_position_above_ratio" else "PRESS_BUTTON",
        label,
        tag="press",
    )


def _key_handover(c):
    proven = c.obligation("handover", "KEY")
    if proven is not None:
        return proven
    history = c.view.get("motion_history")
    if not isinstance(history, list):
        return None
    commands = [row.get("response", row) for row in history]
    arms = {
        row.get("arm", row.get("arm_tag", "")).removesuffix("_arm")
        for row in commands
        if row.get("mode") in {"reach", "fine", "gripper", "move", "grasp"}
    }
    arms.discard("")
    if len(arms) == 1:
        receiver = "right" if "left" in arms else "left"
        # Absence of a receiving action is decisive only with the immutable
        # measured open receiver throughout the complete saved history.
        for frame in c.view["frames"]:
            opening = frame.get("_native_gripper_open_normalized")
            if (
                not isinstance(opening, list)
                or len(opening) != 2
                or opening[0 if receiver == "left" else 1] < 0.8
            ):
                return None
        return False
    return None


def _key(c):
    program = c.programs()[0]
    goal = c.known(c.goal(), "key_goal_unknown")
    if goal:
        c.cleanup(program)
        return
    handover = _key_handover(c)
    c.facts["handover_completed"] = handover
    if handover is None:
        raise _Unknown("key_handover_ownership_history_unproven")
    if handover is False:
        c.add("HANDOVER_KEY", "key", target="OTHER_HAND")
        return
    c.add("INSERT_AND_TURN_KEY", "key", target="KEY_SLOT")
    atoms = list(_atoms(program))
    alignment = [
        atom
        for atom in atoms
        if atom[0] in {"is_AB_xy_distance_within_threshold", "is_axis_up"}
    ]
    alignment.extend(
        atom
        for atom in atoms
        if atom[0] == "is_axis_aligned" and atom[1].get("project_plane") != "xy"
    )
    if not alignment:
        raise _Unknown("key_alignment_native_program_missing")
    aligned = c.known(
        _combine((c.interpreter.evaluate(*atom) for atom in alignment), "all"),
        "key_alignment_unknown",
    )
    depth = [atom for atom in atoms if atom[0] == "is_A_depth_in_B"]
    inserted = aligned and c.known(
        _combine((c.interpreter.evaluate(*atom) for atom in depth), "all"),
        "key_depth_unknown",
    )
    if not aligned:
        c.add("ALIGN_KEY_TO_SLOT", "key", target="KEY_SLOT")
    if inserted:
        c.add("TURN_INSERTED_KEY", "key", target="KEY_SLOT")


def _released(c, obj):
    return c.obligation("released", obj)


def _pack(c):
    program = c.programs()[0]
    upright = c.object_goal(
        program, "box", names={"is_axis_up"}, subject_keys=("label",)
    )
    # Per-object long-axis comparisons are written box→object in native code;
    # they belong to that object's local goal, not the common box pose.
    common_alignment = _project(
        program,
        names={"is_axis_aligned"},
        arguments={"label_A": "box", "label_B": None},
    )
    box = c.known(
        _combine(
            [upright]
            + (
                [_program(c.interpreter, common_alignment)]
                if common_alignment is not None
                else []
            ),
            "all",
        ),
        "box_pose_unknown",
    )
    if not box:
        c.add("ALIGN_BOX", "box", pose="UPRIGHT_LONG_AXIS_LEFT_RIGHT")
        return
    for label in ("shoe", "hammer", "car", "electric_toothbrush"):
        local = c.known(
            c.object_goal(program, label, subject_keys=("label", "label_A", "label_B")),
            "pack_local_geometry_unknown",
        )
        if not local:
            c.add("PACK_OBJECT", label, target="BOX", front="LEFT")
            return
        released = _released(c, c.public(label))
        if released is None:
            raise _Unknown("object_release_ownership_unproven:" + c.public(label))
        if not released:
            c.add("RELEASE_OBJECT", label, target="BOX")
            return
    c.cleanup(program)


def _store(c):
    program = c.programs()[0]
    for label in ("tape_measure", "hammer", "pliers", "wrench"):
        # Native success uses quaternion alignment, unlike score entries.
        p_program = copy.deepcopy(program)
        for name, args in _atoms(p_program):
            if name == "is_A_functional_point_close_to_B_functional_point":
                args["is_align_qpos"] = False
        position = c.known(
            c.object_goal(p_program, label, subject_keys=("label_A", "label_B")),
            "tool_position_unknown",
        )
        complete = c.known(
            c.object_goal(program, label, subject_keys=("label_A", "label_B")),
            "tool_full_pose_unknown",
        )
        target = c.public(label) + "_SLOT"
        if not position:
            c.add("STORE_TOOL", label, target=target, pose="MATCH_SLOT")
            return
        if not complete:
            c.add("ALIGN_TOOL", label, target=target, pose="MATCH_SLOT")
            c.add("STORE_TOOL", label, target=target, pose="MATCH_SLOT")
            return
        released = _released(c, c.public(label))
        if released is None:
            raise _Unknown("object_release_ownership_unproven:" + c.public(label))
        if not released:
            c.add("RELEASE_OBJECT", label, target=target)
            return
    c.cleanup(program)


def _toy(c):
    program = c.programs()[0]
    groups = [
        (range(0, 4), "PEG_0"),
        (range(4, 7), "PEG_1"),
        (range(7, 9), "PEG_2"),
        (range(9, 10), "PEG_3"),
    ]
    for indices, peg in groups:
        labels = {"block" + str(index) for index in indices}
        atoms = [row for row in _atoms(program) if row[1].get("label_A") in labels]
        if not atoms:
            raise _Unknown("toy_group_native_program_missing")
        states = [
            (row, c.known(c.interpreter.evaluate(*row), "toy_group_geometry_unknown"))
            for row in atoms
        ]
        if all(value for _, value in states):
            continue
        peg_atoms = [
            row for row, _ in states if row[0] == "is_A_xy_close_to_B_support_point"
        ]
        # The registered source anchors the first piece to the peg and the
        # others through a tight XY chain. Resolve the peg for *every* piece
        # before assigning a broken chain edge to a particular object.
        if not peg_atoms:
            raise _Unknown("toy_group_peg_binding_missing")
        peg_args = peg_atoms[0][1]
        near = {
            label: c.known(
                c.interpreter.evaluate(
                    "is_A_xy_close_to_B_support_point", dict(peg_args, label_A=label)
                ),
                "toy_piece_peg_position_unknown",
            )
            for label in labels
        }
        bad = {label for label in labels if not near[label]}
        for (name, args), good in states:
            if not good and name == "is_A_depth_in_B":
                bad.add(args["label_A"])
            if not good and name == "is_AB_xy_distance_within_threshold":
                a, b = args["label_A"], args["label_B"]
                # Either near-peg endpoint can be recentered to repair an
                # opposite-side tolerance error. Never move an already correct
                # piece away from its peg to chase an off-peg neighbour.
                if near.get(a) and near.get(b):
                    bad.update((a, b))
        for label in sorted(bad):
            c.add("PLACE_TOY_PIECE", label, target=peg, pose="ALIGNED_AND_SEATED")
        if not c.actions:
            raise _Unknown("toy_group_defect_not_bound_to_a_specific_piece")
        return
    c.cleanup(program)


def _fold(c):
    program = c.programs("trigger_check_list")[0]
    for side in ("left", "right"):
        projected = _project(
            program,
            names={
                "is_garment_pointA_close_to_pointB_by_x_range",
                "is_garment_pointA_close_to_pointB_by_y_range",
            },
            arguments={"point_A": side + "_sleeve"},
        )
        if projected is None:
            raise _Unknown("garment_sleeve_program_missing:" + side)
        if not c.known(
            _program(c.interpreter, projected), "garment_live_functional_points_unknown"
        ):
            c.add(
                "FOLD_SLEEVE",
                "target",
                side=side.upper(),
                target="OPPOSITE_CHEST_REGION",
            )
            return
    if not c.known(c.evaluate(program, ignore=CLEANUP), "garment_hem_shape_unknown"):
        c.add("FOLD_HEM", "target", target="SHOULDER_REGION", pose="ALIGNED_HEM")
        return
    entry = c.registration.get("trigger_check_list", [[]])[0][0]
    guard = entry[0]
    if not isinstance(guard, list) or not guard:
        raise _Unknown("garment_native_release_return_trigger_missing")
    # trigger_check keeps the opening/return edge in entry[0], separately from
    # the cloth geometry in entry[1]; _programs intentionally returns only [1].
    c.cleanup([*guard, *program])


def _hang(c):
    program = c.programs()[0]
    for label in sorted(
        label
        for label in c.mapping
        if c.mapping[label].startswith("MUG_") and c.mapping[label][4:].isdigit()
    ):
        # Keep original stability observations. Unavailable stability is not
        # permission to invent WAIT or treat a stable mug as unfinished.
        if not c.known(
            c.object_goal(program, label), "mug_full_geometry_or_stability_unknown"
        ):
            c.add(
                "HANG_MUG",
                label,
                target="MUG_RACK",
                pose="HANDLE_ON_COMPATIBLE_SUPPORT",
            )
    if not c.actions:
        c.cleanup(program)


def _bowls(c):
    goal = c.programs()[0]
    if c.known(c.goal(), "bowl_full_goal_unknown"):
        c.cleanup(goal)
        return
    labels = sorted(
        label for label in c.mapping if c.mapping[label].startswith("BOWL_")
    )
    if len(labels) != 3:
        raise _Unknown("three_bowl_inventory_required")
    stack_geometry = _project(goal, names={"is_stacked"})
    if stack_geometry is None:
        raise _Unknown("native_complete_bowl_stack_geometry_missing")
    if c.known(
        _program(c.interpreter, stack_geometry), "bowl_common_stack_geometry_unknown"
    ):
        # A common three-bowl stack with a tilted top needs a specific axis
        # repair, not a fabricated additional placement. Resolve the native
        # lowest-bowl selector and its stricter 7-degree role at this cutoff.
        for name, args in _atoms(goal):
            if name == "is_axis_up" and not c.known(
                c.interpreter.evaluate(name, args), "bowl_role_orientation_unknown"
            ):
                label = c.interpreter.label(args["label"], args.get("label_args"))
                c.add("ALIGN_BOWL", label, pose="UPRIGHT_FOR_STACK")
        if c.actions:
            return
    pair_program = c.programs("score_list")[0]
    # Native score is an OR of six ordered pair branches. Evaluate each branch
    # as its actual AND, not every orientation requirement as mandatory.
    branches = []

    def discover(node):
        if not isinstance(node, list):
            return
        atoms = list(_atoms(node))
        stacks = [atom for atom in atoms if atom[0] == "is_stacked"]
        if len(stacks) == 1:
            values = _single(
                stacks[0][1].get("label_list", stacks[0][1].get("labels", []))
            )
            if (
                isinstance(values, list)
                and len(values) == 2
                and all(isinstance(label, str) for label in values)
            ):
                branches.append((node, values))
                return
        for child in node:
            if isinstance(child, list):
                discover(child)

    discover(pair_program)
    if not branches:
        raise _Unknown("native_ordered_bowl_pair_branches_missing")
    valid_pairs = []
    for branch, pair in branches:
        if c.known(c.evaluate(branch, ignore=CLEANUP), "bowl_pair_geometry_unknown"):
            # Infer top/bottom from actual current Z, not label-list order.
            pair.sort(key=lambda label: c.interpreter.pose(label)[2])
            valid_pairs.append(tuple(pair))
    if valid_pairs:
        for bottom, top in valid_pairs:
            remaining = next(label for label in labels if label not in {bottom, top})
            c.add("STACK_BOWL", remaining, target=c.public(top), relation="ON_TOP")
            upright = c.known(
                c.interpreter.evaluate(
                    "is_axis_up", dict(label=remaining, axis=[0, 0, 1], threshold=45)
                ),
                "remaining_bowl_top_orientation_unknown",
            )
            if not upright:
                c.add("ALIGN_BOWL", remaining, pose="UPRIGHT_FOR_STACK")
    else:
        lowest = min(labels, key=lambda label: c.interpreter.pose(label)[2])
        for label in labels:
            upright = c.known(
                c.interpreter.evaluate(
                    "is_axis_up", dict(label=label, axis=[0, 0, 1], threshold=7)
                ),
                "bowl_base_orientation_unknown",
            )
            role_upright = c.known(
                c.interpreter.evaluate(
                    "is_axis_up",
                    dict(
                        label=label,
                        axis=[0, 0, 1],
                        threshold=7 if label == lowest else 45,
                    ),
                ),
                "bowl_current_role_orientation_unknown",
            )
            if not role_upright:
                c.add("ALIGN_BOWL", label, pose="UPRIGHT_FOR_STACK")
            if upright:
                for upper in labels:
                    if upper != label:
                        c.add(
                            "STACK_BOWL",
                            upper,
                            target=c.public(label),
                            relation="ON_TOP",
                        )


def _tower(c):
    full = c.programs()[0]
    if c.known(c.goal(stability=False), "tower_current_goal_unknown"):
        c.cleanup(full)
        return
    atoms = list(_atoms(full))
    scores = c.programs("score_list")
    if len(scores) != 3:
        raise _Unknown("tower_three_registered_layers_required")

    def checks(name, **bindings):
        found = [
            row
            for row in atoms
            if row[0] == name
            and all(row[1].get(key) == value for key, value in bindings.items())
        ]
        if not found:
            raise _Unknown("tower_role_native_predicate_missing:" + name)
        return found

    def native(name, **bindings):
        rows = checks(name, **bindings)
        return c.known(
            _combine((c.interpreter.evaluate(*row) for row in rows), "all"),
            "tower_role_geometry_unknown",
        )

    def upright(label):
        return native("is_axis_up", label=label)

    def above(a, b):
        return native("is_A_up_B", label_A=a, label_B=b)

    def align(label):
        # Original positive/negative axis alternatives remain an OR subtree.
        projected = _project(
            full, names={"is_axis_aligned"}, arguments={"label_A": label}
        )
        if projected is None:
            return True
        return c.known(
            _program(c.interpreter, projected), "tower_axis_alternatives_unknown"
        )

    def circle(a, b):
        return native("is_A_in_B_support_circle", label_A=a, label_B=b)

    def target_pair(a, b):
        values = sorted(
            (c.public(a), c.public(b)), key=lambda item: int(item.rsplit("_", 1)[1])
        )
        return "TOP_OF_PAIR_" + "_".join(values)

    pairs = [
        ("block1", "block2"),
        ("block5", "block6"),
        ("block1", "block6"),
        ("block5", "block2"),
    ]
    up = {
        label: upright(label)
        for label in ("block0", "block1", "block2", "block5", "block6")
    }
    relations = {
        (a, b): above(a, b)
        for a, b in (
            ("block0", label) for label in ("block1", "block2", "block5", "block6")
        )
    }
    valid_base_pairs = [
        (a, b)
        for a, b in pairs
        if up["block0"]
        and up[a]
        and up[b]
        and relations[("block0", a)]
        and relations[("block0", b)]
    ]
    base = c.known(
        c.evaluate(scores[0], ignore=CLEANUP | STABILITY), "tower_base_geometry_unknown"
    )
    if not base:
        if not up["block0"]:
            c.add("ALIGN_TOWER_COMPONENT", "block0", pose="UPRIGHT")
        for a, b in pairs:
            ready = True
            for label in (a, b):
                if not up[label]:
                    c.add("ALIGN_TOWER_COMPONENT", label, pose="UPRIGHT")
                    ready = False
                # TABLE is an explicit support-role macro, independent of a
                # guessed hidden XY placement. A raised support is lowered to
                # its captured initial tabletop band before the bridge moves.
                initial_z = c.interpreter.pose(label, initial=True)[2]
                current_z = c.interpreter.pose(label)[2]
                min_gap = min(
                    row[1].get("z_threshold_min", 0.025)
                    for row in checks("is_A_up_B", label_A="block0", label_B=label)
                )
                on_initial_table_band = abs(current_z - initial_z) < min_gap
                if not on_initial_table_band:
                    c.add("PLACE_TOWER_COMPONENT", label, target="TABLE", level="BASE")
                    ready = False
            if ready and (
                not up["block0"]
                or not relations[("block0", a)]
                or not relations[("block0", b)]
            ):
                c.add(
                    "PLACE_TOWER_COMPONENT",
                    "block0",
                    target=target_pair(a, b),
                    level="BASE",
                )
        if not c.actions:
            raise _Unknown("tower_base_repair_prerequisites_unproven")
        return
    if not valid_base_pairs:
        raise _Unknown("tower_base_source_and_role_geometry_disagree")

    def movable(label):
        # A support can move only when another currently valid complete base
        # remains. A hypothetical future replacement never licenses extraction.
        return any(label not in pair for pair in valid_base_pairs)

    middle = c.known(
        c.evaluate(scores[1], ignore=CLEANUP | STABILITY),
        "tower_middle_geometry_unknown",
    )
    if not middle:
        for left, right in itertools.product(
            ("block1", "block5"), ("block2", "block6")
        ):
            support_ready = {}
            for label in (left, right):
                support_ready[label] = above(label, "block0") and up[label]
                if not support_ready[label] and movable(label):
                    c.add(
                        "PLACE_TOWER_COMPONENT",
                        label,
                        target="TOP_OF_COMPONENT_0",
                        level="MIDDLE",
                    )
                    if not up[label]:
                        c.add("ALIGN_TOWER_COMPONENT", label, pose="UPRIGHT")
            if not all(support_ready.values()):
                continue
            board_ready = (
                above("block7", left)
                and above("block7", right)
                and circle("block7", "block0")
            )
            board_up = upright("block7")
            if not board_ready or not board_up:
                c.add(
                    "PLACE_TOWER_COMPONENT",
                    "block7",
                    target=target_pair(left, right),
                    level="MIDDLE",
                )
            if not board_up:
                c.add("ALIGN_TOWER_COMPONENT", "block7", pose="UPRIGHT")
        if not c.actions:
            raise _Unknown("tower_middle_repair_prerequisites_unproven")
        return

    for label, support in (("block3", "block7"), ("block4", "block3")):
        positioned = above(label, support) and circle(label, support)
        up_ok, axis_ok = upright(label), align(label)
        if not positioned:
            c.add(
                "PLACE_TOWER_COMPONENT",
                label,
                target="TOP_OF_" + c.public(support),
                level="TOP",
            )
        if not up_ok:
            c.add("ALIGN_TOWER_COMPONENT", label, pose="UPRIGHT")
        if not axis_ok:
            c.add("ALIGN_TOWER_COMPONENT", label, pose="MATCH_SUPPORT_AXIS")
        if not positioned or not up_ok or not axis_ok:
            return
    # Full source also requires all otherwise unused components to remain up.
    for index in range(8):
        label = "block" + str(index)
        if not upright(label):
            c.add("ALIGN_TOWER_COMPONENT", label, pose="UPRIGHT")
    if not c.actions:
        raise _Unknown("tower_incomplete_geometry_without_proven_repair")


RULES = {
    "arrange_largest_number": _arrange,
    "build_tower": _tower,
    "classify_objects_by_language": _classify,
    "cover_blocks": _cover,
    "fold_clothes": _fold,
    "hang_mugs": _hang,
    "imitate_sorting_sequence": _imitation,
    "insert_key": _key,
    "pack_objects_into_box": _pack,
    "play_stacking_toy": _toy,
    "press_by_number": _press,
    "stack_bowls": _bowls,
    "store_tools_in_toolbox": _store,
}
TERMINAL_ONLY = {"solve_equation", "push_T", "pick_from_conveyor_by_image"}


def legal_actions(view, task_name, mapping):
    context = RuleContext(view, mapping)
    reasons = []
    if actual_success(view):
        return [action("STOP")], [], dict(actual_success=True, predicate_evaluations=[])
    env = context.frame.get("reward_state", {}).get("environment", {})
    if _single(env.get("end_flag")) is True or _single(env.get("success")) is False:
        return (
            [],
            ["failed_terminal_checkpoint_has_no_legal_continuation"],
            dict(actual_success=False, predicate_evaluations=[]),
        )
    try:
        if task_name in TERMINAL_ONLY:
            raise _Unknown("success_only_checkpoint_requires_actual_native_termination")
        if task_name not in RULES:
            raise _Unknown("unsupported_native16_task")
        RULES[task_name](context)
    except (_Unknown, KeyError, IndexError, TypeError, ValueError) as error:
        reasons = [
            (
                str(error)
                if isinstance(error, _Unknown)
                else "native_rule_signal_missing_or_invalid:" + type(error).__name__
            )
        ]
        context.actions = []
    unique = {fingerprint(row): row for row in context.actions}
    if not unique and not reasons:
        reasons = ["no_proven_legal_next_action"]
    return (
        [unique[key] for key in sorted(unique)],
        reasons,
        dict(
            actual_success=False,
            predicate_evaluations=context.interpreter.results,
            **context.facts,
        ),
    )
