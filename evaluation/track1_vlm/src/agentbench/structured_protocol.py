"""Public, model-independent answer protocol; never imports evaluator truth."""

from __future__ import annotations

import copy
import hashlib
import json

VERSION = "agentbench.structured-vqa.v1"
RUNTIME_VERSION = "agentbench.structured-vqa.v2"
# This vocabulary is identical for every C question; it is not a task answer.
ACTIONS = (
    "sort",
    "place",
    "pick",
    "grasp",
    "select",
    "match",
    "align",
    "insert",
    "turn",
    "handover",
    "fold",
    "hang",
    "pour",
    "stop_flow",
    "press",
    "push",
    "observe",
    "wait",
    "reset",
    "sweep",
    "complete",
    "establish_base",
    "cover",
    "uncover",
    "reposition",
    "orient",
    "condition",
    "for_each",
    "repeat",
)
GOALS = (
    "descending_digit_order",
    "pads_in_descending_order",
    "stable_supports",
    "supported_tower",
    "inside_basket",
    "cover_block",
    "uncover_block",
    "fold_sleeve",
    "compact_garment",
    "hang_by_handle",
    "remember_demonstration_order",
    "matching_foreground_counterpart",
    "inside_near_basket_in_observed_order",
    "preserve_observed_order",
    "hold_key",
    "other_hand",
    "key_slot",
    "turn_while_inserted",
    "free_compatible_rack_opening",
    "two_distinct_bread_slices",
    "toaster_slot",
    "toaster_lever_down",
    "inside_box",
    "front_faces_left",
    "reference_image_match",
    "candidate_arrival",
    "reachable_candidate",
    "matching_candidate",
    "all_movable_pieces",
    "compatible_peg",
    "piece_opening_to_peg",
    "peg_engaged",
    "assigned_own_pieces",
    "empty_cell",
    "opponent_turn",
    "board_full",
    "compatible_socket",
    "body_with_prongs_free",
    "prongs_to_socket",
    "socket_engaged",
    "liquid_into_receiver",
    "flow_stopped",
    "card_count",
    "confirm",
    "slide_on_table",
    "target_position",
    "target_orientation",
    "hold_bottle",
    "inside_dustbin",
    "solve_initial_equation",
    "valid_missing_symbol",
    "empty_equation_pad",
    "physical_size_ascending",
    "single_row",
    "ascending_size_left_to_right",
    "supported_base_bowl",
    "one_aligned_stable_stack",
    "matching_oriented_tool_recess",
    "hold_broom",
    "right_hand",
    "bristle_sweep_into_dustpan",
    "arm_home",
    "scene_observation",
    "secure_grasp",
)
CONDITIONS = (
    "reachable",
    "candidate_available",
    "visual_match",
    "opponent_moved",
    "board_not_full",
    "board_full",
    "handover_needed",
    "misaligned",
    "not_in_goal",
)
SELECTOR_KEYS = (
    "kind",
    "category",
    "color",
    "digit",
    "symbol",
    "head_index",
    "group",
    "part",
    "name",
    "position",
    "free",
    "all",
    "var",
)
# Only ordinary public semantic slots appear here; no reference node identifiers.
FACT_SLOTS = (
    "material",
    "support_relation",
    "category_target",
    "operation",
    "result",
    "destination",
    "correspondence",
    "insertion_target",
    "initial_state",
    "insertion_end",
    "insertion_axis",
    "selection_rule",
    "selected_quantity",
    "selection_criterion",
    "scope",
    "support_target",
    "count",
    "engagement",
    "held_part",
    "free_part",
    "pose",
    "outflow_target",
    "source",
    "receiver",
    "if_miss",
    "card_value",
    "press_count",
    "confirm_after",
    "relative_position",
    "outlines_coincide",
    "position_goal",
    "orientation_goal",
    "movement_method",
    "handover_purpose",
    "handover_condition",
    "smallest",
    "largest",
    "stack_alignment",
    "stack_structure",
    "slot_rule",
    "slot_alignment",
    "reset_after",
    "contact_part",
    "pick_before_handover",
    "handover_receiver",
    "handover_before_sweep",
)

VALUE_TOKENS = (
    "below",
    "fold",
    "neat_compact",
    "hanging_on_mug_rack",
    "brown_base_slot",
    "on_table_not_inserted",
    "compatible_rack_opening",
    "aligned_with_opening",
    "any_two_distinct",
    "visual_reference_match",
    "inside_basket",
    "all_movable",
    "compatible_peg",
    "compatible_power_strip_socket",
    "socket_holes",
    "body",
    "prongs",
    "upright",
    "sideways",
    "opening_or_interior",
    "left_bottle",
    "right_handled_cup",
    "cup_opening_or_interior",
    "correct_outlet_alignment",
    "both_red_counts_complete",
    "match_pad",
    "match_pad_outline",
    "push_on_table",
    "inside_left_dustbin",
    "transport_or_destination_reach",
    "when_needed",
    "above_and_aligned",
    "one_stable_stack",
    "matching_shape",
    "orientation_matches_recess",
    "all_tools_correctly_seated",
    "inside_dustpan",
    "bristles",
    "right_hand",
)
FACT_FIELDS = ("basket_color", "basket_position", "kind", "color", "position")

RESPONSE_CONTRACT = {
    "version": VERSION,
    "output": "Return exactly one JSON object, without Markdown or explanatory prose. Do not report a score.",
    "identities": "Use public names or selectors inferred from the images/instruction. Never use simulator/private IDs. head_index is 1-based initial head-image left-to-right within the stated kind/group. Lists may have any length.",
    "coordinates": "Overall geometric object center; environment_origin frame; meters. Identify each object independently of its coordinates.",
    "facts": "facts entries contain slot, subject, value. slot describes the requested property; subject is a public object/category/group name or selector; value is a typed scalar, list, or object. Do not copy question text into values.",
    "plans": "steps contain id, action, object, goal, parameters. goal is from the common vocabulary; object is a public selector. parameters contain only typed numbers, booleans, arrays, selectors, and canonical tokens. steps are chronological unless order='parallel'; dependencies adds explicit [before_id,after_id] edges. No hidden-object guesses or mandatory extra observation are required.",
    "macros": "for_each uses object={all:selector}, parameters={body:[steps]}; body object={var:'item'} refers to each selected object. repeat uses parameters={count:positive_integer,body:[steps]}; the finite game loop may instead use {until:'board_full',body:[steps]}. Macros have fixed semantics and do not invent omitted goals or constraints.",
    "conditions": "A step may include condition={predicate:common_condition,object:selector}. A condition controls that step; arbitrary natural-language conditions are invalid.",
    "actions": list(ACTIONS),
    "goals": list(GOALS),
    "conditions_vocabulary": list(CONDITIONS),
    "fact_slots": list(FACT_SLOTS),
    "fact_value_tokens": list(VALUE_TOKENS),
    "fact_binding_fields": list(FACT_FIELDS),
    "selector_keys": list(SELECTOR_KEYS),
    "parameters": "Task quantities, identities, targets, order rules, and conditions must be filled by the model. The schema supplies no layout answers. For pouring use target selector; press uses count; insertion uses target selector; sorting uses key and direction; multi-destination plans identify target or use target_rule=instruction_mapping; orientation uses direction; bowl stack uses base selector; equation uses symbol and pad_index when explicitly chosen.",
}
PROTOCOL_SHA256 = hashlib.sha256(
    json.dumps(
        RESPONSE_CONTRACT, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode()
).hexdigest()

# Historical public contracts remain byte-for-byte v1. Runtime truth uses a
# separately named protocol with explicit semantic parameter requirements.
ACTIONS_V2 = ACTIONS + ("lift",)
GOALS_V2 = GOALS + ("basket_above_initial_height", "remember_initial_colors")
RUNTIME_RESPONSE_CONTRACT = copy.deepcopy(RESPONSE_CONTRACT)
RUNTIME_RESPONSE_CONTRACT.update(
    version=RUNTIME_VERSION,
    actions=list(ACTIONS_V2),
    goals=list(GOALS_V2),
    fact_value_tokens=list(VALUE_TOKENS) + ["key_slot", "each_red_phase_complete"],
    parameters=(
        RESPONSE_CONTRACT["parameters"]
        + " Fill every semantic parameter explicitly: sorting key and direction, press/selection count, target, solved symbol and selected pad index when used. For a conveyor basket lift use height_delta_m and comparison='greater_than'. A press denotes a full press/release cycle, including a full release before the first press. Numeric task values come from the current input; they are not supplied by the schema."
    ),
)
RUNTIME_PROTOCOL_SHA256 = hashlib.sha256(
    json.dumps(
        RUNTIME_RESPONSE_CONTRACT,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode()
).hexdigest()


def schema_for(scoring_type: str, *, version=VERSION) -> tuple[str, dict]:
    if version not in (VERSION, RUNTIME_VERSION):
        raise ValueError("unsupported_structured_answer_version")
    kind = {
        "scalar_exact": "count",
        "enum_exact": "value",
        "multiset_f1": "values",
        "sequence_pairs": "order",
        "equation_tokens": "tokens",
        "point3d_2cm": "objects",
        "object_fact_units": "facts",
        "binding_units": "facts",
        "structured_semantic_units": "facts",
        "C_plan_partial": "steps",
    }[scoring_type]
    value = {
        "count": {"type": "integer"},
        "value": {"type": ["string", "integer", "boolean"]},
        "values": {"type": "array"},
        "order": {"type": "array"},
        "tokens": {"type": "array"},
        "objects": {"type": "array"},
        "facts": {"type": "array"},
        "steps": {"type": "array"},
    }[kind]
    schema = {
        "type": "object",
        "properties": {kind: value},
        "required": [kind],
        "additionalProperties": False,
    }
    if kind == "objects":
        schema["properties"]["frame"] = {"type": "string"}
        value["items"] = {
            "type": "object",
            "required": ["object", "center_m"],
            "properties": {
                "object": {"type": ["string", "object"]},
                "center_m": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 3,
                    "maxItems": 3,
                },
            },
            "additionalProperties": False,
        }
    if kind == "facts":
        value["items"] = {
            "type": "object",
            "required": ["slot", "subject", "value"],
            "properties": {
                "slot": {"type": "string", "enum": list(FACT_SLOTS)},
                "subject": {"type": ["string", "object"]},
                "value": {},
            },
            "additionalProperties": False,
        }
    if kind == "steps":
        schema["properties"].update(
            dependencies={"type": "array"}, order={"enum": ["sequential", "parallel"]}
        )
        value["items"] = {
            "type": "object",
            "required": ["id", "action", "object", "goal"],
            "properties": {
                "id": {"type": "string"},
                "action": {
                    "enum": list(ACTIONS_V2 if version == RUNTIME_VERSION else ACTIONS)
                },
                "object": {"type": ["string", "object"]},
                "goal": {
                    "enum": list(GOALS_V2 if version == RUNTIME_VERSION else GOALS)
                },
                "parameters": {"type": "object"},
                "condition": {"type": "object"},
            },
            "additionalProperties": False,
        }
    return f"{kind}.{'v2' if version == RUNTIME_VERSION else 'v1'}", schema


def export_public_question(
    template: dict, source_public: dict, scoring_type: str | None = None
) -> dict:
    """Template is public-only. scoring_type is public type metadata, never truth."""
    public = copy.deepcopy(source_public)
    scoring_type = scoring_type or template.get("scoring_type")
    if not scoring_type:
        family = template["family_id"]
        scoring_type = (
            "C_plan_partial"
            if family == "C_COMPLETE_PLAN"
            else "point3d_2cm" if family == "A_CENTER_XYZ" else template["scoring_type"]
        )
    schema_id, schema = schema_for(scoring_type)
    public.update(
        question_en=template["question_en"],
        template_id=template["family_id"],
        template_parameters=copy.deepcopy(template["public_params"]),
        answer_schema_id=schema_id,
        answer_schema=schema,
        response_contract=copy.deepcopy(RESPONSE_CONTRACT),
        answer_protocol_version=VERSION,
        answer_protocol_sha256=PROTOCOL_SHA256,
    )
    return public


def export_runtime_question(public: dict, scoring_type: str) -> dict:
    """Replace the old answer contract while retaining only caller public data.

    The oracle supplies the approved current question and scene observations;
    no dynamic reference, proof or per-task answer is accepted here.
    """
    result = copy.deepcopy(public)
    schema_id, schema = schema_for(scoring_type, version=RUNTIME_VERSION)
    result.update(
        answer_schema_id=schema_id,
        answer_schema=schema,
        response_contract=copy.deepcopy(RUNTIME_RESPONSE_CONTRACT),
        answer_protocol_version=RUNTIME_VERSION,
        answer_protocol_sha256=RUNTIME_PROTOCOL_SHA256,
    )
    return result
