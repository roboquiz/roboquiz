"""Finite, shared vocabulary for initial B scoring; never candidate prompting."""

from __future__ import annotations

import hashlib
import json

REVISION = "agentbench.semantic-facts.v1"
POLICIES = ("exact-v2", "semantic-v1")

# Exact word replacements only. Unknown nouns, modifiers and object parts stay.
NOUN_VARIANTS = {
    plural: singular
    for singular, plural in (
        ("bowl", "bowls"),
        ("bottle", "bottles"),
        ("block", "blocks"),
        ("board", "boards"),
        ("mug", "mugs"),
        ("cup", "cups"),
        ("tube", "tubes"),
        ("key", "keys"),
        ("tool", "tools"),
        ("piece", "pieces"),
        ("doll", "dolls"),
        ("ring", "rings"),
        ("cross", "crosses"),
        ("button", "buttons"),
        ("card", "cards"),
        ("slice", "slices"),
        ("garment", "garments"),
        ("object", "objects"),
        ("candidate", "candidates"),
        ("peg", "pegs"),
        ("socket", "sockets"),
        ("hole", "holes"),
        ("prong", "prongs"),
        ("arm", "arms"),
        ("hand", "hands"),
        ("pad", "pads"),
        ("rack", "racks"),
        ("basket", "baskets"),
        ("dustbin", "dustbins"),
        ("box", "boxes"),
    )
}
ARTICLES = ("a", "an", "the")
ROLE_ALIASES = {
    "stack_bowls": {"bowl": ("moved bowl",)},
}

# Atom polarity represents explicit claims, not a keyword bag. A negative
# conjunction is handled as a denied bundle by the matcher (De Morgan-safe).
SPATIAL_SLOTS = (
    "stack_alignment",
    "relative_position",
    "alignment",
    "vertical_relation",
    "support_relation",
)
STRUCTURE_SLOTS = (
    "stack_structure",
    "stack_stability",
    "stack_count",
    "stack_relation",
)
SUPPORT_SLOTS = ("support_relation",)
NEGATIVE_PREFIXES = ("does not", "do not", "is not", "are not", "not", "no", "never")


def _aliases(names, atoms, slots):
    return {name: {"atoms": atoms, "slots": slots} for name in names}


RELATIONS = {
    **_aliases(
        ("above_and_aligned", "above_and_aligned_with_other_bowls"),
        (("vertical.above", True), ("alignment.aligned", True)),
        SPATIAL_SLOTS,
    ),
    **_aliases(
        (
            "above",
            "above_another_bowl",
            "above_other_bowls",
            "on_top_of_another_bowl",
            "on_top_of_other_bowls",
        ),
        (("vertical.above", True),),
        SPATIAL_SLOTS,
    ),
    **_aliases(
        (
            "aligned",
            "aligned_with_other_bowls",
            "aligned_with_another_bowl",
            "vertically_aligned",
        ),
        (("alignment.aligned", True),),
        SPATIAL_SLOTS,
    ),
    **_aliases(
        ("below", "under", "underneath", "below_another_bowl", "under_another_bowl"),
        (("vertical.below", True),),
        SPATIAL_SLOTS,
    ),
    **_aliases(
        ("beside", "beside_other_bowls", "side_by_side", "next_to_other_bowls"),
        (("horizontal.beside", True),),
        SPATIAL_SLOTS,
    ),
    **_aliases(
        (
            "one_stable_stack",
            "a_single_stable_stack",
            "single_stable_stack",
            "one_stable_pile",
        ),
        (("stack.present", True), ("stack.single", True), ("stack.stable", True)),
        STRUCTURE_SLOTS,
    ),
    **_aliases(
        ("one_stack", "single_stack", "a_single_stack"),
        (("stack.present", True), ("stack.single", True)),
        STRUCTURE_SLOTS,
    ),
    **_aliases(
        ("stable_stack", "stable_pile"),
        (("stack.present", True), ("stack.stable", True)),
        STRUCTURE_SLOTS,
    ),
    **_aliases(
        (
            "stacked",
            "stacked_together",
            "stacked_with_other_bowls",
            "in_a_stack",
            "stack",
        ),
        (("stack.present", True),),
        STRUCTURE_SLOTS,
    ),
    **_aliases(("stable",), (("stack.stable", True),), STRUCTURE_SLOTS),
    **_aliases(("unstable",), (("stack.stable", False),), STRUCTURE_SLOTS),
    **_aliases(
        ("multiple_stacks", "two_stacks", "separate_stacks"),
        (("stack.present", True), ("stack.single", False)),
        STRUCTURE_SLOTS,
    ),
    **_aliases(
        ("two_stable_stacks", "multiple_stable_stacks"),
        (("stack.present", True), ("stack.single", False), ("stack.stable", True)),
        STRUCTURE_SLOTS,
    ),
    **_aliases(
        ("one_unstable_stack",),
        (("stack.present", True), ("stack.single", True), ("stack.stable", False)),
        STRUCTURE_SLOTS,
    ),
    **_aliases(
        (
            "supported_by_another_bowl",
            "supported_by_other_bowls",
            "resting_on_another_bowl",
        ),
        (("support.bowl", True),),
        SUPPORT_SLOTS,
    ),
}

# Positive directional facts exclude their opposites. A negated direction does
# not prove its opposite: not below could also mean beside or coincident.
IMPLICATIONS = {
    "vertical.above": (("vertical.below", False),),
    "vertical.below": (("vertical.above", False),),
    "horizontal.beside": (("vertical.above", False), ("stack.present", False)),
}

# Hash the finite rules and algorithm contract; a semantic algorithm revision
# must change this descriptor even when the vocabulary does not change.
RULES = {
    "revision": REVISION,
    "algorithm": "typed-identity-atom-conjunction-denied-bundle-v1",
    "nouns": NOUN_VARIANTS,
    "articles": ARTICLES,
    "role_aliases": ROLE_ALIASES,
    "relations": RELATIONS,
    "positive_atom_implications": IMPLICATIONS,
    "negative_prefixes": NEGATIVE_PREFIXES,
    "fallback": "typed-canonical-exact",
    "unknown_supplements": "retain-unresolved-without-T-or-F",
    "existing_unit_mismatch": "miss-without-additional-F",
    "entailed_supplement": "stack_bowls:stable-single-stack=>support.bowl",
}
RULES_SHA256 = hashlib.sha256(
    json.dumps(RULES, sort_keys=True, separators=(",", ":")).encode("utf-8")
).hexdigest()
