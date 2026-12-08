"""Explicit fixed-layout backup for byte-bound immutable asset properties.

Only the listed scalar property contracts may use the user-authorized backup.
Positions, orders, counts, physical state, readability and eligibility are
always current-reset facts; missing asset byte evidence never activates it.
"""

from __future__ import annotations

import copy

from .storage import fingerprint

STATIC_PROPERTIES = {
    "arrange_largest_number.revised.digit_color": ("number", "color"),
    "fold_clothes.revised.garment_type": ("Top_Long", "garment_type"),
    "fold_clothes.revised.garment_color": ("Top_Long", "color"),
    "insert_key.revised.object_category": ("key", "kind"),
    "pack_objects_into_box.revised.box_color": ("box", "color"),
    "pick_from_conveyor_by_image.revised.reference_object_category": (
        "photo",
        "reference_kind",
    ),
    "plug_in_charger.revised.body_shape": ("charger", "shape"),
    "stack_bowls.revised.interior_color": ("bowl", "interior_color"),
}
CONTRACT_FIELDS = (
    "instance_id",
    "question_id",
    "task_name",
    "layout_id",
    "dimension",
    "scoring_type",
    "question_en",
    "input_kind",
    "aggregation_group",
    "answer_protocol_version",
    "answer_protocol_sha256",
    "answer_schema",
    "answer_schema_id",
    "template_id",
    "template_parameters",
)


def _contract(row):
    return {key: copy.deepcopy(row[key]) for key in CONTRACT_FIELDS if key in row}


def fallback_binding(rows):
    selected = [
        dict(
            instance_id=row["instance_id"],
            contract_sha256=fingerprint(_contract(row)),
            reference_sha256=fingerprint(row.get("reference")),
            layout_sha256=row.get("annotation_evidence", {}).get("layout_sha256"),
        )
        for row in rows
        if row.get("question_id") in STATIC_PROPERTIES
    ]
    return fingerprint(sorted(selected, key=lambda row: row["instance_id"]))


def _sha(value):
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


def _asset_proof(scene, label):
    receipt = getattr(scene, "visual_receipt", {})
    if (
        not isinstance(receipt, dict)
        or receipt.get("verified") is not True
        or receipt.get("episode_id") != scene.snapshot.episode_id
        or receipt.get("native_step_id") != 0
        or not _sha(receipt.get("sha256"))
    ):
        return None
    meta = scene.frame.get("object_metadata", {}).get(label, {})
    declared, actual = meta.get("declared_config"), meta.get("instance_config")
    if not isinstance(declared, dict) or not isinstance(actual, dict):
        return None
    if any(
        declared.get(key) != actual.get(key)
        for key in ("category", "category_idx", "visual", "scale")
    ):
        return None
    key = meta.get("kind"), actual.get("category"), actual.get("category_idx")
    if type(key[2]) is not int:
        return None
    registry = getattr(scene, "assets_geometry", {})
    if not isinstance(registry, dict):
        return None
    frozen = registry.get(key)
    captured = scene.visual.get("assets", {}).get(label, {})
    if (
        not isinstance(frozen, dict)
        or frozen.get("status") != "verified_composed_mesh_bounds"
    ):
        return None
    for field, hash_key in (("usd", "asset_sha256"), ("metadata", "metadata_sha256")):
        current = captured.get(field, {})
        if (
            current.get("status") != "captured"
            or not _sha(frozen.get(hash_key))
            or current.get("sha256") != frozen[hash_key]
        ):
            return None
    if (
        not captured.get("prim_path")
        or scene.visual.get("instances", {}).get(label) != captured["prim_path"]
        or captured.get("instance_visual_config", {}) != actual.get("visual", {})
    ):
        return None
    materials = captured.get("live_materials", {})
    if materials.get("status") != "captured":
        return None
    # Package members are protected by the USDZ hash. External resources need
    # their own frozen hashes; a current hash by itself cannot prove stability.
    expected = {
        row.get("sha256")
        for row in frozen.get("visual_dependencies", [])
        if isinstance(row, dict) and _sha(row.get("sha256"))
    }
    package_dependencies, material_dependencies = captured.get(
        "dependencies", []
    ), materials.get("dependencies", [])
    if not isinstance(package_dependencies, list) or not isinstance(
        material_dependencies, list
    ):
        return None
    for descriptor in package_dependencies + material_dependencies:
        if (
            not isinstance(descriptor, dict)
            or descriptor.get("status") != "captured"
            or not _sha(descriptor.get("sha256"))
            or (
                descriptor.get("package_sha256") != frozen["asset_sha256"]
                and descriptor["sha256"] not in expected
            )
        ):
            return None
    return dict(
        label=label,
        kind=key[0],
        category=key[1],
        category_idx=key[2],
        asset_sha256=frozen["asset_sha256"],
        metadata_sha256=frozen["metadata_sha256"],
        frozen_asset_record_sha256=fingerprint(frozen),
        captured_asset_record_sha256=fingerprint(captured),
        live_materials_sha256=fingerprint(materials),
        visual_capture_sha256=scene.visual_receipt.get("sha256"),
    )


def _scalar_reference(raw):
    if (
        not isinstance(raw, dict)
        or not isinstance(raw.get("value"), str)
        or not raw["value"].strip()
    ):
        return None
    if set(raw) - {
        "value",
        "accepted_values",
        "aliases",
        "token_aliases",
        "exempt_tokens",
    }:
        return None
    # Pack-wide lexical dictionaries are not answer fields or exemptions.
    # Keep only aliases for the selected scalar value(s), and no old gold SR.
    accepted = raw.get("accepted_values", [raw["value"]])
    aliases = raw.get("aliases", {})
    if (
        not isinstance(accepted, list)
        or not accepted
        or any(not isinstance(v, str) or not v.strip() for v in accepted)
        or not isinstance(aliases, dict)
        or raw.get("exempt_tokens", []) != []
    ):
        return None
    selected_aliases = {}
    for value in [raw["value"], *accepted]:
        terms = aliases.get(value, [])
        if not isinstance(terms, list) or any(
            not isinstance(term, str) or not term.strip() for term in terms
        ):
            return None
        if terms:
            selected_aliases[value] = copy.deepcopy(terms)
    result = dict(value=raw["value"])
    if "accepted_values" in raw:
        result["accepted_values"] = copy.deepcopy(accepted)
    if selected_aliases:
        result["aliases"] = selected_aliases
    return result


def fixed_layout_fallback(scene, item, missing, rows):
    key = item["question_id"]
    if key not in STATIC_PROPERTIES or item.get("scoring_type") != "enum_exact":
        return None
    category, trait = STATIC_PROPERTIES[key]
    if (
        missing.reason != "asset_semantic_trait_missing:" + trait
        or item.get("task_name") != key.split(".", 1)[0]
    ):
        return None
    matches = [row for row in rows if row.get("instance_id") == item["instance_id"]]
    if len(matches) != 1:
        return None
    row = matches[0]
    if _contract(row) != _contract(item):
        return None
    layout_sha = scene.snapshot.provenance.get("layout_sha256")
    if (
        not layout_sha
        or row.get("annotation_evidence", {}).get("layout_sha256") != layout_sha
    ):
        return None
    labels = scene.labels(category=category)
    reference = _scalar_reference(row.get("reference"))
    if not labels or reference is None:
        return None
    assets = [_asset_proof(scene, label) for label in labels]
    if any(proof is None for proof in assets):
        return None
    return dict(
        reference=reference,
        required_object_labels=labels,
        exempt_object_labels=[],
        requirements=dict(
            visible=[dict(label=label, view="any") for label in labels],
            semantic=[dict(label=label, trait=trait, view="any") for label in labels],
        ),
        provenance=dict(
            mode="fixed_layout_fallback",
            policy="byte_bound_immutable_asset_property.v1",
            reason=missing.reason,
            source_instance_id=row["instance_id"],
            source_contract_sha256=fingerprint(_contract(row)),
            source_reference_sha256=fingerprint(row["reference"]),
            selected_reference_sha256=fingerprint(reference),
            layout_sha256=layout_sha,
            property=trait,
            fields=["value"],
            labels=labels,
            asset_bindings=assets,
            current_pixel_qualification_required=True,
        ),
    )
