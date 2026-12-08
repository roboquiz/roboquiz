"""Per-question observable evidence; physical truth alone never grants visibility."""

from __future__ import annotations

import copy
from pathlib import Path

from .qualification import fullsnapshot_binding
from .storage import file_sha, fingerprint


class InitialEligibilityInvalid(ValueError):
    category = "initial_truth_invalid"


def qualify_initial_item(scene, question_id, requirements, *, visual_review=None):
    """Evaluate verified three-state capabilities and independently bound review.

    The caller must validate the review against its snapshot/compiler bindings
    first. A review can exclude a question, or supply observations; an eligible
    stamp without required observations never overrides missing evidence.
    """
    if (
        not isinstance(question_id, str)
        or not question_id
        or not isinstance(requirements, dict)
    ):
        raise InitialEligibilityInvalid("initial_question_requirements_invalid")
    if set(requirements) - {
        "visible",
        "readable",
        "semantic",
        "instruction",
        "visibility_inventory",
    }:
        raise InitialEligibilityInvalid("initial_question_requirements_unknown")
    if "instruction" in requirements and type(requirements["instruction"]) is not bool:
        raise InitialEligibilityInvalid(
            "initial_instruction_requirement_must_be_boolean"
        )
    snapshot = scene.snapshot
    proof = {
        "schema": "agentbench.initial-eligibility-proof.v1",
        "question_id": question_id,
        "snapshot_sha256": fullsnapshot_binding(snapshot),
        "source_provenance_sha256": fingerprint(scene.provenance),
        "implementation_sha256": file_sha(Path(__file__)),
        "requirements_sha256": fingerprint(requirements),
        "review_sha256": (
            fingerprint(visual_review) if visual_review is not None else None
        ),
        "observations": [],
    }
    reviewed = (visual_review or {}).get("questions", {}).get(question_id, {})
    override = reviewed.get("eligibility", {})
    if override.get("status") == "ineligible":
        return {
            "eligibility": copy.deepcopy(override),
            "proof": {**proof, "method": "independent_visual_review_exclusion"},
        }
    views = [row["view"] for row in snapshot.public["images"]]
    observations = [
        row
        for annotation in (visual_review or {}).get("questions", {}).values()
        for row in annotation.get("observations", [])
    ]
    unknown, unavailable = [], []
    if requirements.get("instruction"):
        if (
            not isinstance(snapshot.public.get("instruction"), str)
            or not snapshot.public["instruction"].strip()
        ):
            unknown.append("instruction")
    for kind in ("visible", "readable", "semantic", "visibility_inventory"):
        rows = requirements.get(kind, [])
        if not isinstance(rows, list):
            raise InitialEligibilityInvalid("initial_requirements_list_required")
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("label"), str):
                raise InitialEligibilityInvalid("initial_requirement_object_invalid")
            label, view = row["label"], row.get("view", "any")
            trait = (
                row.get("trait")
                if kind == "semantic"
                else (
                    row.get("trait", "visible")
                    if kind == "visibility_inventory"
                    else kind
                )
            )
            if not isinstance(trait, str) or not trait or view not in ["any", *views]:
                raise InitialEligibilityInvalid(
                    "initial_requirement_trait_or_view_invalid"
                )
            machine_visibility = getattr(scene, "machine_visibility", scene.visibility)
            machine = machine_visibility(label, view, trait)
            if machine is not None and type(machine) is not bool:
                raise InitialEligibilityInvalid(
                    "initial_capability_must_be_three_state"
                )
            matched = [
                o
                for o in observations
                if o.get("label") == label
                and o.get("trait") == trait
                and (view == "any" or o.get("view") == view)
            ]
            reviewed_value = None
            if any(o["value"] is True for o in matched):
                reviewed_value = True
            elif view != "any" and any(o["value"] is False for o in matched):
                reviewed_value = False
            elif (
                view == "any"
                and views
                and set(views) <= {o["view"] for o in matched if o["value"] is False}
            ):
                reviewed_value = False
            conflict = (
                machine is not None
                and reviewed_value is not None
                and machine != reviewed_value
            )
            value = (
                None
                if conflict
                else reviewed_value if reviewed_value is not None else machine
            )
            proof["observations"].append(
                dict(
                    label=label,
                    view=view,
                    trait=trait,
                    value=value,
                    machine_value=machine,
                    review_value=reviewed_value,
                    conflicting=conflict,
                )
            )
            identifier = f"{label}:{view}:{trait}"
            if value is None:
                unknown.append(identifier)
            elif value is False and kind != "visibility_inventory":
                unavailable.append(identifier)
    if unavailable:
        eligibility = dict(
            status="ineligible",
            reason="required_observable_evidence_false: " + ", ".join(unavailable),
        )
    elif unknown:
        # Automatic eligibility is two-valued: evidence that cannot be
        # established excludes the question instead of waiting for a review.
        eligibility = dict(
            status="ineligible",
            reason="auto_eligibility_unknown: " + ", ".join(unknown),
        )
    else:
        eligibility = dict(
            status="eligible", reason="all_declared_observable_dependencies_verified"
        )
    proof["method"] = "automatic_mask_and_asset_trait_evidence"
    return {"eligibility": eligibility, "proof": proof}
