"""Preserve an ID24 head-only trait requirement when its value is unknown.

This is an evidence dependency, not a substitute answer or eligibility override.
The global legacy compiler/fallback remains unchanged.
"""
from __future__ import annotations

from ..initial_perception import _near_center_mug
from .question_revision import CHANGES

HANDLE_QUESTION = "hang_mugs.revised.visible_handle"


def missing_requirements(scene, header, missing, *, public_question):
    """Return normal failure dependencies, with one exact head-only correction."""
    labels = list(missing.labels)
    ordinary = {"visible": [{"label": label, "view": "any"} for label in labels]}
    if header.get("question_id") != HANDLE_QUESTION:
        return ordinary
    expected = {"task_name": "hang_mugs", "dimension": "A", "scoring_type": "enum_exact"}
    if (scene.task_name != "hang_mugs"
        or any(header.get(key) != value for key, value in expected.items())
        or public_question.get("question_id") != HANDLE_QUESTION
        or public_question.get("input_kind") != "images_only"
        or any(public_question.get(key) != expected[key] for key in ("task_name", "dimension"))
        or public_question.get("question_en") not in CHANGES[HANDLE_QUESTION]
        or missing.reason != "asset_semantic_trait_missing:handle_visible"
        or len(labels) != 1
        or (labels[0], "handle_visible") not in scene.queried_traits):
        return ordinary
    # Keep the same actual head-x selector; no source-layout or historical gold.
    if _near_center_mug(scene) != labels[0]:
        return ordinary
    return {"visible": [{"label": labels[0], "view": "cam_head"}],
            "semantic": [{"label": labels[0], "view": "cam_head", "trait": "handle_visible"}]}
