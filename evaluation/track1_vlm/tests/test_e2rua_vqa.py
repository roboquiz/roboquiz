import json

import numpy as np
import pytest

from agentbench.e2rua import vqa

IDENT = [1.0, 0.0, 0.0, 0.0]


def _item(reference, **extra):
    return {"instance_id": "c/q", "question_id": "t.v3.x", "source": "e2rua_v3", "kind": "vec3",
            "eligibility": {"status": "eligible", "reason": None}, "reference": reference, **extra}


def _public(kind, w=640, h=480):
    class S:
        size_wh = (w, h)
    return {"answer_schema": vqa._answer_schema(kind, S())}


def _answer(value):
    return {"status": "normal", "answer_text": json.dumps({"answer": value})}


def test_vec3_ladder_is_monotone_and_exact_scores_one():
    item = _item({"target": "points", "points_m": {"a": [0.1, 0.2, 0.8], "b": [0.5, 0.2, 0.8]}})
    pub = _public("vec3")
    scores = [vqa.grade(pub, item, _answer([0.1, 0.2, 0.8 + d]))["score"] for d in (0, .015, .05, .1, .3)]
    assert scores[0] == 1.0 and scores == sorted(scores, reverse=True) and scores[-1] == 0.0
    assert vqa.grade(pub, item, _answer([0.5, 0.2, 0.8]))["score"] == 1.0   # either referent


def test_box_targets_accept_any_point_inside_or_above():
    box = {"pose": [0, 0, .8] + IDENT, "lo": [-.02, -.02, -.02], "hi": [.02, .02, .02]}
    item = _item({"target": "box_above", "labels": ["goal"], "headroom_m": .1}, boxes={"goal": box})
    pub = _public("vec3")
    assert vqa.grade(pub, item, _answer([0.01, 0, .9]))["score"] == 1.0
    assert vqa.grade(pub, item, _answer([0.0, 0, 1.0]))["error_cm"] == pytest.approx(8.0)


def test_mask_pointing_and_rle_roundtrip():
    mask = np.zeros((480, 640), bool)
    mask[100:120, 200:230] = True
    rle = vqa.rle_encode(mask)
    assert (vqa.rle_decode(rle) == mask).all()
    item = _item({"target": "masks", "labels": ["o"]}, kind="point2d", masks_rle={"o": rle})
    pub = _public("point2d")
    assert vqa.grade(pub, item, _answer([210, 110]))["score"] == 1.0
    assert vqa.grade(pub, item, _answer([240, 110]))["score"] == pytest.approx(.4)   # 11 px from col 229: <=16, <=32
    bad = vqa.grade(pub, item, _answer([700, 110]))
    assert bad["score"] == 0.0 and bad["format_compliant"] is False


def test_angle_is_axis_symmetric():
    item = _item({"target": "angle", "value_deg": 2.0, "period_deg": 180}, kind="angle")
    pub = _public("angle")
    assert vqa.grade(pub, item, _answer(178.0))["error_deg"] == pytest.approx(4.0)
    assert vqa.grade(pub, item, _answer(180))["format_compliant"] is False


def test_ineligible_and_pending_are_not_scores():
    item = _item(None)
    item["eligibility"] = {"status": "ineligible", "reason": "x"}
    assert vqa.grade(_public("vec3"), item, _answer([0, 0, 0]))["score"] is None
    assert vqa.grade(_public("vec3"), _item({"target": "points", "points_m": {"a": [0, 0, 0]}}), None)["status"] == "pending"
