"""Mirror progress follows the scene's actual loose objects, including behavioral variants."""

import pytest

from agentbench.e2rua import progress


def _scene(labels):
    targets = {label: [.1 * index, .2] for index, label in enumerate(labels)}
    initial = {"objects": {label: {"center_local": [0, 0, 0]} for label in labels},
               "targets": targets, "short_yaw": 0}
    frames = []
    for time, held in [(0., True), (.2, True), (.3, False), (.8, False)]:
        frames.append({"time": time, "poses": {k: [*xy, .8, 1., 0., 0., 0.] for k, xy in targets.items()},
                       "derived": {"held_by": {k: "left" if held else None for k in labels},
                                   "released": {k: not held for k in labels},
                                   "supported": {k: None if held else "table" for k in labels}}})
    return initial, frames


@pytest.mark.parametrize("labels", [
    ("loose_block", "loose_block_2", "loose_short", "loose_short_2"),
    ("loose_block",),
    ("loose_short",),
    ("loose_block", "loose_block_2", "loose_short"),
    ("loose_block", "loose_short", "loose_short_2"),
])
def test_behavioral_mirror_targets_split_the_same_credit(labels):
    initial, frames = _scene(labels)
    if "loose_short" not in labels:
        del initial["short_yaw"]
    milestones, reached, combine, _ = progress._mirror_pair_layout(initial, frames, {})
    assert combine == "sum"
    assert len({m.text for m in milestones}) == len(milestones) == 2 * len(labels)
    credit = {m.id: m.credit for m in milestones}
    for label in labels:
        key = label.upper()
        assert credit[key + "_GRASPED"] == pytest.approx(.1 / len(labels))
        assert credit[key + "_AT_MIRROR_POSE"] == pytest.approx(.8 / len(labels))
        assert reached[key + "_GRASPED"] == pytest.approx(.2)
        assert reached[key + "_AT_MIRROR_POSE"] == pytest.approx(.8)
    assert progress.Progress("mirror_pair_layout", milestones, reached, combine).credit() == pytest.approx(.9)


def test_mirror_preserves_original_two_object_checkpoints():
    initial, frames = _scene(("loose_block", "loose_short"))
    milestones, _, _, _ = progress._mirror_pair_layout(initial, frames, {})
    assert [(m.id, m.credit) for m in milestones] == [
        ("LOOSE_SHORT_GRASPED", .05), ("LOOSE_SHORT_AT_MIRROR_POSE", .4),
        ("LOOSE_BLOCK_GRASPED", .05), ("LOOSE_BLOCK_AT_MIRROR_POSE", .4),
    ]


def test_second_short_object_checks_its_own_yaw_and_falls_back_for_the_first():
    initial, frames = _scene(("loose_short", "loose_short_2", "loose_block"))
    initial["short_yaws"] = {"loose_short_2": 90}
    milestones, reached, combine, _ = progress._mirror_pair_layout(initial, frames, {})
    assert "LOOSE_SHORT_AT_MIRROR_POSE" in reached
    assert "LOOSE_SHORT_2_GRASPED" in reached and "LOOSE_SHORT_2_AT_MIRROR_POSE" not in reached
    assert progress.Progress("mirror_pair_layout", milestones, reached, combine).credit() == pytest.approx(.9 - .8 / 3)


def test_mirror_requires_at_least_one_target():
    with pytest.raises(progress.EvidenceMissing, match="mirror_targets"):
        progress._mirror_pair_layout({"objects": {}, "targets": {}}, [], {})
