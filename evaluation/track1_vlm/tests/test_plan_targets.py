"""Current plan targets come from the registered check list, or from the scene for prompt-scored tasks."""
from types import SimpleNamespace

import pytest

from agentbench.initial_plan_rules import targets
from agentbench.initial_scene import SceneFactMissing


def scene(check_list, objects):
    return SimpleNamespace(registration={"check_list": check_list}, objects=objects)


PIECES = {
    "stack_base": dict(kind="Rigid", category="stackingblocks"),
    "piece_b": dict(kind="Rigid", category="stackingblocks"),
    "piece_a": dict(kind="Rigid", category="stackingblocks"),
    "mug": dict(kind="Rigid", category="mug"),
    "cloth": dict(kind="Cloth", category="stackingblocks"),
}


def test_registered_check_list_binds_the_targets():
    check = [["is_on", {"label_A": ["piece_a"], "label_B": "stack_base"}]]
    assert targets(scene([check], PIECES), "stack_base") == ["piece_a"]


def test_prompt_scored_stack_base_takes_the_scene_pieces_of_its_kind():
    # RoboQuiz scores play_stacking_toy through a prompt adapter and registers no check list.
    assert targets(scene([[]], PIECES), "stack_base") == ["piece_a", "piece_b"]


def test_other_containers_without_a_check_list_stay_missing():
    with pytest.raises(SceneFactMissing, match="registered_current_plan_targets_missing"):
        targets(scene([[]], {"basket": dict(kind="Rigid", category="basket")}), "basket")


def test_prompt_scored_container_without_pieces_stays_missing():
    with pytest.raises(SceneFactMissing, match="registered_current_plan_targets_missing"):
        targets(scene([[]], {"stack_base": PIECES["stack_base"]}), "stack_base")
