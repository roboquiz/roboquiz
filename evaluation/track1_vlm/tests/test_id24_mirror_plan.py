"""The mirror plan covers every movable piece: ID's one block + one short board, and the B variants' sets."""

import pytest

from agentbench.id24.questions import QuestionBindingError, _special_plan

BLOCK, SHORT = "Rigid/block/00002", "Rigid/block/00001"


def _case(**movable):
    objects = {"axis": {"role": "reference", "asset": "Rigid/block/00000"}}
    objects.update({label: {"role": "movable", "asset": asset} for label, asset in movable.items()})
    return {"task_name": "mirror_pair_layout", "source_documents": {"bound_initial_state.json": {"objects": objects}}}


def _plan(case):
    return _special_plan(case, {})["canonical_plan"]


def test_the_id_pair_keeps_its_plan():
    plan = _plan(_case(loose_block=BLOCK, loose_short=SHORT))
    nodes = plan["variants"][0]["nodes"]
    assert [(n["action"], n["object"]["kind"], n["instance_id"]) for n in nodes] == [
        ("place", "block", "loose_block"), ("place", "short_board", "loose_short"),
        ("orient", "short_board", "loose_short"), ("wait", "loose_pair", None)]
    assert plan["variants"][0]["edges"] == [["n1", "n4"], ["n2", "n4"], ["n3", "n4"]]
    assert [row["id"] for row in plan["inventory"]] == ["loose_block", "loose_short"]
    assert plan["inventory"][1]["aliases"] == ["short plank", "short wooden plank"]


@pytest.mark.parametrize("movable, places, orients", [
    (dict(loose_block=BLOCK), 1, 0),
    (dict(loose_short=SHORT), 1, 1),
    (dict(loose_block=BLOCK, loose_block_2=BLOCK, loose_short=SHORT), 3, 1),
    (dict(loose_block=BLOCK, loose_block_2=BLOCK, loose_short=SHORT, loose_short_2=SHORT), 4, 2),
])
def test_behavior_variants_mirror_every_movable_piece(movable, places, orients):
    nodes = _plan(_case(**movable))["variants"][0]["nodes"]
    assert sum(n["action"] == "place" for n in nodes) == places
    assert sum(n["action"] == "orient" for n in nodes) == orients
    assert {n["instance_id"] for n in nodes if n["action"] == "place"} == set(movable)
    assert nodes[-1]["action"] == "wait"


def test_an_unknown_movable_piece_is_refused():
    with pytest.raises(QuestionBindingError, match="mirror_plan_actor_source_unbound"):
        _plan(_case(loose_block="Rigid/block/00009"))
    with pytest.raises(QuestionBindingError, match="mirror_plan_actor_source_unbound"):
        _plan(_case())
