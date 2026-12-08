"""Public macro semantics and implementation versions are part of fairness."""

import pytest

from agentbench.native16 import Native16Invalid, PROTOCOL
from agentbench.native16.operator_definitions import ACTION_CONTRACT, describe_operators
from agentbench.native16.pipeline import _implementation, write_leaderboard
from agentbench.native16.protocol import load_catalogue
from agentbench.storage import seal_directory, write_new


def test_instruction_qualification_and_renderer_are_frozen_with_scoring_rules():
    sources = _implementation()
    assert "agentbench.native16.instruction_contract" in sources
    assert "agentbench.instructions" in sources
    assert "data/task_instructions.v2.json" in sources


def test_every_packaged_macro_has_a_public_definition_without_filtering():
    for task in load_catalogue()["tasks"]:
        original = task["full_action_schema_templates"]
        public = describe_operators(original)
        assert [row["skill"] for row in public] == [row["skill"] for row in original]
        assert all(len(row["definition_en"]) > 50 for row in public)
        assert all("definition_en" not in row for row in original)
    assert "preserving correct relationships" in ACTION_CONTRACT


def test_same_catalogue_with_different_executable_rules_cannot_share_ranks(tmp_path):
    paths = []
    for index in range(2):
        path = tmp_path / str(index)
        write_new(
            path / "summary.json",
            {
                "protocol": PROTOCOL,
                "model_id": str(index),
                "source_run": str(index),
                "catalogue_sha256": "c" * 64,
                "implementation_sha256": str(index) * 64,
                "model_identity": {"model": str(index)},
                "status": "complete",
                "leaderboard_eligible": True,
                "metrics": {"C2_score": 0.5, "C3_score": 0.5},
                "coverage": {},
            },
        )
        seal_directory(path)
        paths.append(path)
    with pytest.raises(Native16Invalid, match="mixed_implementation_versions"):
        write_leaderboard(paths, tmp_path / "leaderboard")
    assert not (tmp_path / "leaderboard").exists()
