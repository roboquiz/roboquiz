import pytest

from agentbench import grading
from agentbench.grading import FrozenABCGrader
from agentbench.qualification import QualificationRequired


@pytest.mark.parametrize("status", ["pending", "unknown", None])
def test_paid_legacy_judge_requires_all_initial_qualifications_before_provider(
    tmp_path, monkeypatch, status
):
    items = [{"eligibility": {"status": "eligible"}}, {}]
    if status is not None:
        items[1]["eligibility"] = {"status": status}

    def forbid(*args, **kwargs):
        pytest.fail("Pending scope constructed a paid judge/scorer")

    monkeypatch.setattr(grading, "load", forbid)
    with pytest.raises(QualificationRequired):
        FrozenABCGrader({"provider": "gateway-chat-completions"}, "fake-key").grade(
            items, [], tmp_path / "derived"
        )
    assert not (tmp_path / "derived").exists()
