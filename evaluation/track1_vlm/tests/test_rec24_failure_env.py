import os

from agentbench.id24.rec24 import failure_replay_env


def test_failure_replay_env_is_scoped_to_the_reset(monkeypatch):
    monkeypatch.delenv("FAILURE_HDF", raising=False)
    with failure_replay_env({"hdf5": {"path": "/data/episode.hdf5"}}):
        assert os.environ["FAILURE_HDF"] == "/data/episode.hdf5"
    assert "FAILURE_HDF" not in os.environ
    monkeypatch.setenv("FAILURE_HDF", "outer")
    with failure_replay_env({"hdf5": {"path": "/data/episode.hdf5"}}):
        pass
    assert os.environ["FAILURE_HDF"] == "outer"


def test_store_tools_rec_prompt_is_accepted_as_free_order_recovery():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from evaluation.track3_policy.task_contracts import episode_contract

    labels = ["hammer", "pliers", "tape_measure", "wrench", "toolbox"]
    layout = {"Rigid": {"test": [{"label": x} for x in labels]}}
    manifest = {"instruction": "Put all four tools into their own matching toolbox slots, release them and "
                               "return both robot arms home.",
                "task_order": ["tape_measure", "hammer", "pliers", "wrench"]}
    with failure_replay_env({"hdf5": {"path": "/data/episode.hdf5"}}):
        contract = episode_contract("store_tools_in_toolbox", layout, manifest, {})
    assert [s["targets"] for s in contract["stages"]] == [["hammer"], ["pliers"], ["tape_measure"], ["wrench"]]
