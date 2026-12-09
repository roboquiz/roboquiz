"""REC24 failure recovery: boundaries, replay chunks, fidelity, observation phase."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from agentbench.id24 import rec24
from agentbench import datapaths

ROOT = Path(__file__).resolve().parents[1]
TICKS = [-1] + [4 + 5 * i for i in range(99)]  # 100 samples, 5 physics ticks each


def phases(fault, recovery, n=100):
    out = ["canonical"] * n
    for i in range(*fault):
        out[i] = "failure:continued_after_missing_step:approach"
    for i in range(*recovery):
        out[i] = "recovery:insert_missing_step:place"
    return out


def test_phase_labels_give_the_last_fault_sample_before_recovery():
    b = rec24.failure_boundaries({}, phases((20, 40), (41, 60)), TICKS)
    assert b["source"] == "timeline_phase" and b["failure_end"] == 39 and b["failure_start"] == 20
    assert b["takeover"] == {"sample": 39, "control_ticks": TICKS[39] + 1}


def test_fault_without_recovery_labels_ends_at_the_last_fault_sample():
    ph = ["canonical"] * 100
    for i in range(30, 45):
        ph[i] = "eval_fault_wp:misaligned_press"
    assert rec24.failure_boundaries({}, ph, TICKS)["failure_end"] == 44


def test_explicit_metadata_wins_and_agreement_is_recorded():
    meta = {"failure_recovery_gt": {"boundary_frames": {"failure_start:missing_step": 20, "failure_end:missing_step": 41}}}
    b = rec24.failure_boundaries(meta, phases((20, 40), (42, 60)), TICKS)
    assert b["source"] == "metadata.boundary_frames" and b["failure_end"] == 41 and b["phase_agreement_samples"] == 2
    pour = {"validation": {"eval90_recovery": {"takeover": {"frame": 33, "tick": 999}}}}
    assert rec24.failure_boundaries(pour, ["x"] * 100, TICKS)["source"].endswith("takeover")


def test_owner_adopted_bounds_win_over_the_recording():
    # RoboQuiz's current recovery report moved classify R5's handoff after the fault (v4: failure_end 2677).
    owner = {"bounds": {"failure_start": 50, "failure_end": 55, "recovery_start": 56}, "revision": "v4", "report": "r.json"}
    meta = {"failure_recovery_gt": {"boundary_frames": {"failure_end:missing_step": 41}}}
    b = rec24.failure_boundaries(meta, phases((20, 40), (42, 60)), TICKS, adopted=owner)
    assert b["source"] == "roboquiz.recovery_current" and b["failure_end"] == 55 and b["failure_start"] == 50
    assert b["adopted"]["revision"] == "v4" and b["takeover"] == {"sample": 55, "control_ticks": TICKS[55] + 1}
    with pytest.raises(rec24.RecError, match="adopted_failure_end_missing"):
        rec24.failure_boundaries({}, ["x"] * 100, TICKS, adopted={"bounds": {"recovery_start": 56}})


def test_recovery_tick_metadata_maps_to_the_last_sample_before_it():
    meta = {"failure_recovery_gt": {"recovery_start_tick": 100}}
    b = rec24.failure_boundaries(meta, ["x"] * 100, TICKS)
    assert b["source"] == "metadata.recovery_start_tick" and TICKS[b["failure_end"]] < 100 <= TICKS[b["failure_end"] + 1]


def test_unbound_or_outside_boundaries_fail_closed():
    with pytest.raises(rec24.RecError, match="unbound"):
        rec24.failure_boundaries({}, ["x"] * 100, TICKS)
    with pytest.raises(rec24.RecError, match="outside"):
        rec24.failure_boundaries({"validation": {"eval90_recovery": {"takeover": {"frame": 99}}}}, ["x"] * 100, TICKS)


def test_replay_chunks_cover_exactly_the_recorded_prefix():
    chunks = rec24.chunks(95, 10)
    assert chunks[0] == (0, 10) and chunks[-1] == (90, 95) and len(chunks) == rec24.native_steps(95, 10) == 10
    assert rec24.observation_stride(100) == rec24.OBSERVATION_MIN_STRIDE_STEPS
    assert rec24.observation_stride(4000) == 200  # at most OBSERVATION_MAX_TURNS turns


def test_fidelity_passes_only_within_tolerance():
    pose = [0, 0, 0.8, 1, 0, 0, 0]
    ok = rec24.fidelity({"a": pose}, {"a": [0.005, 0, 0.8, 1, 0, 0, 0]}, {"left": [0] * 6}, {"left": [0.01] * 6})
    assert ok["passed"] and ok["worst_position_m"] == pytest.approx(0.005)
    far = rec24.fidelity({"a": pose}, {"a": [0.1, 0, 0.8, 1, 0, 0, 0]}, {"left": [0] * 6}, {"left": [0] * 6})
    missing = rec24.fidelity({"a": pose}, {}, {"left": [0] * 6}, {"left": [0] * 6})
    yaw = [0, 0, 0.8, 0.9659, 0, 0, 0.2588]  # 30 degrees about z: advisory only
    tilt = [0, 0, 0.8, 0.7071, 0.7071, 0, 0]  # 90 degrees about x: tipped over
    assert rec24.fidelity({"a": pose}, {"a": yaw}, {"left": [0] * 6}, {"left": [0] * 6})["passed"]
    assert not rec24.fidelity({"a": pose}, {"a": tilt}, {"left": [0] * 6}, {"left": [0] * 6})["passed"]
    assert not far["passed"] and not missing["passed"]


class FakeEnv:
    def __init__(self):
        robot = lambda side: SimpleNamespace(type="target", arm_name=f"{side}_arm", gripper_name=f"{side}_ee")
        self.pushed, self.steps, self.checks = [], 0, 0
        self.robot_manager = SimpleNamespace(robot_list=[robot("left"), robot("right")],
                                             process_name=lambda name: name + "_joint_state",
                                             control_manager=SimpleNamespace(push=lambda envs, seqs: self.pushed.extend(seqs[0])))
        self.reward_manager = SimpleNamespace(step=lambda env_idx_list: setattr(self, "checks", self.checks + 1))
        self.take_action_cnt = [0]

    def have_empty(self, envs):
        return self.steps >= len(self.pushed)

    def step(self, env_idx_list):
        self.steps += 1

    def is_episode_end(self):
        pass


def test_replay_step_pushes_recorded_per_tick_targets_without_counting_actions():
    env = FakeEnv()
    arrays = {(side, part): np.arange(30 * (6 if part == "arm" else 2), dtype=float).reshape(30, -1)
              for side in ("left", "right") for part in ("arm", "ee")}
    rec24.replay_native_step(env, arrays, 10, 20)
    assert len(env.pushed) == 10 and env.steps == 10 and env.checks == 1 and env.take_action_cnt == [0]
    assert env.pushed[0]["left_arm_joint_state"]["position"] == arrays[("left", "arm")][10].tolist()
    assert env.pushed[-1]["right_ee_joint_state"]["position"] == arrays[("right", "ee")][19].tolist()


class FakeBase:
    """Stands in for the goal tools: start/_check/_observation/_rpc/act."""

    def __init__(self, output):
        self.output, self.history, self.tick, self.phase = Path(output), [], 0, "start"
        self.observation_path = self.output / "observation.json"
        self.calls, self.executed = [], 0

    def start(self, **arguments):
        self.phase = "act"
        return self._observation(None)

    def _check(self, name, arguments):
        return self.output / f"obs_{len(self.history) + 1:03d}"

    def _observation(self, directory, *, result=None):
        packet = {"decision": len(self.history)}
        self.observation_path.write_text(json.dumps(packet))
        return packet

    def _rpc(self, op, **arguments):
        self.calls.append((op, arguments))
        if op != "failure_replay":
            return {}
        done = min(sum(a["steps"] for o, a in self.calls if o == "failure_replay"), 120)
        return {"replayed_steps": done, "total_steps": 120, "takeover": done == 120,
                "report": {"fidelity": {"passed": True}} if done == 120 else None}

    def act(self, **arguments):
        self.executed += 1
        self.history.append({"decision": len(self.history)})
        return self._observation(None)


def test_observation_phase_records_but_never_executes_then_hands_over(tmp_path):
    cls = rec24.failure_tools_class(FakeBase, {"native_steps": 120})
    tools = cls(tmp_path)
    tools.start()
    packets = [tools.act(response={"mode": "hold"}) for _ in range(3)]
    replays = [c for c in tools.calls if c[0] == "failure_replay"]
    ledger = [c for c in tools.calls if c[0] == "record_codex_decision"]
    assert tools.executed == 0 and [c[1]["steps"] for c in replays] == [50, 50, 50]
    assert [c[1]["decision"] for c in ledger] == [0, 1, 2] and all(c[1]["response"]["mode"] == "stop" and c[1]["response"]["steps"] == 0 for c in ledger)
    assert packets[0]["control_status"]["phase"] == "observation" and not packets[0]["control_status"]["commands_executed"]
    assert packets[-1]["control_status"]["phase"] == "takeover"
    assert (tmp_path / "rec24_takeover.json").is_file() and (tmp_path / "rec24_observation_000.json").is_file()
    assert all(h["rec24_observation"] and h["executed_steps"] == 0 for h in tools.history)
    after = tools.act(response={"mode": "hold"})
    assert tools.executed == 1 and "control_status" not in after


def test_frozen_release_binds_takeover_and_recorded_control():
    path = datapaths.contract("scenes/unibench-rec24-v1.json")
    if not path.is_file():
        pytest.skip("REC24 manifest not frozen in this checkout")
    from agentbench.id24.manifest import REC_RELEASE, load_manifest
    manifest = load_manifest(path)
    roboquiz = all((c.get("runtime") or {}).get("family") == "roboquiz" for c in manifest["cases"])
    # the paper release froze 115 REC cases; RoboQuiz's 600-scene set has all 120
    assert manifest["name"] == REC_RELEASE and len(manifest["cases"]) == (120 if roboquiz else 115)
    for case in manifest["cases"]:
        rec = case["rec24"]
        assert rec["native_steps"] == rec24.native_steps(rec["takeover"]["control_ticks"], rec["control_interval_ticks"])
        assert set(rec["hdf5"]["control_sha256"]) == {f"control/applied/{a}_{p}_joint_state"
                                                     for a in ("left", "right") for p in ("arm", "ee")}
        # the paper release kept the recording's own text next to the evaluation24 view; RoboQuiz shows its own
        assert case["instruction"]["text"] if roboquiz else case["instruction"]["raw_episode_instruction"]


def test_qualification_gate_is_pinned_and_contract_bound(tmp_path, monkeypatch):
    from agentbench.storage import fingerprint, case_digest
    from datapkg import write_manifest
    case = {"case_id": "unibench-rec24-v1/build_tower/REC1", "task_name": "build_tower", "layout_id": 40}
    monkeypatch.setenv(datapaths.ENV, str(tmp_path))
    path = tmp_path / "contracts/rec24.qualification.v1.json"
    monkeypatch.setattr(rec24, "QUALIFICATION", path)
    assert rec24.qualified(case) is None  # not in the data package's MANIFEST.json: nothing is pinned
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"cases": {case["case_id"]: {"status": "qualified",
                                                            "case_contract_sha256": case_digest(case)}}}))
    write_manifest(tmp_path)
    assert rec24.qualified(case) is True
    assert rec24.qualified(dict(case, layout_id=41, case_id=case["case_id"])) is False  # other contract
    assert rec24.qualified(dict(case, case_id="unibench-rec24-v1/build_tower/REC2")) is False
    path.write_text("{}")
    with pytest.raises(rec24.RecError, match="qualification_table_changed"):
        rec24.qualified(case)


def test_fidelity_uses_displacement_since_reset_and_skips_untracked():
    rec0, rec = [0, 0, 0.8, 1, 0, 0, 0], [0.1, 0, 0.8, 1, 0, 0, 0]
    live0, live = [0.077, 0, 0.8, 1, 0, 0, 0], [0.177, 0, 0.8, 1, 0, 0, 0]  # constant reference offset
    joints = {"left": [0] * 6}
    assert not rec24.fidelity({"laptop": rec}, {"laptop": live}, joints, joints)["passed"]
    ok = rec24.fidelity({"laptop": rec, "water": rec}, {"laptop": live}, joints, joints,
                        {"laptop": rec0}, {"laptop": live0}, untracked={"water": "TypeError"})
    assert ok["passed"] and ok["not_tracked_objects"] == ["water"]
    assert ok["objects"]["laptop"]["position_error_m"] < 1e-9
