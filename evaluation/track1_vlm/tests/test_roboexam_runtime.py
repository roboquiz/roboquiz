"""The ``roboexam`` runtime family: the 600 shared RoboExam scenes on the checkout's ``simulator/``."""

import hashlib
import json
from pathlib import Path

import pytest

from agentbench.id24 import roboexam
from agentbench.id24.runtime import ID24RuntimeError, resolve_runtime, verify_runtime_sources

TASK = "arrange_largest_number"


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) if not isinstance(value, str) else value)
    return path


@pytest.fixture
def simulator(tmp_path, monkeypatch):
    root = tmp_path / "simulator"
    for name in [f"task/RoboDojo/tasks/{TASK}.py", f"task/RoboDojo/config/{TASK}.yml",
                 f"task/RoboDojo/tasks/match_and_pick_from_conveyor.py",
                 f"task/RoboDojo/config/match_and_pick_from_conveyor.yml", *roboexam.SIMULATOR_FILES]:
        _write(root / name, f"# {name}\n")
    monkeypatch.setenv("ROBOEXAM_SIMULATOR_ROOT", str(root))
    return root


def _record(tmp_path, task=TASK, slot="ID1", layout_id=0, with_layout=True):
    raw = tmp_path / "raw" / task / slot
    files = []
    if with_layout:
        files.append(_write(raw / "layout.json", {"Rigid": {"digit": [{"category": "digit", "category_idx": 1,
                                                                        "label": "digit_1"}]}}))
        files.append(_write(raw / "scene_manifest.json", {"task_name": task, "instruction": "recorded text"}))
    files.append(_write(raw / "runtime_resolved_config.json", {"sim": {}, "scene": {}, "camera": {}, "robot": {},
                                                               "task_env": {}}))
    instruction = _write(tmp_path / "bundle" / task / slot / "episode-000000.json", {"instruction": "read 9832"})
    files.append(instruction)
    text = "Place the digits on the pads so that they read 9832 from left to right."
    release = "unibench-id24-v1" if slot.startswith("ID") else "unibench-ood24-v1"
    return dict(
        task_name=task, case_id=f"{release}/{task}/{slot}", layout_id=layout_id, split="id",
        source_directory=str(raw), payload_directory=str(raw), scene_seed=7,
        instruction=dict(text=text, source_path=str(instruction), field="instruction",
                         sha256=hashlib.sha256(text.encode()).hexdigest()),
        files=[dict(path=str(p), sha256=_sha(p), role="source_manifest") for p in files],
        initial_state_slices=[],
        runtime=dict(family="roboexam", simulator="simulator", task_name=task, episode_directory=str(raw),
                     task_source=None, source_files=[]),
        scoring=dict(kind="native_partial", native_partial_score=True),
    )


def test_binding_routes_to_roboexam_and_is_stable(tmp_path, simulator):
    record = _record(tmp_path)
    binding = resolve_runtime(record)
    assert binding["family"] == "roboexam" and binding["execution_lock"] is None
    assert binding["missing_input_names"] == []
    assert binding["score_source"] == "reward_manager.get_score"
    assert resolve_runtime(record) == binding
    changed = dict(record, instruction=dict(record["instruction"], text="other"))
    assert resolve_runtime(changed)["binding_sha256"] != binding["binding_sha256"]


def test_binding_reports_missing_layout(tmp_path, simulator):
    binding = resolve_runtime(_record(tmp_path, with_layout=False))
    assert binding["missing_input_names"] == ["layout.json", "scene_manifest.json"]
    with pytest.raises(ID24RuntimeError, match="inputs_missing"):
        verify_runtime_sources(binding)


def test_binding_requires_matching_episode_directory(tmp_path, simulator):
    record = _record(tmp_path)
    record["runtime"]["episode_directory"] = str(tmp_path / "elsewhere")
    with pytest.raises(ID24RuntimeError, match="episode_directory"):
        resolve_runtime(record)


def test_sources_verify_inputs_and_bind_simulator(tmp_path, simulator):
    record = _record(tmp_path)
    receipt = verify_runtime_sources(resolve_runtime(record))
    assert receipt["status"] == "sources_verified" and receipt["pipeline_root"] is None
    assert Path(receipt["native_root"]) == simulator.resolve()
    assert f"task/RoboDojo/tasks/{TASK}.py" in receipt["simulator_sources"]
    Path(record["files"][0]["path"]).write_text("{}")
    with pytest.raises(ID24RuntimeError, match="bound_file_changed"):
        verify_runtime_sources(resolve_runtime(record))


def test_sources_require_the_simulator_task(tmp_path, simulator):
    record = _record(tmp_path)
    (simulator / f"task/RoboDojo/tasks/{TASK}.py").unlink()
    with pytest.raises(ID24RuntimeError, match="simulator_source_missing"):
        verify_runtime_sources(resolve_runtime(record))


def test_launch_description_uses_episode_layout_and_config(tmp_path, simulator):
    record = _record(tmp_path)
    spec = roboexam.launch_description(record, resolve_runtime(record))
    assert spec["native_root"] == str(simulator.resolve())
    assert spec["physical_layout"]["Rigid"]["digit"][0]["label"] == "digit_1"
    assert spec["source_layout_path"] == str(Path(record["payload_directory"]) / "layout.json")
    assert set(spec["source_runtime"]) == {"sim", "scene", "camera", "robot", "task_env"}


def test_conveyor_restore_is_not_connected(tmp_path, simulator):
    record = _record(tmp_path, task="match_and_pick_from_conveyor", with_layout=False)
    binding = resolve_runtime(record)
    assert binding["missing_input_names"] == []
    with pytest.raises(ID24RuntimeError, match="conveyor_restore_not_connected"):
        roboexam.launch_description(record, binding)


def test_backend_binds_without_execution_locks(tmp_path, simulator):
    from agentbench.runtime.id24_backend import bind_execution, runtime_admission

    record = _record(tmp_path)
    assert bind_execution(record)["family"] == "roboexam"
    admitted = runtime_admission(record)
    assert admitted["receipt"]["status"] == "admitted"
    assert admitted["receipt"]["admission_basis"] == "verified_sources"


def test_model_instruction_is_the_evaluation_text(tmp_path, simulator):
    from agentbench.id24.instructions import model_instruction

    record = _record(tmp_path)
    receipt = model_instruction(record)
    assert receipt["text"] == record["instruction"]["text"] and receipt["changed"] is False
    assert receipt["source"] == "roboexam_evaluation_instruction"


def test_play_wording_policy_does_not_apply_to_roboexam_cases(tmp_path, simulator):
    from agentbench.id24.instructions import model_instruction

    record = _record(tmp_path, task="play_stacking_toy")
    record["instruction"]["text"] = "Place all 4 five-pointed star pieces onto their matching pegs"
    assert model_instruction(record)["text"] == record["instruction"]["text"]


def test_data_root_defaults_to_roboexam_track1(tmp_path, monkeypatch):
    from agentbench import datapaths

    monkeypatch.delenv("E2RUA_DATA", raising=False)
    monkeypatch.setenv("E2RUA_MACHINE", str(tmp_path / "absent.json"))
    monkeypatch.setenv("ROBOEXAM_DATA_ROOT", str(tmp_path / "shared"))
    assert datapaths.data_root() == tmp_path / "shared" / "track1"
    monkeypatch.setenv("E2RUA_DATA", str(tmp_path / "own"))
    assert datapaths.data_root() == tmp_path / "own"


def test_simulator_root_defaults_to_the_checkout(monkeypatch, tmp_path):
    from agentbench import datapaths

    monkeypatch.delenv("ROBOEXAM_SIMULATOR_ROOT", raising=False)
    monkeypatch.setenv("E2RUA_MACHINE", str(tmp_path / "absent.json"))
    assert datapaths.simulator_root() == datapaths.REPO.parents[1] / "simulator"
