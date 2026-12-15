"""The ``roboquiz`` runtime family: the 600 shared RoboQuiz scenes on the checkout's ``simulator/``."""

import hashlib
import json
from pathlib import Path

import pytest

from agentbench.id24 import roboquiz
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
                 f"task/RoboDojo/config/match_and_pick_from_conveyor.yml", *roboquiz.SIMULATOR_FILES]:
        _write(root / name, f"# {name}\n")
    monkeypatch.setenv("ROBOQUIZ_SIMULATOR_ROOT", str(root))
    return root


def _record(tmp_path, task=TASK, slot="ID1", layout_id=0, with_layout=True, with_manifest=True):
    raw = tmp_path / "raw" / task / slot
    files = []
    if with_layout:
        files.append(_write(raw / "layout.json", {"Rigid": {"digit": [{"category": "digit", "category_idx": 1,
                                                                        "label": "digit_1"}]}}))
    if with_layout and with_manifest:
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
        runtime=dict(family="roboquiz", simulator="simulator", task_name=task, episode_directory=str(raw),
                     task_source=None, source_files=[]),
        scoring=dict(kind="native_partial", native_partial_score=True),
    )


def test_binding_routes_to_roboquiz_and_is_stable(tmp_path, simulator):
    record = _record(tmp_path)
    binding = resolve_runtime(record)
    assert binding["family"] == "roboquiz" and binding["execution_lock"] is None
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
    spec = roboquiz.launch_description(record, resolve_runtime(record))
    assert spec["native_root"] == str(simulator.resolve())
    assert spec["physical_layout"]["Rigid"]["digit"][0]["label"] == "digit_1"
    assert spec["source_layout_path"] == str(Path(record["payload_directory"]) / "layout.json")
    assert set(spec["source_runtime"]) == {"sim", "scene", "camera", "robot", "task_env"}


def test_conveyor_runs_from_its_layout_without_scene_manifest(tmp_path, simulator):
    conveyor = "match_and_pick_from_conveyor"
    record = _record(tmp_path, task=conveyor, with_manifest=False)
    binding = resolve_runtime(record)
    assert binding["missing_input_names"] == []
    spec = roboquiz.launch_description(record, binding)
    assert spec["source_layout_path"].endswith("layout.json") and spec["physical_layout"]["Rigid"]
    missing = resolve_runtime(_record(tmp_path / "bare", task=conveyor, with_layout=False))
    assert missing["missing_input_names"] == ["layout.json"]


def test_backend_binds_without_execution_locks(tmp_path, simulator):
    from agentbench.runtime.id24_backend import bind_execution, runtime_admission

    record = _record(tmp_path)
    assert bind_execution(record)["family"] == "roboquiz"
    admitted = runtime_admission(record)
    assert admitted["receipt"]["status"] == "admitted"
    assert admitted["receipt"]["admission_basis"] == "verified_sources"


def test_model_instruction_is_the_evaluation_text(tmp_path, simulator):
    from agentbench.id24.instructions import model_instruction

    record = _record(tmp_path)
    receipt = model_instruction(record)
    assert receipt["text"] == record["instruction"]["text"] and receipt["changed"] is False
    assert receipt["source"] == "roboquiz_evaluation_instruction"


def test_play_wording_policy_does_not_apply_to_roboquiz_cases(tmp_path, simulator):
    from agentbench.id24.instructions import model_instruction

    record = _record(tmp_path, task="play_stacking_toy")
    record["instruction"]["text"] = "Place all 4 five-pointed star pieces onto their matching pegs"
    assert model_instruction(record)["text"] == record["instruction"]["text"]


def test_data_root_defaults_to_roboquiz_track1(tmp_path, monkeypatch):
    from agentbench import datapaths

    monkeypatch.delenv("E2RUA_DATA", raising=False)
    monkeypatch.setenv("E2RUA_MACHINE", str(tmp_path / "absent.json"))
    monkeypatch.setenv("ROBOQUIZ_DATA_ROOT", str(tmp_path / "shared"))
    assert datapaths.data_root() == tmp_path / "shared" / "track1"
    monkeypatch.setenv("E2RUA_DATA", str(tmp_path / "own"))
    assert datapaths.data_root() == tmp_path / "own"


def test_simulator_root_defaults_to_the_checkout(monkeypatch, tmp_path):
    from agentbench import datapaths

    monkeypatch.delenv("ROBOQUIZ_SIMULATOR_ROOT", raising=False)
    monkeypatch.setenv("E2RUA_MACHINE", str(tmp_path / "absent.json"))
    assert datapaths.simulator_root() == datapaths.REPO.parents[1] / "simulator"


class _Manager:
    def __init__(self, checks=(), adapters=()):
        self.check_list, self.final_check_list, self.trigger_check_list = [list(checks)], [[]], [[]]
        self.prompt_adapters = list(adapters)


class _Layout:
    def __init__(self, objects=None):
        self.objects = objects or {}
        self.instance_type_by_env = [{name: kind for name, (kind, _) in self.objects.items()}]

    def get_scene_object(self, index, name):
        return self.objects[name][1]


class _Env:
    num_envs = 1

    def __init__(self, manager, objects=None):
        from types import SimpleNamespace

        self.reward_manager, self.calls = manager, []
        self.scene_manager = SimpleNamespace(layout_manager=_Layout(objects))

    def run_reward(self):
        self.calls.append("run_reward")


class _ScoredEnv(_Env):
    def get_score(self):
        self.calls.append("get_score")


def _register(env, monkeypatch):
    import sys
    import types

    from agentbench.runtime.id24_roboquiz import roboquiz_session_class

    observer = types.ModuleType("Metrics.observer")
    observer.bind_task_goals = lambda value: value.calls.append("bind_task_goals")
    monkeypatch.setitem(sys.modules, "Metrics", types.ModuleType("Metrics"))
    monkeypatch.setitem(sys.modules, "Metrics.observer", observer)
    session = roboquiz_session_class(object)()
    session.env = env
    return session._register_native_evaluation()


def test_registration_follows_run_eval_with_and_without_staged_scores(monkeypatch):
    # conveyor: run_reward registers one lift check and the task has no get_score (run_eval skips it too)
    plain = _Env(_Manager(checks=["lift"]))
    assert _register(plain, monkeypatch)["condition_group_counts"]["check_list"] == [1]
    assert plain.calls == ["run_reward", "bind_task_goals"]
    # a prompt-adapter task: no native checks, one adapter, staged score
    staged = _ScoredEnv(_Manager(adapters=["classify"]))
    assert _register(staged, monkeypatch)["prompt_adapters"] == 1
    assert staged.calls == ["run_reward", "get_score", "bind_task_goals"]


def test_registration_refuses_an_episode_without_completion_conditions(monkeypatch):
    with pytest.raises(ID24RuntimeError, match="roboquiz_task_completion_conditions_empty"):
        _register(_Env(_Manager()), monkeypatch)


def test_frame_zero_velocity_is_bound_only_where_the_recording_has_it():
    """clear_keyboard_then_close_laptop ID1 records NaN velocities for the laptop (velocity_valid false): the
    native default stays, the recorded velocity of a rigid object is bound, and a bad recorded row still fails."""
    from types import SimpleNamespace

    import pytest

    from agentbench.id24.runtime import ID24RuntimeError
    from agentbench.runtime.id24_rigid import bind_frame_velocity

    nan = float("nan")
    laptop = SimpleNamespace(_default_linear_velocity=[0, 0, 0], _default_angular_velocity=[0, 0, 0])
    assert not bind_frame_velocity(laptop, dict(velocity_valid=False, linear_velocity=[nan] * 3,
                                                angular_velocity=[nan] * 3), "laptop")
    assert laptop._default_linear_velocity == [0, 0, 0]
    block = SimpleNamespace(_default_linear_velocity=None, _default_angular_velocity=None)
    assert bind_frame_velocity(block, dict(velocity_valid=True, linear_velocity=[1, 2, 3],
                                           angular_velocity=[0, 0, 1]), "block")
    assert block._default_linear_velocity == [1.0, 2.0, 3.0]
    with pytest.raises(ID24RuntimeError, match="block/linear_velocity"):
        bind_frame_velocity(block, dict(linear_velocity=[nan] * 3), "block")


def test_geometry_env_origins_move_to_the_host_before_goal_binding(monkeypatch):
    """GeometryObject keeps a CUDA env origin and subtracts it from a host pose (laptop scenes' ``mat``): the origin
    is replaced by its host copy before the goal adapters run; other object classes are left alone."""
    from types import SimpleNamespace

    class Device:      # a CUDA tensor's detach().cpu().numpy() chain
        def __init__(self, value):
            self.value = value

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return list(self.value)

    mat = SimpleNamespace(env_origin=Device([7.0, 0.0, 0.0]))
    laptop = SimpleNamespace(env_origin=Device([7.0, 0.0, 0.0]))
    env = _ScoredEnv(_Manager(adapters=[object()]), {"mat": ("geometry", mat), "laptop": ("articulation", laptop)})
    result = _register(env, monkeypatch)
    assert result["geometry_origins_on_host"] == ["mat"]
    assert mat.env_origin == [7.0, 0.0, 0.0] and isinstance(laptop.env_origin, Device)


def test_roboquiz_preinit_loads_conveyor_node_only_for_conveyor(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    from agentbench.runtime.id24_backend import install_preinit

    enabled = []

    def enable(name):
        enabled.append(name)
        return True

    extensions = SimpleNamespace(enable_extension=enable)
    monkeypatch.setitem(sys.modules, "isaacsim.core.utils.extensions", extensions)
    case = dict(id24_runtime=dict(binding=dict(family="roboquiz")), id24_record=dict(task_name=TASK))
    assert install_preinit(case, tmp_path) is None
    assert enabled == []
    case["id24_record"]["task_name"] = "match_and_pick_from_conveyor"
    assert install_preinit(case, tmp_path) is None
    assert enabled == ["isaacsim.asset.gen.conveyor"]
    extensions.enable_extension = lambda name: False
    with pytest.raises(ID24RuntimeError, match="conveyor_extension_unavailable"):
        install_preinit(case, tmp_path)


def test_roboquiz_episode_layout_overrides_both_environment_spellings(tmp_path, monkeypatch):
    import os

    from agentbench.runtime.id24_roboquiz import configure_process

    for key in ("ROBOQUIZ_LAYOUT_PATH", "ROBOEXAM_LAYOUT_PATH", "SINGLE_LAYOUT",
                "ROBOQUIZ_RULE_PROFILE", "ROBODOJO_ACTION_LOG_DIR", "ROBODOJO_TIMING_LOG_DIR"):
        monkeypatch.setenv(key, "stale")
    layout = str(tmp_path / "layout.json")
    receipt = configure_process(dict(id24_roboquiz=dict(source_layout_path=layout)), tmp_path)
    assert os.environ["SINGLE_LAYOUT"] == layout
    assert os.environ["ROBOQUIZ_RULE_PROFILE"] == "strict"
    assert receipt["rule_profile"] == "strict"
    assert "ROBOQUIZ_LAYOUT_PATH" not in os.environ
    assert "ROBOEXAM_LAYOUT_PATH" not in os.environ


def test_conveyor_readback_precedes_setup_and_reset_uses_articulation_device():
    from types import SimpleNamespace

    from agentbench.runtime.id24_roboquiz import install_conveyor_readback

    calls = []
    env = SimpleNamespace(_setup_scene=lambda sim: calls.append("setup"))
    sim = SimpleNamespace(scene=SimpleNamespace(articulations={"robot": SimpleNamespace(device="cpu")}),
                          _reset_idx=lambda env_ids: calls.append(env_ids))
    settings = SimpleNamespace(set_bool=lambda key, value: calls.append((key, value)))
    install_conveyor_readback(env, settings)
    env._setup_scene(sim)
    assert calls == [("/physics/suppressReadback", False), "setup"]
    ids = SimpleNamespace(to=lambda *, device: ("converted", device))
    sim._reset_idx(ids)
    assert calls[-1] == ("converted", "cpu")
    sim._reset_idx([0])
    assert calls[-1] == [0]
    sim.scene.articulations["other"] = SimpleNamespace(device="cuda:1")
    with pytest.raises(ID24RuntimeError, match="articulation_devices"):
        sim._reset_idx(ids)


def test_conveyor_robot_buffer_view_preserves_native_context_and_live_joints():
    from types import SimpleNamespace

    from agentbench.runtime.id24_roboquiz import _align_conveyor_robot_buffers

    class Manager:
        def get_link_pose(self):
            return self.scene.env_origins, self.robot_key[0]

        def control_robot(self):
            return self.sim.sim.device, self.scene.num_envs

    manager = Manager()
    manager.robot_key = []
    manager.sim = SimpleNamespace(sim=SimpleNamespace(device="cuda:1"))
    origins = SimpleNamespace(to=lambda device: ("origin", device))
    manager.scene = SimpleNamespace(num_envs=1, env_origins=origins)
    _align_conveyor_robot_buffers(manager, "cpu")
    manager.robot_key.append("arm")
    assert manager.get_link_pose() == (("origin", "cpu"), "arm")
    assert manager.control_robot() == ("cpu", 1)
    assert manager.scene.env_origins is origins and manager.sim.sim.device == "cuda:1"


@pytest.mark.parametrize("task, reapplied", [("match_and_pick_from_conveyor", True),
                                            ("imitate_sorting_sequence", True), (TASK, False)])
def test_moving_tasks_reapply_frame_zero_after_settling(task, reapplied):
    from types import SimpleNamespace

    from agentbench.runtime.id24_roboquiz import restore_objects

    calls, velocities = [], []
    rigid = SimpleNamespace(get_velocities=lambda: SimpleNamespace(new_tensor=lambda values: values),
                            set_velocities=velocities.append)
    obj = SimpleNamespace(default_pos=None, default_ori=None, _default_linear_velocity=None,
                          _default_angular_velocity=None, _rigid_prim_view=rigid)
    obj.apply_saved_pose = lambda: calls.append(("restore", obj._default_linear_velocity))
    lm = SimpleNamespace(get_instance_name=lambda index, label: label, get_scene_object=lambda index, name: obj,
                         get_instance_pose=lambda *args, **kwargs: (obj.default_pos, obj.default_ori))
    env = SimpleNamespace(scene_manager=SimpleNamespace(layout_manager=lm,
                          apply_saved_poses=lambda ids: calls.append(("settle", ids))))
    frame = dict(pose=[0, 1, 2, 1, 0, 0, 0], velocity_valid=True,
                 linear_velocity=[0.1, 0, 0], angular_velocity=[0, 0, 0.2])
    receipt = restore_objects(env, dict(task_name=task), {}, dict(objects=dict(target=frame)))
    assert calls == [("settle", [0])] + ([("restore", [0.1, 0, 0])] if reapplied else [])
    assert velocities == ([[[0.1, 0, 0, 0, 0, 0.2]]] if task == "imitate_sorting_sequence" else [])
    assert receipt["objects"]["target"]["within_tolerance"]


def test_process_selector_pins_match_public_simulator_and_keep_legacy_pins():
    from agentbench.id24.process_archive import _selector_source_pins
    from agentbench.process_semantics import AUDITED_NATIVE_SHA256

    root = Path(__file__).resolve().parents[3] / "simulator"
    pins = _selector_source_pins({"runtime": {"family": "roboquiz"}})
    assert set(pins) == set(AUDITED_NATIVE_SHA256)
    assert pins != AUDITED_NATIVE_SHA256
    assert _selector_source_pins({"runtime": {"family": "native_rigid"}}) == AUDITED_NATIVE_SHA256
    if root.is_dir():
        assert {name: _sha(root / name) for name in pins} == pins


@pytest.mark.parametrize("slot", ["B4", "B5"])
def test_mug_manifest_accepts_canonical_layout_without_changing_particles(tmp_path, slot):
    from agentbench.runtime.id24_roboquiz import _episode_directory

    source = tmp_path / "source"
    layout = {"Fluid": {"fill": {"positions": [[0.1, 0.2, 0.3]], "count": 1}}}
    raw = _write(source / "layout.json", layout).read_bytes()
    canonical = json.dumps(layout, sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.sha256(canonical).hexdigest()
    manifest = _write(source / "scene_manifest.json", {"layout_sha256": digest})
    _write(source / "task_initial_state.json", {"fluid": {}})
    native = _write(tmp_path / "private/id24_native_layout.json", json.loads(canonical))
    case = {"id24_record": {"case_id": f"unibench-ood24-v1/hold_water_mug/{slot}"},
            "id24_roboquiz": {"episode_directory": str(source)}, "layout_path": str(native)}
    view = Path(_episode_directory(case, tmp_path))
    loaded = json.loads((view / "layout.json").read_text())
    assert loaded == layout and json.dumps(loaded, separators=(",", ":")).encode() == canonical
    assert (view / "scene_manifest.json").read_bytes() == manifest.read_bytes()
    assert (source / "layout.json").read_bytes() == raw
    case["id24_record"]["case_id"] = "unibench-ood24-v1/hold_water_mug/B3"
    assert Path(_episode_directory(case, tmp_path)) == source
