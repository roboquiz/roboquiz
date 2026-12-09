"""Save the native observations used by offline progress and checkpoint scoring."""

import gzip
import json
import math

from ..storage import write_new
from .process_capture import _safe


def capture_progress(env, root):
    """Observe the existing judge once per physics tick, without stepping it again."""
    adapter = env.reward_manager.prompt_adapters[0]
    folder = root / "private/id24_new7"
    folder.mkdir(parents=True, exist_ok=True)
    stream = gzip.open(folder / "physics_evidence.jsonl.gz", "xt", compresslevel=1)
    origin = float(env.reward_manager._subtask_time())

    def record(frame):
        derived = dict(frame)
        time = float(derived.pop("time")) - origin
        poses = derived.pop("poses")
        row = dict(time=time, poses=poses, derived=derived)
        stream.write(json.dumps(row, default=_safe, allow_nan=False, separators=(",", ":")) + "\n")

    if env.task_name == "set_button_colors":
        initial, events = adapter.initial, []
        install_buttons(env, adapter, record)
    else:
        machine = adapter.judge.machine
        initial, events = machine.initial, machine.events
        # Goal binding may already have sampled tick zero.
        for frame in machine.history:
            record(frame)
        step = machine.step

        def observe(frame):
            result = step(frame)
            record(machine.history[-1])
            return result

        machine.step = observe

    def finish():
        stream.close()
        relative = [dict(e, time=e["time"] - origin) for e in events]
        write_new(folder / "initialization.json",
                  dict(actual_initial_state=_safe(initial), native_report={"events": _safe(relative)}))

    return finish


def install_buttons(env, adapter, record):
    """Capture the initial reading and every subsequent physics tick after goal binding."""
    layout = env.scene_manager.layout_manager
    buttons = {}
    for label in ("left_button", "right_button"):
        name = layout.get_instance_name(adapter.index, label)
        buttons[label] = layout.get_scene_object(adapter.index, name)

    def sample():
        ratios = {}
        for label, button in buttons.items():
            joints = button.get_all_joints_info()
            if len(joints) != 1:
                raise ValueError(f"{label}: expected one physical joint")
            joint = next(iter(joints.values()))
            lo, hi, position = (float(joint[key]) for key in ("lower", "upper", "position"))
            if not all(map(math.isfinite, (lo, hi, position))) or hi <= lo:
                raise ValueError(f"{label}: invalid physical joint readback")
            ratios[label] = (position - lo) / (hi - lo)
        record(dict(time=float(env.reward_manager._subtask_time()), poses={}, button_ratios=ratios))

    previous = getattr(env.sim, "physical_observation_hook", None)

    def after_step():
        if previous is not None:
            previous()
        sample()

    sample()
    env.sim.physical_observation_hook = after_step
