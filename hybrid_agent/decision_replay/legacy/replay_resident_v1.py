"""Bounded same-scene worker; each branch owns a new policy bridge and toolkit."""

import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=str) + "\n")


def validate(spec):
    assert spec["schema"] in {"pyrualean.resident_branches.v1", "pyrualean.action_resident_probe.v1"}
    assert 1 <= len(spec["branches"]) <= 64
    names = [x["name"] for x in spec["branches"]]
    assert len(names) == len(set(names))
    bound = {}
    for ref in spec["references"]:
        p = Path(ref["path"])
        data = p.read_bytes()
        assert hashlib.sha256(data).hexdigest() == ref["sha256"] and len(data) == ref["bytes"]
        bound[str(p)] = ref
    episodes = set()
    anchors = set()
    action_probe = spec["schema"] == "pyrualean.action_resident_probe.v1"
    for item in spec["branches"]:
        assert Path(item["name"]).name == item["name"] and item["name"] not in (".", "..")
        assert item["mode"] in ("plan", "agent")
        for key in ("case", "outcome"):
            assert item[key] in bound
        case = read(item["case"])
        episodes.add(str(Path(case["directory"]).parents[1]))
        if item["mode"] == "agent":
            assert item["response"] in bound and item["frames"] in bound
        if action_probe:
            assert item["mode"] == "agent"
            anchors.add((case["case_id"], case["snapshot_hash"]))
            for key in ("action_protocol", "routing", "service"):
                assert item[key] in bound
            assert item["condition"] in ("blank", "gt")
            protocol = read(item["action_protocol"])
            assert protocol["execution_protocol"] == "action_step_v1_two_plus_one"
            assert protocol["case_id"] == case["case_id"]
            for key in ("action_goal", "action_a0"):
                assert bound[protocol[key]["path"]] == protocol[key]
            if spec.get("retained_continuation"):
                assert item["initial_request"] in bound
                assert list(item["retained_mailboxes"]) == ["round_02"]
                for mailbox in item["retained_mailboxes"].values():
                    for key in ("inbox", "outbox", "response", "request", "state"):
                        assert mailbox[key] in bound
    if action_probe:
        assert len(anchors) == 1, "Grouped conditions must use the same frozen anchor"
    assert len(episodes) == 1, "Resident worker may only reuse this exact scene/episode"
    return episodes.pop()


def memory():
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,memory.used,memory.total", "--format=csv,noheader"], text=True
    ).strip()
    process = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(("VmRSS:", "VmHWM:", "Threads:")):
            k, v = line.split(":", 1)
            process[k] = v.strip()
    return dict(gpu=gpu, process=process, pid=os.getpid())


class LocalModelClient:
    """The unchanged evaluation loop uses the native Bridge without websocket I/O."""

    def __init__(self, bridge):
        self.bridge = bridge

    def call(self, func_name, **kwargs):
        if func_name == "trial_end":
            return self.bridge.episode_end(kwargs.get("obs"))
        assert func_name in ("reset", "update_obs", "get_action")
        if func_name == "update_obs":
            # Native websocket transport owns an independent decoded observation.
            # Keep that ownership when replacing only the transport with a local bridge.
            kwargs = copy.deepcopy(kwargs)
        return getattr(self.bridge, func_name)(**kwargs)


def deployed_loop():
    modules = [
        m
        for m in sys.modules.values()
        if m is not None and str(getattr(m, "__file__", "")).endswith("/policy/PyRUA_Lean/deploy.py")
    ]
    assert len(modules) == 1, "Cannot uniquely bind the actual staged native evaluation loop"
    return modules[0].eval_one_episode


def execute_agent(env, item, output):
    from pyrualean.hosts import xpolicylab_robodojo as host
    from pyrualean.hosts.xpolicylab_bridge import Bridge
    from replay_policy_v1 import execute

    bridge = Bridge(poll_s=0.2)
    outcome = {}
    case = read(item["case"])

    def policy():
        native = None
        try:
            bridge.first_obs(30)
            native = host._toolkit(
                bridge, host.Cell("arx_x5", env.task_id, 0, cuda_device=0), output, env_only=False, depth=False
            )
            decision = execute(native, host, case, item["response"], item["frames"], output)
            decision["simulator_state"] = read(output / "agent_state.json")
            host.make_backend(native).conclude()
            outcome.update(status="completed", mode="agent", decision=decision)
        except BaseException as exc:
            outcome.update(status="engineering_error", exception=repr(exc), traceback=traceback.format_exc())
            bridge.finish()
        finally:
            if native is not None:
                native.close()

    worker = threading.Thread(target=policy, name="resident-policy", daemon=True)
    worker.start()
    try:
        deployed_loop()(env, LocalModelClient(bridge))
    finally:
        if bridge.over is None:
            bridge.abandon()
        worker.join(timeout=60)
    assert not worker.is_alive(), "Prior policy thread must end before another restoration"
    save(output / "branch_result.json", outcome)
    assert outcome.get("status") == "completed", outcome


def run(env, root, snapshot, branch, warning):
    from pyrualean_forecast import offline_diagnostics as diagnostics, stage_log

    spec = read(os.environ["PYRUALEAN_REPLAY_RESIDENT_SPEC"])
    episode = validate(spec)
    assert episode == os.environ[snapshot.SOURCE]
    assert getattr(env, "_machine", None) is not None, "First qualification supports native new7 only"
    root = Path(root)
    observer = env._offline_diagnostics
    original_take = env.take_action_batch
    original_end = env.is_episode_end
    original_environment = dict(os.environ)
    action_probe = spec["schema"] == "pyrualean.action_resident_probe.v1"
    rows = []
    if action_probe:
        simulation = env.sim
        context = simulation.sim
        cold_origin = (simulation._sim_step_counter, simulation.common_step_counter,
                       context._number_of_steps, context._current_time)
    try:
        for item in spec["branches"]:
            started = time.time()
            out = root / item["name"]
            out.mkdir()
            case = read(item["case"])
            # Restore the unmodified diagnostics action wrapper, not a previous
            # branch's budget closure, before restoring native physics/logical state.
            env.take_action_batch = original_take
            env.is_episode_end = original_end
            os.environ.update(
                PYRUALEAN_DIAGNOSTIC_DIR=str(out / "offline_diagnostics"),
                PYRUALEAN_RESTORE_SNAPSHOT=str(Path(case["snapshot"]["path"]).parent),
                PYRUALEAN_BRANCH_SOURCE=episode,
                PYRUALEAN_BRANCH_PLAN=str(Path(case["directory"]) / "plan.npz"),
                PYRUALEAN_BRANCH_MODE=item["mode"],
                PYRUALEAN_REPLAY_OUTCOME_PROTOCOL=item["outcome"],
            )
            os.environ.pop("PYRUALEAN_BRANCH_STEPS", None)
            os.environ.pop("PYRUALEAN_REPLAY_FOLLOWUP_SERVICE", None)
            # Engineering probe consumes frozen single-round responses only.
            # Production continuation must bind its original service explicitly.
            if spec.get("allow_followup_requests", False):
                raise AssertionError("Live continuation requires its own resident qualification")
            os.environ.pop("PYRUALEAN_REPLAY_CONTINUATION", None)
            if action_probe:
                simulation._sim_step_counter, simulation.common_step_counter = cold_origin[:2]
                context._number_of_steps, context._current_time = cold_origin[2:]
                assert (simulation._sim_step_counter, simulation.common_step_counter,
                        context.current_time_step_index, context._current_time) == cold_origin
                if spec.get("retained_continuation"):
                    (out/"request").mkdir()
                    (out/"request/prepared_request.json").write_bytes(Path(item["initial_request"]).read_bytes())
                    (out/"local_closed_loop_protocol.json").write_bytes(Path(item["action_protocol"]).read_bytes())
                    os.environ.pop("PYRUALEAN_REPLAY_GROUPED_NO_NEW_REQUEST", None)
                else:
                    os.environ["PYRUALEAN_REPLAY_GROUPED_NO_NEW_REQUEST"] = "1"
                os.environ.update(
                    PYRUALEAN_REPLAY_LOCAL_CLOSED_LOOP_PROTOCOL=item["action_protocol"],
                    PYRUALEAN_REPLAY_BRANCH_FORECAST_PROTOCOL=item["routing"],
                    PYRUALEAN_REPLAY_BRANCH_CONDITION=item["condition"],
                    PYRUALEAN_REPLAY_FOLLOWUP_SERVICE=item["service"],
                )
            observer.__dict__.clear()
            diagnostics.Journal.__init__(observer, out / "offline_diagnostics")
            restore_started = time.time()
            ended = branch(env, out, warning)
            restored = time.time()
            observer.scene = diagnostics.SceneRecorderV2(observer.root / diagnostics.SCENE_FILE, env, observer)
            if hasattr(getattr(env, "reward_manager", None), "check_list") and stage_log.enabled():
                observer.stage = stage_log.StageLog(observer.root / stage_log.FILE, env, observer)
            if item["mode"] == "agent":
                assert ended is False
                execute_agent(env, item, out)
            else:
                assert ended is True and read(out / "branch_result.json")["status"] == "completed"
            rows.append(
                dict(
                    name=item["name"],
                    mode=item["mode"],
                    output=str(out),
                    started_unix=started,
                    restored_unix=restored,
                    ended_unix=time.time(),
                    restore_elapsed_s=restored - restore_started,
                    memory=memory(),
                    new_simulator_process=False,
                    policy_context_fresh=item["mode"] == "agent",
                )
            )
            save(root / "resident_progress.json", dict(pid=os.getpid(), branches=rows))
        save(
            root / "branch_result.json",
            dict(
                status="completed",
                mode="resident",
                branches=rows,
                independent_cold_A0_replaced=False,
                engineering_validation_only=True,
                newly_sampled_model_responses=0,
                scene_episode=episode,
            ),
        )
        return True
    finally:
        env.take_action_batch = original_take
        env.is_episode_end = original_end
        os.environ.clear()
        os.environ.update(original_environment)
