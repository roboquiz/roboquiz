"""Own one RoboDojo simulator and hand its single reset to the harness agent.

The launch, readiness and reset handoff are unchanged from the validated
native adapter. Episode length follows RoboDojo: the goal executor's episode
limit is the task's ``env.step_lim`` (``metadata["max_episode_steps"]``).
Future Pack controllers additionally obey the user-approved 1500-action cap;
the native environment and its reported outcome remain unchanged. Nothing
here retries physical actions or resets an episode twice.
"""

from __future__ import annotations

import os
import signal
import subprocess
import time
from pathlib import Path

from ..catalog import robodojo_eval_sim
from ..compat import load, project_root
from ..contracts import ROBODOJO_EVAL, InitialSnapshot
from ..geometry import verify_asset_files
from ..storage import read_json, write_new

DEFAULT_HARNESS = "configs/harness/goal-motion-v1.json"
PACK_TASK = "pack_mixed_objects_into_box_v1"
PACK_ACTION_STEP_LIMIT = 1500


class SimUnavailable(RuntimeError):
    """The simulator could not be started or used (an infrastructure error)."""

    def __init__(self, category, detail=""):
        super().__init__(f"{category}: {detail}" if detail else category)
        self.category = category


class PreparedRPC:
    """Return the host's cached reset once; later reset attempts are errors."""

    def __init__(self, client, metadata, reset, *, seed):
        self.client, self.metadata, self.reset_result, self.seed = (
            client,
            metadata,
            reset,
            seed,
        )
        self.adopted = False
        self.closed = False

    def request(self, op, **arguments):
        if self.closed:
            raise RuntimeError("Prepared RPC client is closed")
        if op == "metadata":
            return self.metadata
        if op == "reset":
            if self.adopted or arguments.get("seed") != self.seed:
                raise ValueError(
                    "Prepared scene may be adopted exactly once with the same layout"
                )
            if (
                arguments.get("source") != "gpt_eef"
                or arguments.get("policy_version") != "gpt_only"
            ):
                raise ValueError(
                    "Prepared scene only permits the fixed pure-VLM harness"
                )
            self.adopted = True
            return self.reset_result
        return self.client.request(op, **arguments)

    def close(self):
        if not self.closed:
            self.client.close()
            self.closed = True


def load_harness(path=DEFAULT_HARNESS) -> dict:
    value = read_json(Path(path) if Path(path).is_absolute() else project_root() / path)
    if value.get("schema") != "agentbench.harness.v1":
        raise ValueError("Unsupported harness configuration")
    return value


def control_goal_config(goal_control: dict, metadata: dict) -> dict:
    """Use the native limit, with the approved future Pack-only action cap."""
    from ..goal_tools import goal_config

    limit = metadata.get("max_episode_steps")
    if type(limit) is not int or limit <= 0:
        raise SimUnavailable("native_step_limit_missing")
    if metadata.get("task") == PACK_TASK:
        limit = min(limit, PACK_ACTION_STEP_LIMIT)
    command = min(goal_control.get("max_command_steps", 200), limit)
    return goal_config(
        dict(goal_control, native_control_step_limit=limit, max_command_steps=command)
    )


def gpu_check(gpu: int, listing: str, apps: str, *, allow_shared=False) -> dict:
    """Parse nvidia-smi output; refuse an occupied GPU unless explicitly shared."""
    uuids = {}
    for row in listing.splitlines():
        parts = [p.strip() for p in row.split(",")]
        if len(parts) >= 2 and parts[0].isdigit():
            uuids[int(parts[0])] = parts[1]
    if gpu not in uuids:
        raise SimUnavailable("gpu_missing", f"GPU {gpu} does not exist")
    pids = [
        row.split(",")[1].strip()
        for row in apps.splitlines()
        if "," in row and row.split(",")[0].strip() == uuids[gpu]
    ]
    if pids and not allow_shared:
        raise SimUnavailable("gpu_occupied", f"GPU {gpu} has processes {pids}")
    return dict(gpu=gpu, uuid=uuids[gpu], other_pids=pids, shared=bool(pids))


def read_gpu_tables() -> tuple[str, str]:
    """nvidia-smi index/uuid listing and the compute-app table."""
    try:
        listing = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        ).stdout
        apps = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid",
                "--format=csv,noheader",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        ).stdout
    except (OSError, subprocess.SubprocessError) as error:
        raise SimUnavailable("gpu_query_failed", type(error).__name__) from None
    return listing, apps


def wait_for_free_gpu(
    gpu: int,
    *,
    reader=read_gpu_tables,
    sleep=time.sleep,
    clock=time.monotonic,
    poll_seconds: float = 30,
    log=None,
) -> float:
    """Block until the GPU has no compute processes; return the seconds waited.

    Policy: when the card is busy, wait instead of switching cards
    or sharing it. Other errors (missing GPU, failed query) still raise.
    """
    started = clock()
    announced = False
    while True:
        listing, apps = reader()
        try:
            gpu_check(gpu, listing, apps)
        except SimUnavailable as error:
            if error.category != "gpu_occupied":
                raise
            if not announced and log is not None:
                log(f"    waiting: {error}")
                announced = True
            sleep(poll_seconds)
            continue
        waited = clock() - started
        if announced and log is not None:
            log(f"    GPU {gpu} free after {waited:.0f}s")
        return waited


def read_native_outcome(root: Path) -> dict:
    """Native evaluation outcome plus the last captured progress score."""
    root = Path(root)
    path = root / "sim/evaluation_outcome.json"
    outcome = read_json(path) if path.is_file() else {}
    steps = outcome.get("native_control_steps")
    trace = (
        root / "private/sim_trace" / f"step-{steps:06d}.json"
        if type(steps) is int
        else None
    )
    progress = None
    if trace is not None and trace.is_file():
        progress = read_json(trace).get("native_progress_score")
    if outcome.get("native_success") is True:
        progress = 1.0
    elif outcome.get("native_score") is not None:
        progress = outcome["native_score"]
    result = dict(
        native_outcome_present=bool(outcome),
        native_status=outcome.get("status"),
        native_complete=outcome.get("complete"),
        native_success=outcome.get("native_success"),
        native_score=outcome.get("native_score"),
        native_progress_score=progress,
        native_control_steps=steps,
        native_step_limit=outcome.get("native_step_limit"),
        native_reason=outcome.get("reason"),
    )
    case_path = root / "private/native_case.json"
    if case_path.is_file():
        case = read_json(case_path)
        if case.get("source") == "unibench_id24":
            partial = case["id24_record"]["scoring"]["kind"] == "native_partial"
            measured = read_json(trace).get("native_progress_score") if partial and trace is not None and trace.is_file() else None
            # Binary success is an execution outcome, never a fabricated native
            # subtask score. Preserve the raw final captured partial score even
            # when a native terminal result is available.
            result.update(native_score=measured, native_progress_score=measured,
                          native_process_score_available=partial,
                          execution_score_0_100=(100 * measured if measured is not None else None)
                          if partial else (100.0 if outcome.get("native_success") is True else 0.0))
    return result


class SimSession:
    def __init__(
        self,
        machine,
        *,
        gpu: int,
        port: int | None = None,
        allow_shared_gpu=False,
        harness=DEFAULT_HARNESS,
        runtime_purpose="policy",
        id24_execution_locks=None,
        id24_qualifications=None,
    ):
        self.machine = machine
        self.gpu = gpu
        self.port = port if port is not None else machine.sim_port + gpu
        self.allow_shared_gpu = allow_shared_gpu
        self.runtime_purpose = runtime_purpose
        self.id24_execution_locks = id24_execution_locks
        self.id24_qualifications = id24_qualifications
        self.harness = load_harness(harness)
        from ..runtime.goal_planner import validate_goal_planner_config

        self.goal_backend = validate_goal_planner_config(self.harness["goal_backend"])
        self.process = self.client = self.log = None
        self.case = self.reset = self.metadata = None

    # -- launch ------------------------------------------------------------
    def _check_gpu(self, root):
        listing, apps = read_gpu_tables()
        receipt = gpu_check(self.gpu, listing, apps, allow_shared=self.allow_shared_gpu)
        write_new(Path(root) / "private/gpu.json", receipt)

    def _environment(self, root, *, native_root=None):
        env = dict(os.environ)
        for key in list(env):
            if key.endswith(("API_KEY", "ACCESS_TOKEN")) or "PROXY" in key.upper():
                env.pop(key, None)
        repo = project_root()
        tmp = self.machine.tmp_root or Path(root) / "private/tmp"
        env.update(
            PYTHONPATH=os.pathsep.join(
                [
                    str(repo / "src"),
                    str(repo / "vendor/gpt_as_policy"),
                    str(native_root or self.machine.native_root),
                ]
            ),
            CUDA_VISIBLE_DEVICES=str(self.gpu),
            PYTHONUNBUFFERED="1",
            PYTHONDONTWRITEBYTECODE="1",
            TMPDIR=str(tmp),
            AB_EPISODE_ROOT=str(Path(root).resolve()),
        )
        if self.machine.hf_home:
            env["HF_HOME"] = str(self.machine.hf_home)
        if self.machine.cache_root:
            env["XDG_CACHE_HOME"] = str(self.machine.cache_root)
        Path(tmp).mkdir(parents=True, exist_ok=True)
        return env

    def initialize(self, case, root) -> InitialSnapshot:
        self.case = case
        root = Path(root)
        id24 = case.source == "unibench_id24"
        native_root, sim_python = self.machine.native_root, self.machine.sim_python
        if id24:
            from ..runtime.id24_backend import prepare_launch

            prepared = prepare_launch(
                case, root, purpose=self.runtime_purpose,
                locks=self.id24_execution_locks, qualifications=self.id24_qualifications,
            )
            native_root = prepared["native_root"]
        elif self.runtime_purpose != "policy":
            raise SimUnavailable("qualification_requires_id24_case")
        load("hybrid_rollout.robodojo.robodojo_server.gpt_only_client")
        rpc = load("hybrid_rollout.robodojo.robodojo_server.protocol").RPCClient
        from ..runtime.task_dependencies import resolve_task_dependencies

        if not id24:
            write_new(
                root / "private/native_task_dependency_preflight.json",
                resolve_task_dependencies(case),
            )
            from ..geometry import load_asset_geometry

            assets = load_asset_geometry(self.machine.asset_geometry)
            checked = verify_asset_files(
                read_json(case.layout_path), assets, self.machine.native_root
            )
            write_new(root / "private/runtime_assets.json", dict(assets=checked))
        self._check_gpu(root)
        case_file = root / "private/native_case.json"
        write_new(
            case_file,
            prepared["native_case"] if id24 else dict(
                task_name=case.task_name,
                layout_id=case.layout_id,
                source_episode_id=case.source_episode_id,
                scene_seed=case.scene_seed,
                directory=str(case.directory),
                manifest_sha256=case.manifest_sha256,
                layout_sha256=case.layout_sha256,
                source=case.source,
                native_seed=case.native_seed,
                eval_seed=case.eval_seed,
                layout_path=str(case.layout_path),
                **(
                    dict(sim_runtime=robodojo_eval_sim(case.task_name))
                    if case.source == ROBODOJO_EVAL
                    else {}
                ),
            ),
        )
        backend_path = root / "private/native_goal_backend.json"
        write_new(backend_path, self.goal_backend)
        repo = project_root()
        command = [
            "bash",
            str(repo / "scripts/sim_runtime.sh"),
            str(repo),
            str(native_root),
            str(sim_python),
            str(self.gpu),
            "-m",
            "agentbench.runtime.server",
            "--case",
            str(case_file),
            "--native-root",
            str(native_root),
            "--episode-root",
            str(root),
            "--port",
            str(self.port),
            "--goal-backend-config",
            str(backend_path),
        ]
        if self.machine.urdf_version:
            command.extend(["--urdf-version", self.machine.urdf_version])
        workspace = root / "private/native_workspace"
        workspace.mkdir()
        self.log = (root / "simulator.log").open("xb")
        self.process = subprocess.Popen(
            command,
            env=self._environment(root, native_root=native_root),
            cwd=workspace,
            stdout=self.log,
            stderr=self.log,
            start_new_session=True,
        )
        write_new(
            root / "private/simulator_process.json",
            dict(
                pid=self.process.pid,
                gpu=self.gpu,
                interpreter=str(sim_python),
                native_root=str(native_root),
                rpc_port=self.port,
                owned=True,
            ),
        )
        deadline = time.monotonic() + self.machine.startup_timeout_seconds
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise SimUnavailable(
                    "simulator_exited_before_ready", "see simulator.log"
                )
            # Read the owned readiness log; never probe the single-client RPC listener.
            if b'"event": "ready"' in (root / "simulator.log").read_bytes():
                break
            time.sleep(0.2)
        else:
            raise SimUnavailable("simulator_startup_timeout")
        from ..goal_rpc import GoalDeadlineRPC

        self.client = GoalDeadlineRPC(
            rpc("127.0.0.1", self.port, timeout=600), self.goal_backend
        )
        self.metadata = self.client.request("metadata")
        try:
            self.reset = self.client.request(
                "reset",
                seed=case.reset_seed,
                source="gpt_eef",
                policy_version="gpt_only",
            )
        except Exception:
            self._raise_process_capture_fault(root)
            raise
        capture = read_json(root / "private/runtime_initial_capture.json")
        return InitialSnapshot(
            capture["episode_id"],
            case.task_name,
            case.layout_id,
            root / "public",
            capture["public"],
            capture["private"],
            capture["provenance"],
        )

    def heartbeat(self):
        if self.client:
            self.client.request("metadata")

    def _raise_process_capture_fault(self, root):
        path = Path(root) / "private/process_capture_fault.json"
        if path.is_file():
            receipt = read_json(path)
            if receipt.get("category") == "process_capture_incomplete":
                from ..runtime.process_capture import ProcessCaptureInvalid

                raise ProcessCaptureInvalid(
                    "Native process evidence capture failed"
                ) from None

    # -- control -----------------------------------------------------------
    def goal_config(self) -> dict:
        return control_goal_config(self.harness["goal_control"], self.metadata)

    def run_control(self, snapshot, root, make_agent) -> dict:
        """Run the agent on the prepared reset; ``make_agent(output, goal)`` is a CM."""
        if self.runtime_purpose != "policy":
            raise SimUnavailable("qualification_session_cannot_run_model_control")
        from ..goal_tools import goal_tools_class

        tools = load("hybrid_rollout.robodojo.robodojo_server.gpt_only_client")
        root = Path(root)
        output = root / "controller"
        output.mkdir()
        goal = self.goal_config()
        write_new(output / "goal_config.json", goal)
        action_policy = {}
        if self.metadata.get("task") == PACK_TASK:
            action_policy = dict(
                user_action_step_limit=PACK_ACTION_STEP_LIMIT,
                native_original_step_limit=self.metadata["max_episode_steps"],
                effective_action_step_limit=goal["native_control_step_limit"],
            )
            write_new(
                output / "user_action_step_limit.json",
                dict(
                    schema="agentbench.user-action-step-limit.v1",
                    task=PACK_TASK,
                    **action_policy,
                    applied_before_control=True,
                    counts_as_episode_failure_on_exhaustion=True,
                    native_task_failure_asserted=False,
                    physical_reset_added=False,
                ),
            )
        prepared = PreparedRPC(
            self.client, self.metadata, self.reset, seed=self.case.reset_seed
        )
        end_reason = agent_summary = None
        try:
            with make_agent(output, goal) as agent:
                rollout = goal_tools_class(tools.GPTOnlyTools, goal)(
                    output,
                    self.case.task_name,
                    sim_port=self.port,
                    seed=self.case.reset_seed,
                    max_decisions=0,
                    prompt_sha256=agent.prompt_sha256,
                    rpc_factory=lambda *args, **kwargs: prepared,
                    host_managed_output_dir=True,
                )
                primary = None
                try:
                    end_reason = agent.run(rollout)
                except BaseException as error:
                    primary = error
                    raise
                finally:
                    agent_summary = agent.summary()
                    self._cleanup_controller(prepared, rollout, root, agent, primary)
        except Exception:
            self._raise_process_capture_fault(root)
            raise
        outcome = read_native_outcome(root)
        budget_path = output / "goal_native_budget.json"
        if (
            action_policy.get("effective_action_step_limit") == PACK_ACTION_STEP_LIMIT
            and outcome.get("native_success") is not True
            and outcome.get("native_complete") is False
            and budget_path.is_file()
        ):
            budget = read_json(budget_path)
            steps = outcome.get("native_control_steps")
            if (
                budget.get("reason") == "native_control_budget"
                and budget.get("natural_terminal") is False
                and type(steps) is int
                and steps >= PACK_ACTION_STEP_LIMIT
                and budget.get("acknowledged_native_control_steps") == steps
            ):
                end_reason = "action_budget"
        return dict(
            end_reason=end_reason,
            agent=agent_summary,
            goal_config=goal,
            **action_policy,
            **outcome,
        )

    def _cleanup_controller(self, prepared, rollout, root, agent, primary):
        """Disconnect even if the model never adopted the cached reset."""
        errors, operations = [], []
        for operation, close in (
            ("statistics", agent.persist_rejection_statistics),
            ("tools", rollout.close),
            ("transport", prepared.close),
        ):
            try:
                close()
                operations.append(dict(operation=operation, status="closed"))
            except BaseException as error:
                errors.append((operation, error))
                operations.append(dict(operation=operation, status="failed"))
        if prepared.closed and self.client is prepared.client:
            self.client = None
        write_new(
            Path(root) / "private/controller_cleanup.json",
            dict(
                schema="agentbench.controller-cleanup.v1",
                prepared_reset_adopted=prepared.adopted,
                transport_closed=prepared.closed,
                original_exception_type=type(primary).__name__ if primary else None,
                operations=operations,
                cleanup_errors=[
                    dict(operation=o, exception_type=type(e).__name__)
                    for o, e in errors
                ],
                physical_steps_added=0,
            ),
        )
        if errors and primary is None:
            raise errors[0][1]

    # -- evidence and teardown ----------------------------------------------
    def verify_recording(self, root):
        from ..recording import verify_native_recording

        return verify_native_recording(root)

    def validate_process_capture(self, snapshot, root):
        from ..process_evidence import verify_initial_process_capture

        return verify_initial_process_capture(root, snapshot.episode_id)

    def verify_process_capture(self, root):
        from ..process_evidence import verify_process_evidence

        return verify_process_evidence(root)

    def close(self):
        errors = []
        if self.client:
            try:
                self.client.close()
                self.client = None
            except BaseException as error:
                errors.append(error)
        try:
            if self.process and self.process.poll() is None:
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    for sig, wait in (
                        (signal.SIGINT, 30),
                        (signal.SIGTERM, 10),
                        (signal.SIGKILL, 10),
                    ):
                        os.killpg(self.process.pid, sig)
                        try:
                            self.process.wait(timeout=wait)
                            break
                        except subprocess.TimeoutExpired:
                            continue
        except BaseException as error:
            errors.append(error)
        if self.log:
            try:
                self.log.close()
                self.log = None
            except BaseException as error:
                errors.append(error)
        if errors:
            raise errors[0]
