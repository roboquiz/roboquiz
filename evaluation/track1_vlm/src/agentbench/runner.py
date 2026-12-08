"""Run a batch of episodes for one run config, with resume and infra reruns.

Each layout keeps numbered attempts under ``episodes/<task>/<layout>/``. A
layout whose latest attempt is ``success`` or ``failure`` is done. An
``infra_error`` attempt is skipped unless ``--rerun-infra`` is given, which
starts the next attempt and keeps the old one. An attempt without a result
(an interrupted process) is rerun automatically. One ``infra_error`` never
stops the batch.
"""

from __future__ import annotations

from dataclasses import replace
import fcntl
import stat
import subprocess
import time
from pathlib import Path

from .catalog import is_robodojo_eval_id, load_cases, robodojo_eval_case
from .compat import project_root
from .config import ConfigError, RunConfig, api_key_for, fallback_key_for
from .episode import load_result, run_episode
from .models import make_client
from .storage import read_json, utc, write_new


class RunLocked(RuntimeError):
    pass


def _check_scheduling_handoff(run_dir: Path) -> None:
    """Block new batches during a handoff; running batches check only on entry."""
    marker = Path(run_dir) / "SCHEDULING_HANDOFF.json"
    try:
        mode = marker.lstat().st_mode
    except FileNotFoundError:
        return
    except OSError:
        raise ConfigError("Invalid scheduling handoff marker") from None
    if not stat.S_ISREG(mode):
        raise ConfigError("Invalid scheduling handoff marker")
    try:
        value = read_json(marker)
    except (OSError, ValueError):
        raise ConfigError("Invalid scheduling handoff marker") from None
    state = value.get("state") if isinstance(value, dict) else None
    if not isinstance(state, str) or state not in {
        "armed", "boundary_locked", "needs_attention", "complete"
    }:
        raise ConfigError("Invalid scheduling handoff marker")
    if state != "complete":
        raise RunLocked("scheduling handoff pending; use its controller")


def source_identity(root: Path | None = None) -> dict:
    root = root or project_root()

    def git(*args):
        try:
            return subprocess.run(
                ["git", "-C", str(root), *args],
                capture_output=True,
                text=True,
                check=True,
                timeout=30,
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    status = git("status", "--porcelain", "--", "src", "configs", "scripts", "vendor")
    return dict(
        commit=git("rev-parse", "HEAD"),
        dirty=bool(status) if status is not None else None,
    )


def resolve_cases(
    config: RunConfig, loader=load_cases, eval_loader=robodojo_eval_case
) -> list:
    if config.scene_set and config.scene_set.get("schema") == "agentbench.id24.scenes.v1":
        from .id24.manifest import case_key, resolve_cases as resolve_id24, validate_manifest
        from .scenes import check_cases

        # Read-only integrity checks precede credential/client/GPU activity.
        validate_manifest(config.scene_set, verify_files=True,
                          case_ids={case_key(config.scene_set["name"], task, layout)
                                    for task, layout in config.cases})
        available = {(c.task_name, c.layout_id): c for c in resolve_id24(config.scene_set)}
        try:
            resolved = [available[pair] for pair in config.cases]
        except KeyError as error:
            raise ConfigError(f"Case outside the ID24 release: {error.args[0]}") from None
        check_cases(config.scene_set, resolved)
        return resolved
    cases = {}
    if any(not is_robodojo_eval_id(layout) for _, layout in config.cases):
        cases.update(
            {
                (case.task_name, case.layout_id): case
                for case in loader(config.machine.dataset_root, config.machine.selection)
            }
        )
    for task, layout in config.cases:
        if is_robodojo_eval_id(layout):
            try:
                cases[(task, layout)] = eval_loader(
                    config.machine.native_root, task, layout
                )
            except ValueError as error:
                raise ConfigError(str(error)) from None
    missing = [f"{t}/{l}" for t, l in config.cases if (t, l) not in cases]
    if missing:
        raise ConfigError("Not in the benchmark selection: " + ", ".join(missing))
    resolved = [cases[key] for key in config.cases]
    if config.scene_set is not None:
        from .scenes import SceneSetError, check_cases

        try:
            check_cases(config.scene_set, resolved)
        except SceneSetError as error:
            raise ConfigError(str(error)) from None
    return resolved


def layout_state(layout_dir: Path) -> tuple[int, dict | None, bool]:
    """Return (attempt count, latest result, latest attempt interrupted)."""
    attempts = sorted(layout_dir.glob("attempt_*")) if layout_dir.is_dir() else []
    if not attempts:
        return 0, None, False
    latest = load_result(attempts[-1])
    return len(attempts), latest, latest is None



def _without_gpu(public: dict) -> dict:
    return {key: value for key, value in public.items() if key != "gpu"}

def run_batch(
    config: RunConfig,
    *,
    rerun_infra=False,
    only=None,
    share_gpu=False,
    env=None,
    sim_factory=None,
    client=None,
    log=None,
    case_loader=load_cases,
    oracle_factory=None,
) -> dict:
    log = log or (lambda *parts: print(*parts, flush=True))
    if config.scene_set and config.scene_set.get("schema") == "agentbench.id24.scenes.v1":
        # Admission precedes output creation, credentials and client creation.
        # The same source-bound check runs again in the owned native process.
        from .runtime.id24_backend import runtime_admission, launch_description
        from .id24.manifest import resolve_cases as resolve_id24
        from .id24.planning import make_plan
        from .id24.asset_geometry import verify_case_assets
        try:
            available = {(c.task_name, c.layout_id): c for c in resolve_id24(config.scene_set)}
            selected = [available[(task, layout)] for task, layout in config.cases]
            if only:
                selected = [c for c in selected if f"{c.task_name}/{c.layout_id}" in set(only)]
            from .id24.manifest import RELEASE as ID24_RELEASE
            # Budget-retention plans are ID24-only: OOD24 has no historical cases.
            id_release = config.scene_set.get("name") == ID24_RELEASE
            history = read_json(project_root() / "src/agentbench/data/id24.legacy.v1.json")
            for candidate, model in (history["candidate_models"].items() if id_release else ()):
                if model == config.model.public():
                    plan = make_plan(config.scene_set, candidate=candidate, legacy=history)
                    retained = {r["case_id"] for r in plan["cases"] if r["action"] == "retain_legacy"}
                    if any(c.id24_record["case_id"] in retained for c in selected):
                        raise ValueError("ID24 budget policy forbids re-running retained historical cases")
            from .id24.reuse import PATH as REUSE_PATH, candidate_for, load_reuse, reused_case_ids
            if id_release and REUSE_PATH.is_file():
                reuse = load_reuse()
                reuser = candidate_for(reuse, config.model.public())
                if reuser is not None:
                    reused = reused_case_ids(config.scene_set, reuse, reuser)
                    if any(c.id24_record["case_id"] in reused for c in selected):
                        raise ValueError("ID24 budget policy forbids re-running reused finished cases")
            for case in selected:
                verify_case_assets(case.id24_record)
                runtime = runtime_admission(case.id24_record)
                launch_description(case.id24_record, runtime)
        except (ValueError, OSError, KeyError) as error:
            raise ConfigError("ID24 requires the source-bound backend: " + str(error)) from error
    run_dir = Path(config.machine.output_root) / config.name
    run_dir.mkdir(parents=True, exist_ok=True)
    _check_scheduling_handoff(run_dir)
    lock = (run_dir / ".lock").open("a")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RunLocked(f"{run_dir} is already being run by another process") from None
    try:
        public = config.public()
        run_file = run_dir / "run.json"
        if run_file.exists():
            # The GPU is scheduling, not part of the experiment (each episode
            # records its card in private/gpu.json), so a run may resume on
            # another card; every other field must match exactly.
            if _without_gpu(read_json(run_file)["config"]) != _without_gpu(public):
                raise ConfigError(
                    f"{run_file} was created with a different config; use a new run name"
                )
        else:
            write_new(
                run_file,
                dict(
                    schema="agentbench.run.v1",
                    created_utc=utc(),
                    config=public,
                    source=source_identity(),
                ),
            )
        # Validate file bytes for the actual requested scope; all120 identities
        # still receive structural validation. Unselected missing data cannot
        # invalidate a valid continuation, and selected bytes remain mandatory.
        resolution_config = (replace(config, cases=tuple(
            c for c in config.cases if f"{c[0]}/{c[1]}" in set(only))) if only else config)
        cases = resolve_cases(resolution_config, case_loader)
        if only:
            wanted = set(only)
            cases = [c for c in cases if f"{c.task_name}/{c.layout_id}" in wanted]
        api_key = api_key_for(config.model, env)
        fallback_key = fallback_key_for(config.model, env)
        # Real simulator runs wait for a busy card before each episode instead
        # of recording sim:gpu_occupied (user rule: wait, never switch or share).
        # An explicit runtime scheduling override keeps immutable experiment
        # snapshots intact when the user authorizes sharing an existing run.
        shared = config.allow_shared_gpu or share_gpu
        wait_for_gpu = sim_factory is None and not shared
        if sim_factory is None:
            from .sim import SimSession

            if config.scene_set and config.scene_set.get("name") == "unibench-rec24-v1":
                # Failure recovery: replay the recorded failure, then hand over.
                from .id24.rec24 import rec_sim_session_class

                SimSession = rec_sim_session_class()

            def sim_factory():
                return SimSession(
                    config.machine,
                    gpu=config.gpu,
                    allow_shared_gpu=shared,
                )

        counts = dict(ran=0, skipped_done=0, skipped_infra=0)
        statuses: dict[str, int] = {}
        for index, case in enumerate(cases, 1):
            key = f"{case.task_name}/{case.layout_id}"
            layout_dir = run_dir / "episodes" / case.task_name / str(case.layout_id)
            attempts, latest, interrupted = layout_state(layout_dir)
            if latest is not None and latest["status"] in ("success", "failure"):
                counts["skipped_done"] += 1
                continue
            if (
                latest is not None
                and latest["status"] == "infra_error"
                and not rerun_infra
            ):
                counts["skipped_infra"] += 1
                log(
                    f"[{index}/{len(cases)}] {key}: infra_error kept (use --rerun-infra)"
                )
                continue
            attempt = layout_dir / f"attempt_{attempts + 1:02d}"
            log(
                f"[{index}/{len(cases)}] {key}: {attempt.name}"
                + (" (previous attempt interrupted)" if interrupted else "")
            )
            if wait_for_gpu and config.model.provider == "codex-app-server":
                from .models.codex_app_server import wait_for_episode_headroom

                wait_for_episode_headroom(config.model, log=log)
            if wait_for_gpu:
                from .sim.session import wait_for_free_gpu

                wait_for_free_gpu(config.gpu, log=log)
            started = time.monotonic()
            selected_oracle_factory = oracle_factory
            if selected_oracle_factory is None and case.source == "unibench_id24":
                from .id24.oracle import ID24SnapshotOracle
                selected_oracle_factory = lambda: ID24SnapshotOracle(
                    config.scene_set, config.machine.asset_geometry,
                    automatic=True)
            result = run_episode(
                case,
                attempt,
                sim=sim_factory(),
                # A fresh client per episode: scripted clients are stateful.
                client=client or make_client(config.model, api_key, **(
                    dict(fallback_api_key=fallback_key) if fallback_key else {})),
                profile=config.model,
                budgets=config.budgets,
                reference_root=config.machine.reference_root,
                secrets=(api_key,) if api_key else (),
                oracle_factory=selected_oracle_factory,
                overlay=config.harness_overlay,
                variant=config.harness_variant,
                initial_vqa=config.initial_vqa,
            )
            counts["ran"] += 1
            statuses[result["status"]] = statuses.get(result["status"], 0) + 1
            log(
                f"    -> {result['status']} ({result['end_reason']}), "
                f"{time.monotonic() - started:.0f}s"
            )
        from .report import write_summary

        summary = write_summary(run_dir)
        return dict(run_dir=str(run_dir), **counts, statuses=statuses, summary=summary)
    finally:
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()
