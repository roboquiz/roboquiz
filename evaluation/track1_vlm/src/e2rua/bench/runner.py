"""Generic runner: any model from its config, the suite's missing cases, GPU lanes. No per-model code.

``e2rua bench run --model SLUG --gpus 0,1 --lanes-per-gpu 3`` syncs the store, queues every suite case the model has
no result for (optionally only some settings), and starts one worker process per lane. A lane:

  * waits while ``models/<slug>/STOP`` (or ``STOP.laneNN``) exists -> it exits between episodes;
  * waits until its GPU has ``min_free_mib`` free (simulator + renderer need ~7-8 GB);
  * waits while a provider cooldown is active (set after a model_unavailable end, shared by all lanes);
  * claims one case (atomic rename pending -> running) and runs the engine exactly as every published run did:
    ``python -B -m agentbench run --config <lane config> --only <task>/<layout> --rerun-infra``
    (optionally behind a site-specific command wrapper, ``command_wrappers`` in the machine file);
  * requeues an infra_error up to ``max_infra_retries`` times, then leaves it for review;
  * re-syncs the model's store entry so the result appears under models/<slug>/cases/... at once.

Each lane has one engine config per phase (id / ood / rec) listing every suite and fallback layout of that phase, so
its run directory (models/<slug>/runs/<slug>-<phase>-LNN) is stable across cases and restarts.
"""

from __future__ import annotations

import fcntl
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

from agentbench.datapaths import ENV as DATA_ENV, contract, data_root

from . import catalog, store, suite as suite_mod
from .paths import REPO, SCENES, STORE, machine, read_json, write_json

GEOMETRY = {"id": "id24", "ood": "ood24", "rec": "rec24"}
GPU_START_HOLD = 240             # seconds a lane holds its GPU's start lock while its simulator allocates memory
PROVIDER_COOLDOWN = 300          # seconds all lanes wait after an episode ended with model_unavailable
ORDER = ("ID", "REC", "V", "S", "B")
# machine-file keys the engine needs; the bench fills placeholders for the ones the suite never reads
ENGINE_MACHINE_KEYS = ("native_root", "sim_python", "dataset_root", "reference_root", "selection", "urdf_version",
                       "startup_timeout_seconds", "hf_home", "cache_root", "tmp_root")


def python() -> str:
    """The simulator-client interpreter that runs the engine (``sim_python`` of the machine file)."""
    value = os.environ.get("E2RUA_PYTHON") or machine().get("sim_python")
    if not value:
        raise SystemExit("no sim_python: create configs/machine.json from configs/machine.example.json "
                         "(or set E2RUA_MACHINE / E2RUA_PYTHON)")
    return str(value)


def engine_machine() -> dict:
    value = {k: v for k, v in machine().items() if k in ENGINE_MACHINE_KEYS and v is not None}
    # RoboQuiz: the cases run on the checkout's simulator/ (agentbench.datapaths.simulator_root)
    from agentbench.datapaths import simulator_root
    value.setdefault("native_root", str(simulator_root()))
    missing = [k for k in ("native_root", "sim_python") if not value.get(k)]
    if missing:
        raise SystemExit(f"machine file lacks {', '.join(missing)} (see configs/machine.example.json)")
    unused = str(STORE / ".unused")      # read only for pre-suite scene formats, never for the RoboQuiz suite
    for key in ("dataset_root", "reference_root", "selection"):
        value.setdefault(key, unused)
    return value


def wrapper_for(phase, task) -> list[str]:
    """Optional site-specific prefix command for one phase/task (``command_wrappers`` in the machine file)."""
    wrappers = machine().get("command_wrappers") or {}
    argv = wrappers.get(f"{phase}/{task}") or wrappers.get(f"{phase}/*") or []
    return [str(REPO / a) if a.startswith(("scripts/", "./")) else a for a in argv]


def model_root(slug) -> Path:
    return STORE / "models" / slug


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# -- plan ------------------------------------------------------------------------------------------------------
def plan(slug, settings=ORDER, include_fallback=False, only=None, limit=None) -> dict:
    """The model's missing suite cases; ``only`` keeps cases named ``task``, ``task/slot`` (e.g. a smoke test of
    ``cover_blocks/ID1``) or by case id, ``limit`` keeps the first N."""
    model = catalog.load(slug)
    store.sync(slugs=[slug])
    todo = [r for r in store.missing_cases(slug, include_fallback=include_fallback) if r["setting"] in settings]
    if only:
        wanted = set(only)
        todo = [r for r in todo if r["task"] in wanted or f"{r['task']}/{r['slot']}" in wanted or r["case_id"] in wanted]
    # missing cases first, reruns of already-covered cases after them
    todo.sort(key=lambda r: (bool(r.get("rerun_pending")), ORDER.index(r["setting"]), r["task"], r["layout_id"]))
    if limit is not None:
        todo = todo[:limit]
    return dict(model=model, settings=list(settings), cases=todo, counts=dict(Counter(r["setting"] for r in todo)))


def plan_text(p) -> str:
    m = p["model"]
    lines = [f"{m['display']} ({m['slug']}): {len(p['cases'])} cases to run " + json.dumps(p["counts"]),
             f"  profile {m['profile'].get('name')} via {m['profile'].get('provider')} "
             f"{m['profile'].get('base_url') or ''} effort={m['profile'].get('reasoning_effort')}"]
    problems = catalog.check_secrets(m)
    lines += [f"  ! {x}" for x in problems]
    return "\n".join(lines)


# -- lane files ------------------------------------------------------------------------------------------------
def phase_tasks(phase) -> dict:
    """task -> every suite and fallback layout of this phase (fixed lane config; --only picks the case)."""
    tasks = {}
    for case in suite_mod.load()["cases"]:
        if suite_mod.PHASE[case["setting"]] != phase:
            continue
        layouts = tasks.setdefault(case["task"], set())
        layouts.add(case["layout_id"])
        layouts.update(case.get("fallback_layouts") or [])
    return {t: sorted(v) for t, v in sorted(tasks.items())}


def lane_files(model, lane, gpu, phase, settings) -> Path:
    folder = model_root(model["slug"]) / "lanes" / f"lane{lane:02d}"
    folder.mkdir(parents=True, exist_ok=True)
    profile_path = folder / "model.json"
    write_json(profile_path, catalog.engine_profile(model, lane))
    lane_machine = engine_machine()
    lane_machine.update(output_root=str(model_root(model["slug"]) / "runs"),
                        sim_port=int(settings["port_base"]) + 20 * lane,
                        asset_geometry=str(contract(f"{GEOMETRY[phase]}.asset-geometry.v1.json")))
    machine_path = folder / f"machine-{phase}.json"
    write_json(machine_path, lane_machine)
    release = {"id": "unibench-id24-v1", "ood": "unibench-ood24-v1", "rec": "unibench-rec24-v1"}[phase]
    config = dict(name=f"{model['slug']}-{phase}-L{lane:02d}", model=str(profile_path), machine=str(machine_path),
                  scenes=str(SCENES[release]), tasks=phase_tasks(phase), gpu=gpu, allow_shared_gpu=True,
                  budgets=suite_mod.load()["budgets"])
    config_path = folder / f"config-{phase}.json"
    write_json(config_path, config)
    return config_path


# -- start / status / stop -------------------------------------------------------------------------------------
def start(p, *, gpus, lanes_per_gpu=3, max_lanes=None, min_free_mib=8192, max_infra_retries=3, port_base=None):
    model = p["model"]
    root = model_root(model["slug"])
    problems = catalog.check_secrets(model)
    if problems:
        raise SystemExit("not started: " + "; ".join(problems))
    try:
        suite_mod.load(verify=True)
    except (OSError, ValueError) as error:
        raise SystemExit(f"not started: {error}") from None
    for sub in ("queue/pending", "queue/running", "queue/done", "queue/held", "lanes"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    queued = {read_json(j)["case_id"] for sub in ("pending", "running") for j in (root / "queue" / sub).glob("*.json")}
    added = 0
    for n, case in enumerate(p["cases"]):
        if case["case_id"] in queued:
            continue
        job = dict(case_id=case["case_id"], setting=case["setting"], task=case["task"], slot=case["slot"],
                   layout_id=case["layout_id"], phase=suite_mod.PHASE[case["setting"]], tries=0, queued_utc=now())
        write_json(root / "queue/pending" / f"{n:03d}-{case['setting']}-{case['task']}-{case['layout_id']}.json", job)
        added += 1
    count = min(len(gpus) * lanes_per_gpu, max_lanes or model.get("max_lanes") or 99)
    lanes = [dict(lane=i, gpu=gpus[i % len(gpus)]) for i in range(count)]
    port_base = int(port_base or machine().get("port_base") or 56000)
    engine_machine()                      # fail early on an incomplete machine file
    write_json(root / "lanes/settings.json", dict(lanes=lanes, min_free_mib=min_free_mib, port_base=port_base,
                                                   max_infra_retries=max_infra_retries, started_utc=now()))
    (root / "STOP").unlink(missing_ok=True)
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"))
    for spec in lanes:
        pid_file = root / "lanes" / f"lane{spec['lane']:02d}.pid"
        if pid_file.is_file() and _alive(int(pid_file.read_text())):
            continue
        out = open(root / "lanes" / f"lane{spec['lane']:02d}.out", "a")
        proc = subprocess.Popen([python(), "-B", "-m", "e2rua.bench", "lane", "--model", model["slug"],
                                 "--lane", str(spec["lane"]), "--gpu", str(spec["gpu"])], cwd=REPO, env=env,
                                stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        pid_file.write_text(str(proc.pid))
        time.sleep(60 if spec is not lanes[-1] else 0)  # stagger simulator start-up (six at once timed out)
    print(f"queued {added} new cases; {count} lanes on GPUs {sorted(set(gpus))}")


def _alive(pid) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:   # a lane that exited under a still-running ``bench run --wait`` stays a zombie until reaped
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return True


def lanes(slug, stop=False) -> str:
    root = model_root(slug)
    if stop:
        (root / "STOP").touch()
        return f"STOP written: lanes of {slug} finish their current episode and exit"
    q = {sub: len(list((root / "queue" / sub).glob("*.json"))) for sub in ("pending", "running", "done", "held")}
    lines = [f"{slug}: queue {q}"]
    for pid_file in sorted((root / "lanes").glob("lane*.pid")):
        log = pid_file.with_suffix(".log")
        tail = log.read_text().splitlines()[-1] if log.is_file() and log.stat().st_size else ""
        lines.append(f"  {pid_file.stem} {'alive' if _alive(int(pid_file.read_text())) else 'stopped'}  {tail}")
    return "\n".join(lines)


def wait(slug, interval=60) -> dict:
    """Block until every lane of the model has exited; print the queue whenever it changes."""
    root, last = model_root(slug), None
    while True:
        q = {sub: len(list((root / "queue" / sub).glob("*.json"))) for sub in ("pending", "running", "done", "held")}
        alive = [p for p in sorted((root / "lanes").glob("lane*.pid")) if _alive(int(p.read_text()))]
        if (q, len(alive)) != last:
            print(f"{now()} {slug}: queue {q}, {len(alive)} lanes alive", flush=True)
            last = (q, len(alive))
        if not alive:
            return q
        time.sleep(interval)


# -- lane worker -----------------------------------------------------------------------------------------------
def _log(root, lane, text):
    with open(root / "lanes" / f"lane{lane:02d}.log", "a") as handle:
        handle.write(f"{now()} {text}\n")


def free_mib(gpu):
    try:
        out = subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        return int(out.splitlines()[0])
    except Exception:
        return None


def claim(root, lane):
    for path in sorted((root / "queue/pending").glob("*.json")):
        target = root / "queue/running" / f"{path.stem}.lane{lane:02d}.json"
        try:
            os.rename(path, target)
            return target
        except FileNotFoundError:
            continue
    return None


def latest_attempt(run_dir, task, layout):
    attempts = sorted(Path(run_dir).glob(f"episodes/{task}/{layout}/attempt_*"))
    if not attempts:
        return None, {}
    return attempts[-1], read_json(attempts[-1] / "result.json", {}) or {}


def lane_main(slug, lane, gpu) -> int:
    model = catalog.load(slug)
    root = model_root(slug)
    settings = read_json(root / "lanes/settings.json")
    env = {**os.environ, **catalog.secret_env(model), "PYTHONPATH": str(REPO / "src"), DATA_ENV: str(data_root())}
    # directory holding XPolicyLab/ for the simulator (sim_runtime.sh): the RoboDojo checkout unless overridden
    runtime_root = machine().get("runtime_root") or machine().get("native_root")
    if runtime_root:
        env["E2RUA_RUNTIME_ROOT"] = str(runtime_root)
    if model.get("secrets_env"):        # the engine reads keys from this file (never from the environment)
        env["E2RUA_PROVIDERS_ENV"] = str(model["secrets_env"])
    _log(root, lane, f"lane start gpu={gpu} pid={os.getpid()}")
    stopping = []
    signal.signal(signal.SIGTERM, lambda *_: stopping.append(True))
    waiting = None
    while not stopping:
        if (root / "STOP").exists() or (root / f"STOP.lane{lane:02d}").exists():
            _log(root, lane, "stop file present; lane exits")
            return 0
        cooldown = read_json(root / "lanes/cooldown.json", {}) or {}
        gpu_lock = None
        if cooldown.get("until", 0) > time.time():
            reason = f"provider cooldown until {time.strftime('%H:%M:%SZ', time.gmtime(cooldown['until']))}"
        else:
            # One episode start per GPU at a time (every unibench lane on this host): the free-memory check and the
            # simulator's allocation happen under the lock, so two lanes never both see the same free memory.
            gpu_lock = open(Path(tempfile.gettempdir()) / f"e2rua-gpu{gpu}.start.lock", "a")
            fcntl.flock(gpu_lock, fcntl.LOCK_EX)
            free = free_mib(gpu)
            reason = None if free is None or free >= settings["min_free_mib"] else f"GPU{gpu} {free} MiB free"
            if reason:
                gpu_lock.close()
                gpu_lock = None
        if reason:
            if reason != waiting:
                _log(root, lane, f"waiting: {reason}")
                waiting = reason
            time.sleep(60)
            continue
        if waiting:
            _log(root, lane, "resumed")
        waiting = None
        job_path = claim(root, lane)
        if job_path is None:
            gpu_lock.close()
            _log(root, lane, "queue empty; lane exits")
            return 0
        job = read_json(job_path)
        config = lane_files(model, lane, gpu, job["phase"], settings)
        run_dir = root / "runs" / read_json(config)["name"]
        cmd = [python(), "-B", "-m", "agentbench", "run", "--config", str(config),
               "--only", f"{job['task']}/{job['layout_id']}", "--rerun-infra"]
        cmd = wrapper_for(job["setting"], job["task"]) + cmd
        before = {str(a) for a in run_dir.glob(f"episodes/{job['task']}/{job['layout_id']}/attempt_*")}
        _log(root, lane, f"start {job['case_id']} (try {job['tries'] + 1})")
        started = time.time()
        with open(root / "lanes" / f"lane{lane:02d}.engine.log", "a") as out:
            proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=out, stderr=subprocess.STDOUT)
            held = time.time()
            while proc.poll() is None and time.time() - held < GPU_START_HOLD:
                time.sleep(5)
            gpu_lock.close()                    # simulator memory is allocated (or the episode already ended)
            code = proc.wait()
        attempt, result = latest_attempt(run_dir, job["task"], job["layout_id"])
        if attempt is not None and str(attempt) in before:      # nothing new was written: not this try's result
            attempt, result = None, {}
        status, end = result.get("status"), result.get("end_reason") or ""
        _log(root, lane, f"end {job['case_id']} rc={code} status={status} end={end} {time.time() - started:.0f}s")
        job.update(tries=job["tries"] + 1, last_status=status, last_end=end, last_attempt=str(attempt) if attempt else None)
        if status in store.FINISHED:
            write_json(root / "queue/done" / job_path.name, job)
        elif job["tries"] < settings["max_infra_retries"]:
            write_json(root / "queue/pending" / (job_path.name.rsplit(".lane", 1)[0] + ".json"), job)
        else:
            write_json(root / "queue/held" / job_path.name, job)
            _log(root, lane, f"held after {job['tries']} tries: {job['case_id']}")
        job_path.unlink(missing_ok=True)
        if end.startswith("model_unavailable"):
            write_json(root / "lanes/cooldown.json", dict(until=time.time() + PROVIDER_COOLDOWN, reason=end, utc=now()))
        try:
            store.sync(slugs=[slug])
        except Exception as error:  # the next sync catches up; never stop a lane for the index
            _log(root, lane, f"store sync failed: {type(error).__name__}: {error}")
        time.sleep(5)
    return 0


if __name__ == "__main__":
    sys.exit(lane_main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3])))
