"""Several native single-environment conversations under one allocated GPU owner.

The AIHC role has no local world model. The bmk role owns the sole Lingbot
service and one or two conversations. Each slot has an independent process,
workspace, simulator, port, cache and immutable fixed-case claim.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from .accounting import RUN, DEADLINE, check_budget
from .protocol import ACWMClient
from .prepare_worker import JOB
from .pool_contract import identity as process_identity, publish
from .accounting import write_once

PY = 'python3'


def memory_allows(total_mb, used_mb, measured_slot_mb, reserve_mb=8192):
    return total_mb - used_mb >= max(16384, measured_slot_mb) + reserve_mb


def all_C_closed(schedule, receipts):
    for unit in schedule['units']:
        if unit['condition'] != 'C':
            continue
        paths = [receipts / (unit['identity'] + suffix + '.json')
                 for suffix in ('', '_a2', '_cf2', '_a2_cf2', '_cf2_a2')]   # _a2: boot_error retry; _cf2: content-filter rerun (pool_slot)
        if not any(path.exists() and json.loads(path.read_text()).get('strategy_complete') for path in paths):
            return False
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', required=True)
    args = parser.parse_args()
    options = json.loads((JOB / (args.name + '.pool.json')).read_text())
    role = options['role']
    maximum = int(options['maximum_slots'])
    # Qualified concurrency: aihc_remote up to 3 slots; bmk_central up to 3 since batch 06 (user authorization 2026-11-08 ~02:50
    # Beijing: bmk central hosts the Lingbot copy and 3 slots, one AIHC pod 3 slots); earlier bmk_central pools ran 2.  The measured
    # per-slot memory reserve (memory_allows) still gates every slot start.
    # 2026-11-09: up to 4 slots (B / B-only pools measured at 51-53 GB peak with 3 slots on an 80 GB A800, ~17.5 GB per slot;
    # memory_allows still gates every additional slot on the measured per-slot peak + 8 GB reserve).
    if role not in ('aihc_remote', 'bmk_central') or not 1 <= maximum <= 4:
        raise ValueError('Unqualified pool role or concurrency')
    if not os.environ.get('BENCHMARK_GPU_LEASE_ID'):
        raise RuntimeError('All pool slots require the one allocated parent lease')
    job = Path(os.environ['BENCHMARK_JOB_LOG_DIR'])
    events = job / 'pool_events.jsonl'
    client = Path(options['client_config'])
    schedule = json.loads(Path(os.environ['PYRUALEAN_SCHEDULE']).read_text())
    requires_prediction_service = any(unit['condition'] == 'C' for unit in schedule['units'])
    children = []
    streams = []
    server = None
    server_closed = False
    slots = []
    baseline_mb = None
    per_slot_peak_mb = 16384
    parent_end = min(float(os.environ['PYRUALEAN_PARENT_DEADLINE_UNIX']), DEADLINE)
    contract=job/'pool_contract.json'
    write_once(contract,dict(profile='native_online_A800_independent_sim_pool_v4',
        parent_name=args.name,parent_identity=process_identity(os.getpid()),
        gpu_uuid=os.environ['BENCHMARK_GPU_UUID'],lease_id=os.environ['BENCHMARK_GPU_LEASE_ID'],
        maximum_slots=maximum,role=role,one_parent_lease=True,independent_num_envs=1))
    os.environ['PYRUALEAN_POOL_CONTRACT']=str(contract)
    registry={}

    def event(kind, **fields):
        with events.open('a') as log:
            log.write(json.dumps(dict(unix=time.time(), kind=kind, **fields)) + '\n')

    def start(command, log_path, env=None):
        log = log_path.open('x')
        child = subprocess.Popen(command, env=dict(os.environ, **(env or {})),
                                 stdout=log, stderr=subprocess.STDOUT)
        streams.append(log)
        children.append(child)
        return child

    def stop(*_):
        raise KeyboardInterrupt('Owned simulation pool stop')

    signal.signal(signal.SIGTERM, stop)
    try:
        if role == 'bmk_central' and requires_prediction_service:
            server_config = json.loads(Path(options['server_config']).read_text())
            server = start([server_config['python'], '-u', '-m',
                            'pyrualean_forecast.shared_model', '--config', options['server_config'],
                            '--name', args.name], job / 'lingbot.log', server_config.get('environment'))
        ready_end = min(time.time() + 900, parent_end)
        while requires_prediction_service:
            if server is not None and server.poll() is not None:
                raise RuntimeError('Central Lingbot startup exited')
            try:
                capability = ACWMClient(client).health()
                break
            except Exception:
                if time.time() >= ready_end:
                    raise TimeoutError('Central model health qualification deadline')
                time.sleep(2)
        if requires_prediction_service:
            (job / 'shared_model_capabilities.json').write_text(json.dumps(capability, indent=2))
            event('model_ready', role=role, model_id=capability['model_id'], maximum_slots=maximum)
        else:
            event('model_not_required', reason='B-only frozen schedule', maximum_slots=maximum)
        last_probe = 0
        stable_checks = 0
        while True:
            check_budget('test')
            if time.time() >= parent_end:
                raise TimeoutError('Owned pool deadline')
            if server is not None and not server_closed and server.poll() is not None:
                raise RuntimeError('Central model exited before all C conversations closed')
            now = time.time()
            if now - last_probe >= 2:
                rows = subprocess.check_output([
                    'nvidia-smi', '--query-gpu=uuid,memory.total,memory.used,utilization.gpu',
                    '--format=csv,noheader,nounits'], text=True).strip().splitlines()
                if len(rows) != 1:
                    raise RuntimeError('Pool must retain exactly one physical GPU view')
                gpu, total, used, utilization = [x.strip() for x in rows[0].split(',')]
                if gpu != os.environ['BENCHMARK_GPU_UUID']:
                    raise RuntimeError('Allocated GPU identity changed')
                total, used = int(total), int(used)
                if baseline_mb is None:
                    baseline_mb = used
                event('gpu_sample', gpu_uuid=gpu, total_mb=total, used_mb=used,
                      utilization_percent=int(utilization), slots_started=len(slots))
                last_probe = now
                ready = []
                for index, child in enumerate(slots):
                    if child.poll() is not None:
                        ready.append(child.returncode == 0)
                        continue
                    path = job / 'pool_slots' / str(index) / 'progress.json'
                    info = json.loads(path.read_text()) if path.exists() else {}
                    identity = info.get('identity')
                    if not identity:
                        ready.append(False)
                        continue
                    episode = RUN / 'episodes' / identity
                    init_path = episode / 'dataset_input_verified.json'
                    responses = sorted((episode / 'requests').glob('response_*.json'))
                    initialized = init_path.exists() and json.loads(init_path.read_text()).get('passed')
                    has_generation = responses and json.loads(responses[-1].read_text()).get('status') == 200
                    ready.append(bool(initialized and has_generation))
                if ready and all(ready):
                    stable_checks += 1
                    per_slot_peak_mb = max(per_slot_peak_mb, (used - baseline_mb + len(slots) - 1) // len(slots))
                else:
                    stable_checks = 0
                can_start = (not slots or (all(ready) and stable_checks >= 3))
                if len(slots) < maximum and can_start and time.time() + 7530 < parent_end:
                    if not memory_allows(total, used, per_slot_peak_mb):
                        event('concurrency_hold', reason='measured_memory_reserve',
                              slots_started=len(slots), used_mb=used, measured_slot_mb=per_slot_peak_mb)
                    else:
                        index = len(slots)
                        child = start([PY, '-u', '-m', 'pyrualean_forecast.pool_slot',
                                       '--parent', args.name, '--slot', str(index),
                                       '--client-config', str(client)], job / f'slot{index}.log')
                        slots.append(child)
                        registry[str(index)]=process_identity(child.pid)
                        publish(job/'slots_registry.json',registry)
                        event('slot_started', slot=index, pid=child.pid,
                              minimum_free_after_estimated_load_mb=total-used-per_slot_peak_mb)
                        stable_checks = 0
            if slots and all(child.poll() is not None for child in slots):
                holds = []
                for index, child in enumerate(slots):
                    if child.returncode:
                        holds.append(dict(slot=index, returncode=child.returncode))
                if holds:
                    event('engineering_holds', slots=holds, normal_results_preserved=True)
                if role != 'bmk_central' or all_C_closed(schedule, RUN / 'receipts'):
                    return 2 if holds else 0
                # This parent still owns the central service needed by other GPUs.
                event('serving_other_C_slots', local_slots_closed=True)
            if server is not None and role == 'bmk_central' and not server_closed and all_C_closed(schedule, RUN / 'receipts'):
                server.terminate()
                server.wait(timeout=60)
                server_closed = True
                event('model_released', reason='all_frozen_C_closed')
            time.sleep(1)
    finally:
        for child in reversed(children):
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=60)
        for log in streams:
            log.close()


if __name__ == '__main__':
    raise SystemExit(main())
