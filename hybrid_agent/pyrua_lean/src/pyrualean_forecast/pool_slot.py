"""One sequential conversation stream; the parent owns the single GPU lease."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from .accounting import RUN, DEADLINE, check_budget, write_once

NORMAL = {'completed', 'timeout', 'call_budget', 'malformed'}


def normal_result(result):
    status = result.get('status')
    # Preserve the native result and all errors. A native decision-budget or
    # malformed-reply endpoint is a policy observation, never an outcome retry.
    return status in NORMAL and (status in {'call_budget', 'malformed'} or
                                  not (result.get('generation') or {}).get('errors'))


def source_provenance(source=None):
    """The export a slot runs from and its commit; stamped into every receipt (user request 2026-11-08 15:35 Beijing)."""
    source = Path(source) if source is not None else Path(__file__).resolve().parents[2]
    commit = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    return dict(source_export=str(source), source_commit=commit)


def drain_requested(job_dir):
    """An operator drain file in the parent's job directory stops new claims; a running episode is never interrupted."""
    return (Path(job_dir) / 'drain.json').exists()


#: 2026-11-08 user decision (relayed): a boot_error is an infrastructure start-up race (cuRobo CUDA-graph capture vs the OptiX denoiser
#: plugin: cudaErrorStreamCaptureUnsupported), not a property of the case.  The slot waits BOOT_RETRY_COOLDOWN_S and runs the same
#: unit once more under a new attempt identity (<identity>_a2); only a second failure puts the slot on engineering hold.  Both
#: attempts keep their own receipt with the infrastructure reason and the log signature.  Simulation and rendering are unchanged.
BOOT_RETRY_COOLDOWN_S = 60
BOOT_RETRY_SUFFIX = '_a2'
BOOT_SIGNATURES = (
    ('cuda_graph_capture_vs_optix_denoiser', ('cudaErrorStreamCaptureUnsupported',)),
    ('pour_canonical_cloud_unstable_after_commit', ('single canonical cloud unstable after commit',)),
    ('native_stability_check_failed', ('Native stability check failed',)),
)


def boot_signature(*paths, tail_bytes=400000):
    """Known start-up failure signatures in the episode logs (client log, kit log, slot log) and the last error lines."""
    labels, lines = [], []
    for path in paths:
        try:
            with open(path, 'rb') as stream:
                stream.seek(0, 2); size = stream.tell(); stream.seek(max(0, size - tail_bytes))
                text = stream.read().decode('utf-8', 'replace')
        except OSError:
            continue
        for label, needles in BOOT_SIGNATURES:
            if label not in labels and any(n in text for n in needles):
                labels.append(label)
        lines += [l.strip()[:300] for l in text.splitlines() if 'rror' in l and 'Warning' not in l][-4:]
    return dict(signatures=labels, last_error_lines=lines[-8:], files=[str(p) for p in paths])


def boot_retry(unit, result, now, end):
    """The second attempt of a unit whose first attempt ended in boot_error, or None (not a boot error / already retried / no time)."""
    if result.get('status') != 'boot_error' or unit.get('boot_attempt', 1) != 1:
        return None
    if now + BOOT_RETRY_COOLDOWN_S + 7530 >= end:
        return None
    return dict(unit, identity=unit['identity'] + BOOT_RETRY_SUFFIX, boot_attempt=2, boot_retry_of=unit['identity'],
                logical_id=unit.get('logical_id', unit['identity']))


#: 2026-11-09 user decision (relayed): an episode whose gateway content-filter recovery was exhausted (gateway.py: resends, then the
#: refused image replaced by a text note, still refused) ends in planner_error; that is an engineering failure (infra reason
#: provider_content_filter), and the slot reruns the unit once under a new identity (<identity>_cf2) instead of holding.
CONTENT_FILTER_SUFFIX = '_cf2'
#: v15 switches a schedule unit may set (all default off).
V15_SWITCHES = ('PYRUALEAN_SCENE_STATES_V2', 'PYRUALEAN_STAGE_LOG', 'PYRUALEAN_SNAPSHOT', 'PYRUALEAN_SNAPSHOT_EVERY',
                'PYRUALEAN_RESTORE_SNAPSHOT', 'PYRUALEAN_BRANCH_MODE', 'PYRUALEAN_BRANCH_SOURCE', 'PYRUALEAN_BRANCH_PLAN',
                'PYRUALEAN_BRANCH_STEPS')


def content_filter_summary(out):
    path = Path(out) / 'provider_content_filter.json'
    return json.loads(path.read_text()) if path.exists() else None


def content_filter_retry(unit, result, out, now, end):
    """The rerun of a unit whose episode exhausted the content-filter recovery, or None (other result / already rerun / no time)."""
    summary = content_filter_summary(out)
    if result.get('status') != 'planner_error' or not (summary or {}).get('exhausted') or unit.get('content_filter_attempt', 1) != 1:
        return None
    if now + BOOT_RETRY_COOLDOWN_S + 7530 >= end:
        return None
    return dict(unit, identity=unit['identity'] + CONTENT_FILTER_SUFFIX, content_filter_attempt=2, content_filter_retry_of=unit['identity'],
                logical_id=unit.get('logical_id', unit['identity']))


def progress(path, **values):
    value = dict(unix=time.time(), **values)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(path)


def main():
    from .worker import claim
    parser = argparse.ArgumentParser()
    parser.add_argument('--parent', required=True)
    parser.add_argument('--slot', type=int, required=True)
    parser.add_argument('--client-config', type=Path, required=True)
    args = parser.parse_args()
    from .pool_contract import validate_slot
    validate_slot(args.slot,args.parent)
    identity = args.parent + f'_slot{args.slot}'
    folder = Path(os.environ['BENCHMARK_JOB_LOG_DIR']) / 'pool_slots' / str(args.slot)
    folder.mkdir(parents=True, exist_ok=False)
    provenance = source_provenance()

    def stop(*_):
        raise KeyboardInterrupt('Owned pool slot stop')

    signal.signal(signal.SIGTERM, stop)
    try:
        while True:
            # Keep the original complete-episode budget; never start one that the
            # parent's watchdog could kill early simply because the pool is old.
            end = min(float(os.environ['PYRUALEAN_PARENT_DEADLINE_UNIX']), DEADLINE)
            if time.time() + 7530 >= end:
                progress(folder / 'progress.json', state='drained', reason='complete_episode_reserve')
                return 0
            if drain_requested(os.environ['BENCHMARK_JOB_LOG_DIR']):
                progress(folder / 'progress.json', state='drained', reason='operator_drain')
                return 0
            check_budget('test', 7530)
            unit = claim(identity)
            if unit is None:
                progress(folder / 'progress.json', state='drained', reason='fixed_manifest_exhausted')
                return 0
            while unit is not None:
                current, accepted, result, status, retry = run_unit(unit, args, folder, identity, provenance, end)
                if accepted:
                    break
                if retry is None:
                    progress(folder / 'progress.json', state='engineering_hold', identity=unit['identity'],
                             result_status=result.get('status'), returncode=status)
                    return 2
                kind = 'content_filter' if retry.get('content_filter_retry_of') == unit['identity'] else 'boot'
                progress(folder / 'progress.json', state=kind + '_retry_cooldown', identity=unit['identity'],
                         retry_identity=retry['identity'], cooldown_s=BOOT_RETRY_COOLDOWN_S)
                time.sleep(BOOT_RETRY_COOLDOWN_S)
                write_once(RUN / 'claims' / (retry['identity'] + '.json'), dict(worker=identity, identity=retry['identity'],
                           claimed_unix=time.time(), GPU_UUID=os.environ['BENCHMARK_GPU_UUID'], **{kind + '_retry_of': unit['identity']}))
                unit = retry
    except BaseException as error:
        progress(folder / 'progress.json', state='interrupted',
                 error_type=type(error).__name__, error=str(error))
        raise
    finally:
        if RUNNING['child'] is not None and RUNNING['child'].poll() is None:
            RUNNING['child'].terminate()
            RUNNING['child'].wait(timeout=60)


RUNNING = dict(child=None)


def run_unit(unit, args, folder, identity, provenance, end):
    """One attempt: the episode subprocess, then its write-once receipt.  Returns (child, accepted, result, returncode, retry)."""
    out = RUN / 'episodes' / unit['identity']
    env = dict(os.environ, PYRUALEAN_POOL_PARENT=args.parent,
               PYRUALEAN_POOL_SLOT=str(args.slot),
               PYRUALEAN_SIMULATOR_CACHE=str(folder / 'cache' / unit['identity']))
    # v15: the unit's schedule names its switches (scene_states v2, stage log, snapshots); absent = all off (08e7a65 behaviour).
    for name, value in (unit.get('v15_switches') or {}).items():
        if name not in V15_SWITCHES:
            raise ValueError('Unknown v15 switch ' + name)
        env[name] = str(value)
    progress(folder / 'progress.json', state='initializing', identity=unit['identity'],
             parent=args.parent, slot=args.slot, condition=unit['condition'])
    command = ['python3', '-u', '-m',
               'pyrualean_forecast.episode', '--name', unit['identity'],
               '--case-spec', unit['case_spec'], '--condition', unit['condition'],
               '--prompt-variant', unit.get('prompt_variant','original'),
               '--interface-profile', unit.get('interface_profile','strict_v7'),
               '--forecast-variant', unit.get('forecast_variant','v0'),
               '--agent-route', os.environ.get('PYRUALEAN_AGENT_ROUTE', 'gateway'),
               '--client-config', str(args.client_config), '--split', 'test']
    if unit.get('shared_plan_registry',False):command.append('--plan-registry')
    with (folder / (unit['identity'] + '.log')).open('x') as log:
        current = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        RUNNING['child'] = current
        status = current.wait(timeout=7500)
    result = json.loads((out / 'result.json').read_text()) if (out / 'result.json').exists() else {}
    accepted = normal_result(result)
    mode = (unit.get('v15_switches') or {}).get('PYRUALEAN_BRANCH_MODE')
    if mode in ('replay', 'plan'):
        # v15 sim-side branch: the simulator ends itself after the branch; its branch_result.json is the result.
        branch = json.loads((out / 'branch_result.json').read_text()) if (out / 'branch_result.json').exists() else {}
        result = dict(branch, status='branch_' + str(branch.get('status', 'missing')), environment_success=branch.get('native_success'))
        accepted = branch.get('status') in ('completed', 'restore_unusable')
    retry = None if accepted else (boot_retry(unit, result, time.time(), end) or content_filter_retry(unit, result, out, time.time(), end))
    infra = {}
    summary = content_filter_summary(out)
    if summary is not None:
        infra = dict(content_filter=dict(exhausted=summary.get('exhausted'), events=len(summary.get('events', [])),
                                         stages=[e.get('stage') for e in summary.get('events', [])]),
                     content_filter_attempt=unit.get('content_filter_attempt', 1), content_filter_retry_of=unit.get('content_filter_retry_of'))
        if summary.get('exhausted') and result.get('status') == 'planner_error':
            infra.update(infra_reason='provider_content_filter: the gateway content filter refused the request after the resends and '
                                      'the image replacement (engineering failure, not a policy outcome)',
                         content_filter_retry_scheduled=retry['identity'] if retry else None)
    if result.get('status') == 'boot_error':
        infra = dict(infra_reason='boot_error: the evaluation client exited before its first observation (start-up, not a policy outcome)',
                     log_signature=boot_signature(out / 'robodojo_eval_client.log', out / 'kit.log', folder / (unit['identity'] + '.log')),
                     boot_attempt=unit.get('boot_attempt', 1), boot_retry_of=unit.get('boot_retry_of'),
                     boot_retry_scheduled=retry['identity'] if retry else None)
    write_once(RUN / 'receipts' / (unit['identity'] + '.json'), dict(
        identity=unit['identity'], logical_id=unit.get('logical_id', unit['identity']),
        worker=identity, parent_worker=args.parent, slot=args.slot,
        condition=unit['condition'], native_success=result.get('environment_success'),
        prompt_variant=unit.get('prompt_variant','original'), forecast_variant=unit.get('forecast_variant','v0'),
        agent_route=os.environ.get('PYRUALEAN_AGENT_ROUTE', 'gateway'),
        experiment_condition=unit.get('experiment_condition'),
        strategy_complete=accepted, status=result.get('status'), returncode=status,
        result=str(out / 'result.json'), GPU_UUID=os.environ['BENCHMARK_GPU_UUID'],
        completed_unix=time.time(), resource_profile='central_lingbot_sim_pool_v4',
        sim_root=result.get('sim_root'), sim_commit=result.get('sim_commit'), sim_version=result.get('sim_version'),
        **{k: result.get(k) for k in ('harness_commit', 'scene_states_version', 'stage_log_version', 'snapshot_version', 'branch') if k in result},
        **infra, **provenance))
    return current, accepted, result, status, retry


if __name__ == '__main__':
    raise SystemExit(main())
