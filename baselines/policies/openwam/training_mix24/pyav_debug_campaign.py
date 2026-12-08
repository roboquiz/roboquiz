"""Coordinate both nodes across isolated original/fixed debug campaigns."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix='.status.', suffix='.tmp', dir=path.parent)
    with os.fdopen(descriptor, 'w') as stream:
        json.dump(value, stream, indent=2)
    os.replace(name, path)


def wait_nodes(folder, timeout=300):
    deadline = time.monotonic()+timeout
    while True:
        try:
            rows = [json.loads((folder/f'node{rank}.json').read_text()) for rank in range(2)]
        except FileNotFoundError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f'Peer node did not publish completion within {timeout}s: {folder}')
            time.sleep(1)
            continue
        return rows


def control_reached_data(job):
    """Only accept a deliberate control failure after both nodes passed comms."""
    seen = set()
    for path in job.glob('artifacts/_launch/node*/run.*/evidence/*/stage_result.json'):
        row = json.loads(path.read_text())
        if row['stage'] == 'data' or row['exit_code'] == 0:
            seen.add((int(row['node']), row['stage']))
    return all((rank, stage) in seen for rank in range(2)
               for stage in ('preflight', 'rdma', 'communication', 'data'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--with-control', action='store_true')
    args = parser.parse_args()
    node = int(os.environ['NODE_RANK'])
    job_name = f'{os.environ["MASTER_ADDR"]}_{os.environ["MASTER_PORT"]}'
    root = Path(os.environ['OW_PYAV_OUTPUT_ROOT'])/job_name
    settings = {key: os.environ[key] for key in ('OW_PYAV_DATA_STEPS', 'OW_PYAV_TRAIN_STEPS', 'OW_PYAV_CONTROL_STEPS')}
    for value in settings.values():
        if not value.isdigit() or not 1 <= int(value) <= 1000:
            raise ValueError('PyAV debug steps must be 1..1000')
    settings['with_control'] = args.with_control
    if os.environ.get('DRY_RUN') != '1':
        atomic_json(root/'_coord/settings'/f'node{node}.json', settings)
        if any(row != settings for row in wait_nodes(root/'_coord/settings')):
            raise ValueError('The two nodes received different PyAV campaign settings')
    summary = {'root': str(root), 'settings': settings, 'phases': {}}
    phases = ('control', 'guarded') if args.with_control else ('guarded',)
    for phase in phases:
        policy = 'original' if phase == 'control' else 'disabled'
        output_root = root/phase
        job = output_root/job_name
        env = dict(os.environ, OPENWAM_PYAV_LOGGING=policy,
                   OW_DEBUG_PLAN='data' if phase == 'control' else 'data-real',
                   OW_DEBUG_CHECKPOINT='0', OW_DEBUG_OUTPUT_ROOT=str(output_root),
                   OW_DEBUG_DATA_STEPS=settings['OW_PYAV_CONTROL_STEPS' if phase == 'control' else 'OW_PYAV_DATA_STEPS'],
                   OW_DEBUG_STEPS=settings['OW_PYAV_TRAIN_STEPS'])
        print(f'[PYAV PHASE] node={node} phase={phase} policy={policy} plan={env["OW_DEBUG_PLAN"]} '
              f'data={env["OW_DEBUG_DATA_STEPS"]} train={env["OW_DEBUG_STEPS"]} output={job}', flush=True)
        result = subprocess.run(['bash', str(Path(__file__).with_name('debug_16gpu_ib.sh'))], env=env)
        if os.environ.get('DRY_RUN') == '1':
            if result.returncode:
                raise SystemExit(result.returncode)
            continue
        status_dir = root/'_coord'/phase
        atomic_json(status_dir/f'node{node}.json', {'node': node, 'exit_code': result.returncode, 'wall_time': time.time()})
        statuses = wait_nodes(status_dir)
        summary['phases'][phase] = {'statuses': statuses, 'report': str(job/'report.json')}
        if node == 0:
            atomic_json(root/'campaign_summary.json', summary)
        failed = any(row['exit_code'] != 0 for row in statuses)
        if phase == 'control' and failed:
            if not control_reached_data(job):
                print('[STOP] Control failed before the data stage; inspect environment/RDMA first', flush=True)
                raise SystemExit(1)
            print('[CONTROL FAILED] Evidence retained in its own directory; proceeding with logging guard enabled', flush=True)
        elif failed:
            print(f'[FIX VALIDATION FAILED] inspect {job}/report.json', flush=True)
            raise SystemExit(1)
        else:
            print(f'[PYAV PHASE PASS] node={node} phase={phase}', flush=True)
    if os.environ.get('DRY_RUN') == '1':
        print('[PYAV DRY RUN DONE] No GPUs, data reads or output directories were created', flush=True)
    else:
        print(f'[PYAV CAMPAIGN DONE] {root}/campaign_summary.json', flush=True)


if __name__ == '__main__':
    main()
