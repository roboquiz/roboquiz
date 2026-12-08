"""Summarize evidence without pretending a timeout alone proves a root cause."""
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import sys
import tempfile


def environment(destination):
    row = {'host': platform.node(), 'platform': platform.platform(), 'libc': platform.libc_ver(),
           'nofile': resource.getrlimit(resource.RLIMIT_NOFILE), 'dev_shm': shutil.disk_usage('/dev/shm')._asdict(),
           'settings': {k: v for k, v in os.environ.items()
                        if k.startswith(('OW_DEBUG_', 'OW_PYAV_', 'NCCL_')) or k == 'OPENWAM_PYAV_LOGGING'}}
    Path(destination).write_text(json.dumps(row, indent=2)+'\n')


def report(root):
    root = Path(root)
    failures = []
    for path in sorted((root/'_failures').glob('*.json')):
        try:
            failures.append({'file': str(path), 'detail': json.loads(path.read_text())})
        except (ValueError, OSError) as error:
            failures.append({'file': str(path), 'read_error': str(error)})
    failures.sort(key=lambda item: item.get('detail', {}).get('wall_time', float('inf')))
    stages = []
    for path in sorted(root.rglob('stage_result.json')):
        try:
            stages.append({'file': str(path), **json.loads(path.read_text())})
        except (ValueError, OSError) as error:
            stages.append({'file': str(path), 'read_error': str(error)})
    captures = [str(p) for p in root.rglob('*.native.txt')]
    row = {'job': str(root), 'failures': failures, 'native_captures': captures,
           'first_failure_by_reported_time': failures[0] if failures else None,
           'stages': stages,
           'interpretation': 'Compare the initiating phase/worker/native stack, not only later NCCL timeouts. '
                             'Cross-node timestamps depend on clock synchronization. '
                             'A pass does not prove a rare training stall cannot recur.'}
    descriptor, name = tempfile.mkstemp(prefix='.report.', suffix='.tmp', dir=root)
    tmp = Path(name)
    with os.fdopen(descriptor, 'w') as stream:
        stream.write(json.dumps(row, indent=2)+'\n')
    os.replace(tmp, root/'report.json')
    print(f'[REPORT] {root}/report.json failures={len(failures)} native_captures={len(captures)}', flush=True)
    for item in failures[:8]:
        detail = item.get('detail', {})
        print(f'[EVIDENCE] {item["file"]} phase={detail.get("stage")} error={detail.get("error", detail.get("exit_code"))}', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == '--environment':
        environment(sys.argv[2])
    elif sys.argv[1] == '--bootstrap-failure':
        folder = Path(sys.argv[2])/'_failures'; folder.mkdir(parents=True, exist_ok=True)
        (folder/f'node{sys.argv[3]}_bootstrap.json').write_text(json.dumps(
            {'stage': 'bootstrap', 'node': sys.argv[3], 'line': sys.argv[4], 'exit_code': sys.argv[5]}))
    else:
        report(sys.argv[1])
