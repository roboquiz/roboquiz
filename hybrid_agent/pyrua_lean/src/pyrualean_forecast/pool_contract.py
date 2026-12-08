"""Task-scoped A800 pool identity; no second GPU lease per child."""
import json
import os
from pathlib import Path
import time
import uuid


def identity(pid):
    root=Path('/proc')/str(pid)
    stat=root.joinpath('stat').read_text().rsplit(')',1)[1].split()
    return dict(pid=int(pid),start_ticks=stat[19],pid_namespace=os.readlink(root/'ns/pid'))


def publish(path, value):
    path=Path(path);temp=path.with_name('.'+path.name+'.'+uuid.uuid4().hex+'.tmp')
    with temp.open('x') as stream:
        json.dump(value,stream);stream.flush();os.fsync(stream.fileno())
    temp.replace(path)


def validate_slot(slot, parent_name, *, episode=False):
    contract_path=Path(os.environ['PYRUALEAN_POOL_CONTRACT'])
    contract=json.loads(contract_path.read_text())
    if (contract['parent_name']!=parent_name or
            contract['lease_id']!=os.environ.get('BENCHMARK_GPU_LEASE_ID') or
            contract['gpu_uuid']!=os.environ.get('BENCHMARK_GPU_UUID')):
        raise RuntimeError('Pool parent/source lease binding mismatch')
    if not 0<=slot<contract['maximum_slots']:
        raise RuntimeError('Slot is outside the frozen pool profile')
    if identity(contract['parent_identity']['pid'])!=contract['parent_identity']:
        raise RuntimeError('Parent process identity changed')
    until=time.monotonic()+10
    while True:
        registry=contract_path.with_name('slots_registry.json')
        members=json.loads(registry.read_text()) if registry.exists() else {}
        member=members.get(str(slot))
        if member is not None:break
        if time.monotonic()>=until:raise RuntimeError('Exact slot registration was not published')
        time.sleep(.05)
    expected_pid=os.getppid() if episode else os.getpid()
    if member['pid']!=expected_pid or identity(expected_pid)!=member:
        raise RuntimeError('Slot PID or birth identity mismatch')
    if not episode and os.getppid()!=contract['parent_identity']['pid']:
        raise RuntimeError('Slot does not descend directly from its allocated parent')
    return contract
