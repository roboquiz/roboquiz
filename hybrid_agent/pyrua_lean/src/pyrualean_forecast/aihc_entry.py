"""Platform-assigned single-A800 entry; retain original lease/device proofs."""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from .accounting import RUN,check_budget,write_once,infra_root
from .prepare_worker import JOB,SOURCE


def main():
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);a=p.parse_args()
    if not a.name.startswith(('native_ds_aihc_','native_sol_aihc_')):raise ValueError('Unexpected owned platform identity')
    start=time.time();rows=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,name,memory.total','--format=csv,noheader,nounits'],text=True).strip().splitlines()
    if len(rows)!=1:raise RuntimeError('Exactly one platform-assigned GPU required')
    gpu,model,memory=[x.strip() for x in rows[0].split(',')]
    req_gpu=os.environ.get('PYRUALEAN_REQUIRE_GPU_NAME','');min_vram=int(os.environ.get('PYRUALEAN_MIN_VRAM_MB','20000'))
    if (req_gpu and req_gpu not in model) or int(memory)<min_vram:raise RuntimeError(f'GPU {req_gpu or "CUDA"} >= {min_vram}MB required')
    sessions=RUN/'resource_sessions';sessions.mkdir(exist_ok=True)
    write_once(sessions/(a.name+'_pod.start.json'),dict(started_unix=start,pid=os.getpid(),gpu_uuid=gpu,
        split='test',kind='AIHC_platform_pod_entry',platform_job_id=os.environ.get('AIHC_JOB_ID')))
    env=dict(os.environ,PYTHONPATH=str(SOURCE/'src')+':'+str(infra_root()),
             PYTHONDONTWRITEBYTECODE='1',PYRUALEAN_PLATFORM='aihc',PYRUALEAN_GPU_QUEUE_ROOT=str(JOB/'aihc_scheduler'/a.name))
    owner=None
    def stop(*_):raise KeyboardInterrupt('Owned AIHC entry stop')
    signal.signal(signal.SIGTERM,stop)
    try:
        pool=json.loads((JOB/(a.name+'.pool.json')).read_text())
        check_budget('test',int(pool.get('runtime_limit_s',15600))+1800)   # the pod's own worst case: parent runtime + cleanup (17400 for the historical 15600 s pools)
        path='./runs/caches'
        spec=importlib.util.spec_from_file_location('native_aihc_owned_queue',path);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
        m.GPUQueue(env['PYRUALEAN_GPU_QUEUE_ROOT']).initialize([gpu])
        py='python3'
        subprocess.run([py,'-m','pyrualean_forecast.prepare_worker','--name',a.name],cwd=SOURCE,env=env,check=True)
        owner=subprocess.Popen([py,'-u','-m','pyrualean_forecast.resource_owner','--request',str(JOB/(a.name+'.request.json'))],cwd=SOURCE,env=env)
        return owner.wait()
    finally:
        if owner is not None and owner.poll() is None:
            owner.terminate()
            try:owner.wait(timeout=60)
            except subprocess.TimeoutExpired:raise RuntimeError('Owned cleanup unresolved; do not claim released')
        if owner is not None and not (JOB/a.name/'result.json').exists():
            raise RuntimeError('No authoritative parent cleanup receipt; preserve open Pod interval')
        write_once(sessions/(a.name+'_pod.release.json'),dict(ended_unix=time.time(),pid=os.getpid(),gpu_uuid=gpu))


if __name__=='__main__':raise SystemExit(main())
