"""One allocated GPU, one resident Ctrl-World service, sequential fixed units."""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from .accounting import RUN,check_budget,write_once
from .protocol import ACWMClient

PY='python3'


def schedule_path():
    path=Path(os.environ.get('PYRUALEAN_SCHEDULE',str(RUN/'formal_schedule.json'))).resolve(strict=True)
    if path.parent!=RUN.resolve(strict=True) or not path.name.startswith('formal_schedule'):
        raise ValueError('Dispatch requires an immutable schedule inside this run')
    return path


def claim(worker):
    with (RUN/'dispatch.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        manifest=json.loads(schedule_path().read_text())
        recovery_path=RUN/'recovery_admission.json'
        recoveries=json.loads(recovery_path.read_text()) if recovery_path.exists() else {}
        for original in manifest['units']:
            assigned_parent = original.get('assigned_parent')
            if assigned_parent and not worker.startswith(assigned_parent+'_slot'):
                continue
            unit=dict(original);logical=original.get('logical_id',original['identity']);recovery=recoveries.get(logical)
            if recovery:
                if not recovery.get('engineering_failure_verified') or not 2<=int(recovery['attempt'])<=3:
                    raise RuntimeError('Recovery must be diagnosed and bounded, never outcome-selected')
                unit['identity']=logical.rsplit('_',1)[0]+f"_{int(recovery['attempt']):02d}"
            unit['logical_id']=logical
            path=RUN/'claims'/(unit['identity']+'.json')
            if path.exists():continue
            write_once(path,dict(worker=worker,identity=unit['identity'],claimed_unix=time.time(),
                                  GPU_UUID=os.environ['BENCHMARK_GPU_UUID']))
            return unit
    return None


def main():
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);a=p.parse_args()
    if not json.loads((RUN/'batch_admission.json').read_text()).get('passed'):
        raise RuntimeError('Formal batch not admitted')
    job=Path(os.environ['BENCHMARK_JOB_LOG_DIR']);children=[]
    def stop(*_):raise KeyboardInterrupt('Owned fixed6 worker stop')
    signal.signal(signal.SIGTERM,stop)
    def start(command,path,environment=None):
        stream=path.open('x');child=subprocess.Popen(command,env=dict(os.environ,**(environment or {})),
                                 stdout=stream,stderr=subprocess.STDOUT)
        children.append((child,stream));return child
    try:
        check_budget('test',16800)
        s=json.loads((RUN/'configs/server_ctrlworld.json').read_text())
        server=start([s['python'],'-u','-m','pyrualean_forecast.serve','--options',s['backend_options'],
            '--token-file',s['token_file'],'--out',str(RUN/'service_attempts'/a.name),
            '--name',a.name,'--split','test','--port',str(s['port']),'--runtime-limit','17300'],job/'acwm.log',s['environment'])
        deadline=time.monotonic()+900
        while True:
            if server.poll() is not None:raise RuntimeError('Ctrl-World startup failed')
            try:cap=ACWMClient(RUN/'configs/client_ctrlworld.json').health();break
            except Exception:
                if time.monotonic()>deadline:raise TimeoutError('Ctrl-World startup bound')
                time.sleep(2)
        write_once(job/'acwm_capabilities.json',cap)
        for _ in range(2):
            check_budget('test',8400)
            unit=claim(a.name)
            if unit is None:break
            if hashlib.sha256(Path(unit['case_spec']).read_bytes()).hexdigest()!=unit['case_spec_sha256']:
                raise RuntimeError('Frozen source-bound case spec changed before policy')
            identity=unit['identity'];out=RUN/'episodes'/identity
            child=start([PY,'-u','-m','pyrualean_forecast.episode','--name',identity,'--case-spec',unit['case_spec'],
                '--condition',unit['condition'],'--client-config',str(RUN/'configs/client_ctrlworld.json'),'--split','test'],job/(identity+'.log'))
            end=time.monotonic()+7500
            while child.poll() is None:
                check_budget('test')
                if server.poll() is not None:raise RuntimeError('Ctrl-World exited during unit')
                if time.monotonic()>end:raise TimeoutError('Complete-unit outer watchdog')
                time.sleep(2)
            result=json.loads((out/'result.json').read_text()) if (out/'result.json').exists() else {}
            eligible=result.get('status') in ('completed','timeout') and not result.get('generation',{}).get('errors')
            write_once(RUN/'receipts'/(identity+'.json'),dict(identity=identity,logical_id=unit['logical_id'],worker=a.name,condition=unit['condition'],
                native_success=result.get('environment_success'),strategy_complete=eligible,
                status=result.get('status'),returncode=child.returncode,result=str(out/'result.json'),
                GPU_UUID=os.environ['BENCHMARK_GPU_UUID'],completed_unix=time.time()))
            if not eligible:raise RuntimeError('Engineering-interrupted unit retained for bounded recovery: '+identity)
        return 0
    finally:
        for child,stream in reversed(children):
            if child.poll() is None:
                child.terminate()
                try:child.wait(timeout=25)
                except subprocess.TimeoutExpired:child.kill();child.wait(timeout=10)
            stream.close()


if __name__=='__main__':raise SystemExit(main())
