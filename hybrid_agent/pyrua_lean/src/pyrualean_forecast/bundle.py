"""One lease, one native simulator and one resident Ctrl-World service.

B/C have the same idle model residency and environment. Only C advertises the
prediction tool, and no forecast is triggered automatically.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from .accounting import RUN,check_budget
from .protocol import ACWMClient

PY='python3'


def main():
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--case-spec',type=Path,required=True)
    p.add_argument('--condition',choices=['B','C'],required=True);p.add_argument('--client-config',type=Path,required=True)
    p.add_argument('--server-config',type=Path,required=True);p.add_argument('--split',choices=['development','test'],required=True)
    a=p.parse_args();check_budget(a.split,8400)
    job=Path(os.environ['BENCHMARK_JOB_LOG_DIR']);children=[]
    def stop(*_):raise KeyboardInterrupt('Owned native/ACWM bundle stop')
    signal.signal(signal.SIGTERM,stop)
    def start(command,logname,environment=None):
        stream=(job/logname).open('x')
        child=subprocess.Popen(command,env=dict(os.environ,**(environment or {})),stdout=stream,stderr=subprocess.STDOUT)
        children.append((child,stream))
        return child
    try:
        s=json.loads(a.server_config.read_text())
        server=start([s['python'],'-u','-m','pyrualean_forecast.serve','--options',s['backend_options'],
            '--token-file',s['token_file'],'--out',str(RUN/'service_attempts'/a.name),
            '--name',a.name,'--split',a.split,'--port',str(s['port']),'--runtime-limit','8300'], 'acwm.log',s['environment'])
        end=time.monotonic()+900
        while True:
            if server.poll() is not None:raise RuntimeError('Ctrl-World startup failed; inspect acwm.log')
            try:
                capabilities=ACWMClient(a.client_config).health();break
            except Exception:
                if time.monotonic()>end:raise TimeoutError('Ctrl-World readiness/identity deadline')
                time.sleep(2)
        (job/'acwm_capabilities.json').write_text(json.dumps(capabilities,indent=2,default=str)+'\n')
        sim=start([PY,'-u','-m','pyrualean_forecast.episode','--name',a.name,
            '--case-spec',str(a.case_spec),'--condition',a.condition,'--client-config',str(a.client_config),'--split',a.split], 'episode.log')
        while sim.poll() is None:
            check_budget(a.split)
            if server.poll() is not None:raise RuntimeError('Ctrl-World exited during native episode; preserve evidence')
            time.sleep(2)
        return sim.returncode
    finally:
        for child,stream in reversed(children):
            if child.poll() is None:
                child.terminate()
                try:child.wait(timeout=20)
                except subprocess.TimeoutExpired:child.kill();child.wait(timeout=10)
            stream.close()


if __name__=='__main__':raise SystemExit(main())
