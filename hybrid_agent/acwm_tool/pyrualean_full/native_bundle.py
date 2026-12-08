"""One parent lease owns the resident ACWM and one complete simulator episode.

Both arms of the comparison load the same idle model so GPU memory residency
and simulator rendering are held fixed. Only adaptive episodes request futures.
"""
import argparse,json,os,signal,subprocess,time
from pathlib import Path
from .config import ROOT,RUN

PY='python3'
WM='./envs/wm_python'

def main():
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--layout',type=int,required=True)
    p.add_argument('--condition',choices=['none','adaptive'],required=True);a=p.parse_args()
    job=Path(os.environ['BENCHMARK_JOB_LOG_DIR']);children=[];identities=[]
    def stop(*_):raise KeyboardInterrupt('Owned bundle termination')
    signal.signal(signal.SIGTERM,stop)
    attempt=a.name+'_acwm'
    def start(command,logname):
        log=(job/logname).open('x');child=subprocess.Popen(command,cwd=ROOT,env=os.environ,stdout=log,stderr=subprocess.STDOUT)
        children.append((child,log));identities.append(dict(pid=child.pid,command=command,mount_namespace=os.readlink('/proc/self/ns/mnt'),
            job_id=os.environ['BENCHMARK_GPU_JOB_ID'],lease_id=os.environ['BENCHMARK_GPU_LEASE_ID']))
        (job/'bundle_processes.json').write_text(json.dumps(identities,indent=2)+'\n');return child
    try:
        service=start([WM,'-u','-m','pyrualean_full.service','--attempt',attempt,'--runtime-limit','6500'],'acwm.log')
        ready=RUN/'service_attempts'/attempt/'ready.json';deadline=time.monotonic()+600
        while not ready.exists():
            if service.poll() is not None:raise RuntimeError('ACWM startup failed; inspect acwm.log')
            if time.monotonic()>deadline:raise TimeoutError('ACWM warmup deadline')
            time.sleep(2)
        audit=json.loads(ready.read_text());assert audit['checkpoint_step']==50000
        mem=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_memory','--format=csv,noheader'],text=True)
        (job/'co_residency_before_sim.json').write_text(json.dumps(dict(model_ready=audit,process_memory=mem,comparison_arm=a.condition),indent=2)+'\n')
        simulator=start([PY,'-u','-m','pyrualean_full.semantics_episode','--name',a.name,'--layout',str(a.layout),'--condition',a.condition],'episode.log')
        while simulator.poll() is None:
            if service.poll() is not None:raise RuntimeError('Resident ACWM exited during episode; evidence invalid')
            time.sleep(2)
        return simulator.returncode
    finally:
        for child,log in reversed(children):
            if child.poll() is None:
                child.terminate()
                try:child.wait(timeout=15)
                except subprocess.TimeoutExpired:child.kill();child.wait(timeout=10)
            log.close()

if __name__=='__main__':raise SystemExit(main())
