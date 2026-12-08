"""One allocated GPU owns an optional ACWM server and one complete episode.

Server configuration chooses the interpreter/backend/checkpoint. The episode
only receives a URL, a token-file reference and an expected model identity.
"""
import argparse,json,os,signal,subprocess,time
from pathlib import Path
from .config import ROOT
from .acwm_api import ACWMClient

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--name',required=True);p.add_argument('--case-spec',type=Path)
    p.add_argument('--output-root',type=Path,required=True);p.add_argument('--client-config',type=Path,required=True)
    p.add_argument('--server-config',type=Path);p.add_argument('--qualification-command',type=Path)
    p.add_argument('--resource-split',choices=['development','test'],default='development');a=p.parse_args()
    if bool(a.case_spec)==bool(a.qualification_command):p.error('Choose one complete case or an explicit offline qualification command JSON')
    job=Path(os.environ['BENCHMARK_JOB_LOG_DIR']);children=[];identities=[]
    def stop(*_):raise KeyboardInterrupt('Owned optional ACWM bundle stop')
    signal.signal(signal.SIGTERM,stop)
    def start(command,logname,extra=None):
        log=(job/logname).open('x');child=subprocess.Popen(command,cwd=ROOT,env=dict(os.environ,**(extra or {})),stdout=log,stderr=subprocess.STDOUT)
        children.append((child,log));identities.append(dict(pid=child.pid,command=command,job_id=os.environ['BENCHMARK_GPU_JOB_ID'],lease_id=os.environ['BENCHMARK_GPU_LEASE_ID']))
        (job/'bundle_processes.json').write_text(json.dumps(identities,indent=2)+'\n');return child
    try:
        service=None
        if a.server_config:
            s=json.loads(a.server_config.read_text());port=int(s['port'])
            service=start([s['python'],'-u','-m','pyrualean_full.acwm_server','--backend',s['backend'],'--backend-options',s['backend_options'],
                '--token-file',s['token_file'],'--output',str(a.output_root/'service_attempts'/(a.name+'_acwm')),'--port',str(port),
                '--attempt',a.name+'_acwm','--runtime-limit','7000','--split',a.resource_split],'acwm.log',s.get('environment'))
        deadline=time.monotonic()+900
        while True:
            if service and service.poll() is not None:raise RuntimeError('Resident model startup failed; preserve acwm.log')
            try:cap=ACWMClient(a.client_config).health();break
            except Exception:
                if time.monotonic()>deadline:raise TimeoutError('ACWM startup/identity deadline')
                time.sleep(2)
        (job/'acwm_capabilities.json').write_text(json.dumps(cap,indent=2,default=str)+'\n')
        py='python3'
        if a.qualification_command:command=json.loads(a.qualification_command.read_text())
        else:command=[py,'-u','-m','pyrualean_full.dataset_episode','--name',a.name,'--case-spec',str(a.case_spec),'--condition','optional',
            '--acwm-config',str(a.client_config),'--output-root',str(a.output_root),'--resource-split',a.resource_split]
        child=start(command,'episode.log' if a.case_spec else 'qualification.log')
        while child.poll() is None:
            if service and service.poll() is not None:raise RuntimeError('ACWM exited; preserve partial episode and diagnose')
            time.sleep(2)
        return child.returncode
    finally:
        for child,log in reversed(children):
            if child.poll() is None:
                child.terminate()
                try:child.wait(timeout=20)
                except subprocess.TimeoutExpired:child.kill();child.wait(timeout=10)
            log.close()

if __name__=='__main__':raise SystemExit(main())
