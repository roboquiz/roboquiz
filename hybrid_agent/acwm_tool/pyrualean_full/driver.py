"""Sequential, resumable full-episode schedule with owned ACWM lifecycle."""
import argparse,fcntl,json,os,signal,subprocess,sys,time,traceback,urllib.request,urllib.error
from pathlib import Path
from .config import PYRUA_LEAN_ROOT,ROOT,RUN,JOB,TORCH_OVERLAY,GPU_UUID,WINDOWS
from .resources import check_budget

WM_PY='./envs/wm_python'
SIM_PY='python3'

def save(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')

class Service:
    def __init__(self,split):self.split=split;self.process=None;self.started=None;self.attempt=None
    def stop(self):
        if self.process and self.process.poll() is None:
            os.killpg(self.process.pid,signal.SIGTERM)
            try:self.process.wait(timeout=90)
            except subprocess.TimeoutExpired:os.killpg(self.process.pid,signal.SIGKILL);self.process.wait()
        self.process=None
    def ensure(self):
        if self.process and self.process.poll() is None and time.time()-self.started<8600:return
        self.stop();check_budget(self.split)
        self.attempt=f'service_{self.split}_{int(time.time())}'
        log=(RUN/'processes'/(self.attempt+'.stdout.log')).open('xb')
        env=os.environ.copy();env['PYTHONPATH']=str(TORCH_OVERLAY)+':'+str(ROOT);env['PYTHONUNBUFFERED']='1'
        self.started=time.time()
        self.process=subprocess.Popen([WM_PY,'-u','-m','pyrualean_full.service','--split',self.split,'--attempt',self.attempt],
            cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        deadline=time.time()+600
        while time.time()<deadline:
            if self.process.poll() is not None:raise RuntimeError('Owned WM service failed; preserve '+self.attempt)
            ready=RUN/'service_attempts'/self.attempt/'ready.json'
            if ready.exists():
                try:
                    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open('http://127.0.0.1:19391',timeout=5) as r:
                        if json.load(r).get('ready'):return
                except urllib.error.URLError:pass # ready manifest precedes the HTTP bind by a few instructions.
            time.sleep(2)
        raise RuntimeError('Owned WM service boot timeout')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--split',choices=['development','test'],required=True)
    parser.add_argument('--name',required=True);parser.add_argument('--accepted',type=Path)
    parser.add_argument('--limit',type=int);args=parser.parse_args()
    if Path(args.name).name!=args.name:raise RuntimeError('Single run directory name required')
    out=RUN/'drivers'/args.name;out.mkdir(parents=True,exist_ok=False)
    lock=(JOB/'driver.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if args.split=='test' and not (RUN/'protocol_frozen.json').exists():raise RuntimeError('Formal protocol not frozen')
    schedule=[a for a in json.loads((RUN/'schedule.json').read_text()) if a['split']==args.split]
    accepted=json.loads(args.accepted.read_text()) if args.accepted else {}
    for assignment,name in accepted.items():
        a=json.loads((RUN/'episodes'/name/'episode_result.json').read_text())
        if a['status']!='COMPLETE_EPISODE':raise RuntimeError('Preaccepted run lacks complete native verdict')
        expected=next(x for x in schedule if x['assignment_id']==assignment)
        if a['condition']!=expected['condition'] or a['case_key']!=expected['case_key']:raise RuntimeError('Acceptance mismatch')
    progress=dict(split=args.split,driver_pid=os.getpid(),started_unix=time.time(),accepted=accepted,attempts=[],status='RUNNING')
    save(out/'progress.json',progress);service=Service(args.split);count=0
    try:
        for a in schedule:
            if a['assignment_id'] in accepted:continue
            if args.limit is not None and count>=args.limit:break
            check_budget(args.split)
            if WINDOWS[a['condition']]:
                service.ensure()
                if args.split=='development' and not (RUN/'qualification/real_multiwindow.json').exists():
                    from .qualify import qualify_multiwindow
                    qualify_multiwindow(service.attempt)
            name=args.name+'_'+a['assignment_id']
            env=os.environ.copy();env['PYTHONPATH']=str(PYRUA_LEAN_ROOT/'src')+':'+str(ROOT)
            log=(out/(name+'.supervisor.log')).open('xb')
            started=time.time()
            process=subprocess.Popen([SIM_PY,'-u','-m','pyrualean_full.supervise','--name',name,'--case-key',a['case_key'],'--condition',a['condition']],
                cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            progress['active']=dict(assignment=a,name=name,supervisor_pid=process.pid,started_unix=started);save(out/'progress.json',progress)
            process.wait()
            p=RUN/'episodes'/name/'episode_result.json';result=json.loads(p.read_text()) if p.exists() else {'status':'NO_RESULT'}
            progress['attempts'].append(dict(assignment=a,name=name,status=result['status'],native_success=result.get('native_success'),returncode=process.returncode,wall_s=time.time()-started))
            progress['active']=None;save(out/'progress.json',progress)
            if result['status'] not in ('COMPLETE_EPISODE','EPISODE_TIMEOUT'):
                raise RuntimeError('Engineering/provider failure requires evidence-based repair before schedule resumes: '+name)
            accepted[a['assignment_id']]=name;count+=1;progress['accepted']=accepted;save(out/'progress.json',progress)
            print(json.dumps(progress['attempts'][-1]),flush=True)
        progress['status']='COMPLETE_PHASE' if len(accepted)==len(schedule) else 'PARTIAL_PHASE_LIMIT'
    except BaseException as exc:
        progress.update(status='NEEDS_ENGINEERING_REVIEW',error=type(exc).__name__+': '+str(exc),traceback=traceback.format_exc());raise
    finally:
        service.stop();progress['ended_unix']=time.time();save(out/'progress.json',progress)
        fcntl.flock(lock,fcntl.LOCK_UN)

if __name__=='__main__':main()
