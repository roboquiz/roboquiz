"""Run an owned PyRUA process under the existing server-wide single-GPU scheduler."""
import argparse,importlib.util,json,os,signal,subprocess,sys,time,traceback
from pathlib import Path

SCHEDULER=Path('./runs/caches')
VIEW=Path('.')

def pid1_safe_identity(original, log):
    def identity(pid=None):
        try:return original() if pid is None else original(pid)
        except PermissionError:
            if pid is None or int(pid)!=1 or os.getpid()==1:raise
            with Path(log).open('a') as f:
                f.write(json.dumps(dict(unix=time.time(),pid=1,signal_allowed=False,
                    reason='Unreadable PID1 platform ancestor; never an owned descendant'))+'\n')
            return None
    return identity

def bind_enumerated_descendant(lease, member, identity_reader, job):
    """Bind the enumerated identity; a verified exit is harmless, not a lease loss."""
    def vanished(stage):
        with (job/'vanished_descendants.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(at_unix=time.time(),identity=member,stage=stage,
                reason='Exact enumerated identity exited before binding; no PID substitution'))+'\n')
        return False
    if identity_reader(member['pid'])!=member:return vanished('before_bind')
    try:
        # Pass the exact scanned identity rather than resolving a potentially reused PID.
        lease.queue.mark_started(lease.job['job_id'],lease.lease['lease_id'],member)
    except ValueError as error:
        if str(error)!='child process identity is not live' or identity_reader(member['pid'])==member:raise
        return vanished('during_bind')
    return True


def main():
    p=argparse.ArgumentParser();p.add_argument('--request',required=True);a=p.parse_args();request=json.loads(Path(a.request).read_text())
    spec=importlib.util.spec_from_file_location('existing_pyrualean_gpu_queue',SCHEDULER);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
    m.verify_input_files(request)
    # This restarted container owns a different physical GPU from the old bmk
    # policy. Preserve that scheduler; use the same implementation and rules on
    # the currently allocated UUID only. Historical cumulative counters persist.
    platform_kind=os.environ.get('PYRUALEAN_PLATFORM')
    platform=platform_kind in ('aihc','bmk_oci')
    if platform:
        path=Path('./runs/jobs')
        spec=importlib.util.spec_from_file_location('qualified_aihc_scan',path);scan_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(scan_module)
        scan=scan_module.install(m,Path(request['job_log_dir']+'.platform_scan_exceptions.jsonl'))
        m.process_identity=pid1_safe_identity(m.process_identity,
            request['job_log_dir']+'.platform_anchor_exceptions.jsonl')
        queue=m.GPUQueue(os.environ['PYRUALEAN_GPU_QUEUE_ROOT'],process_scan=scan)
        _,complete=scan(request['job_id'],'preflight_no_lease')
        if not complete:raise RuntimeError('Unverifiable non-ancestor live process in allocated Pod')
    else:queue=m.GPUQueue(os.environ.get('PYRUALEAN_GPU_QUEUE_ROOT','./runs/jobs'))
    job=Path(request['job_log_dir']);job.mkdir(parents=True,exist_ok=False)
    result=dict(passed=False,request=a.request,started_unix=time.time())
    child=None;identity=None;registered=set()
    def stop(*_):raise KeyboardInterrupt('Owned resource runner terminated')
    signal.signal(signal.SIGTERM,stop)
    with queue.acquire(request) as lease:
        try:
            lease.preflight();lease.mark_started()
            from .accounting import RUN,check_budget,write_once
            check_budget(request['split'],request['runtime_limit_s'])
            sessions=RUN/'resource_sessions';sessions.mkdir(exist_ok=True)
            parent_session=sessions/(request['job_id']+'_parent.start.json')
            write_once(parent_session,dict(started_unix=time.time(),pid=os.getpid(),gpu_uuid=lease.lease['gpu_uuid'],split=request['split'],kind='allocated_parent',lease_id=lease.lease['lease_id']))
            (job/'lease.json').write_text(json.dumps(lease.lease,indent=2)+'\n')
            env=dict(os.environ,**lease.environment,CUDA_VISIBLE_DEVICES=lease.lease['gpu_uuid'],BENCHMARK_PHYSICAL_CUDA_DEVICE=str(lease.lease['gpu_index']),BENCHMARK_JOB_LOG_DIR=str(job),PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1')
            env.update(request.get('environment',{}))
            view=(Path(__file__).with_name('bmk_oci_device_view.py') if platform_kind=='bmk_oci' else
                  Path('./runs/jobs') if platform else VIEW)
            prefix=[] if platform else ['unshare','--mount','--propagation','private']
            command=[*prefix,sys.executable,str(view),'--gpu-uuid',lease.lease['gpu_uuid'],
                '--parent-mount-namespace',os.readlink('/proc/self/ns/mnt'),'--record',str(job/'gpu_device_view.json'),'--',
                sys.executable,'-m','pyrualean_full.leased_entry','--renderer-index','__RENDERER_GPU_INDEX__','--',*request['command']]
            with (job/'driver.log').open('x') as log:
                child=subprocess.Popen(command,cwd=request['working_directory'],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                lease.bind_child(child.pid);identity=m.process_identity(child.pid)
                (job/'child.json').write_text(json.dumps(dict(identity=identity,command=command),indent=2)+'\n')
                deadline=time.monotonic()+request['runtime_limit_s']
                while child.poll() is None:
                    lease.check()
                    live,complete=m.tagged_processes(lease.job['job_id'],lease.lease['lease_id'])
                    if not complete:raise RuntimeError('Cannot verify owned descendants')
                    for member in live:
                        key=(member['pid'],member.get('start_ticks'))
                        if key not in registered:
                            if bind_enumerated_descendant(lease,member,m.process_identity,job):registered.add(key)
                    (job/'owned_descendants.json').write_text(json.dumps(live,indent=2)+'\n')
                    if time.monotonic()>deadline:raise TimeoutError('Owned resource runner deadline')
                    time.sleep(2)
                result.update(returncode=child.returncode,passed=child.returncode==0)
        except BaseException:
            result['error']=traceback.format_exc()
            try:(job/'primary_failure_before_cleanup.json').write_text(json.dumps(result,indent=2)+'\n')
            except Exception:pass
        finally:
            if child is not None:
                m.stop_owned_group(child,identity,lease)
                child.wait(timeout=10)
                # Host daemons may create their own process groups; only exact tagged identities are signalled.
                for sig in (signal.SIGTERM,signal.SIGKILL):
                    live,complete=m.tagged_processes(lease.job['job_id'],lease.lease['lease_id'])
                    if not complete:raise RuntimeError('Cannot verify descendant cleanup; retaining lease')
                    for member in live:
                        if m.process_identity(member['pid'])==member:
                            try:os.kill(member['pid'],sig)
                            except ProcessLookupError:pass
                    if live:time.sleep(2)
                live,complete=m.tagged_processes(lease.job['job_id'],lease.lease['lease_id'])
                if live or not complete:raise RuntimeError('Owned descendants remain; retaining lease')
            # Only this exact lease's intervals can close, after owned
            # descendants have been verified stopped. No historical edits.
            from .accounting import RUN,write_once
            for start in (RUN/'resource_sessions').glob('*.start.json'):
                end=start.with_name(start.name.replace('.start.','.release.'))
                record=json.loads(start.read_text())
                if record.get('lease_id')==lease.lease['lease_id'] and not end.exists():
                    if record['gpu_uuid']!=lease.lease['gpu_uuid']:raise RuntimeError('Resource identity mismatch')
                    write_once(end,dict(pid=record['pid'],gpu_uuid=record['gpu_uuid'],ended_unix=time.time(),reason='All tagged descendants verified stopped by parent owner'))
            result['ended_unix']=time.time()
            # A successful process is execution acceptance, never a native task-success claim.
            result['native_task_success_claimed']=False
            lease.complete(result)
            (job/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
    return 0 if result['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
