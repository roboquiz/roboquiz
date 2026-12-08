"""Complete native code-cell episode; horizon toolkit is installed at this same entry."""
import argparse,fcntl,json,os,signal,socket,subprocess,time,traceback
from pathlib import Path

from pyrualean._backend import Ledger
from pyrualean.arms import ArmToolkit
from pyrualean.robots import get_adapter
from pyrualean.openai_runtime import run_openai_agent
from pyrualean.hosts import xpolicylab_robodojo as host
from pyrualean.hosts.robodojo_native import NativeBackend

from .config import *
from .sim import simulator
from .transport import AuditedTransport
from .resources import check_budget
from .toolkit import HorizonToolkit,ReviewBackend,NOTES
from .context import ContextToolkit
from .profiles import DEFAULT_PROFILE,PROFILES,resolve_profile,runtime_options,episode_prompt,policy_remaining


def save(path,data):
    Path(path).write_text(json.dumps(data,indent=2,ensure_ascii=False,default=str)+"\n")


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--name")
    parser.add_argument("--case-key");parser.add_argument("--condition",choices=CONDITIONS,required=True)
    parser.add_argument('--profile',choices=PROFILES,default=DEFAULT_PROFILE)
    parser.add_argument('--print-config',action='store_true',help='Print resolved settings without credentials, API calls, GPU admission or simulator startup')
    parser.add_argument('--provider',choices=['gateway','openai'])
    parser.add_argument('--model');parser.add_argument('--https-proxy')
    parser.add_argument('--reasoning-effort',choices=['low','medium','high'])
    args=parser.parse_args()
    profile=resolve_profile(args.profile,provider=args.provider,model=args.model,reasoning_effort=args.reasoning_effort)
    args.provider=profile['provider'];args.model=profile['model'];args.reasoning_effort=profile['reasoning_effort']
    if args.print_config:
        print(json.dumps(dict(profile=profile,condition=args.condition,
            research_extensions=[] if args.condition=='native' else ['three candidates','score-only deterministic selection','bounded execution slices','current real-only evidence' if args.condition=='none' else 'forecast evidence'],
            cumulative_budget_reset=False,paid_calls=0),ensure_ascii=False,indent=2));return 0
    if args.name is None or args.case_key is None:parser.error('--name and --case-key are required for execution')
    if Path(args.name).name!=args.name or args.name in (".",".."):parser.error("Use a new single directory name")
    cases=json.loads((RUN/"sample_manifest.json").read_text())["cases"]
    index=next(i for i,c in enumerate(cases) if c["case_key"]==args.case_key);case=cases[index]
    if args.provider=='openai' and case['split']!='development':raise RuntimeError('OpenAI preliminary study cannot access heldout cases')
    model=(args.model or 'gpt-6.1-sol') if args.provider=='openai' else MODEL
    check_budget(case["split"])
    if case["split"]=="test":
        from .protocol import verify_frozen
        verify_frozen()
    out=RUN/"episodes"/args.name;out.mkdir(parents=True,exist_ok=False)
    resources=RUN/"resource_sessions";resources.mkdir(exist_ok=True)
    lock=(JOB/"episode.lock").open("a+");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    gpu_lock=open("/tmp/idle-gpu-"+GPU_UUID+".lock","a+")
    inventory=subprocess.check_output(["nvidia-smi","--id="+GPU_UUID,"--query-gpu=uuid,memory.used","--format=csv,noheader,nounits"],text=True).strip()
    uuid,memory=[s.strip() for s in inventory.split(",")]
    compute=subprocess.check_output(["nvidia-smi","--id="+GPU_UUID,"--query-compute-apps=pid","--format=csv,noheader"],text=True).strip()
    service=None
    current=RUN/"acwm_current.json"
    if current.exists():
        record=json.loads(current.read_text())
        try:
            command=Path(f"/proc/{record['pid']}/cmdline").read_bytes()
            if b"pyrualean_full.service" in command and record["gpu_uuid"]==GPU_UUID and record["split"]==case["split"]:
                service=record
        except OSError:pass
    if uuid!=GPU_UUID:raise RuntimeError("GPU identity mismatch")
    if service:
        if len(compute.splitlines())!=1:raise RuntimeError("Unexpected GPU process beside owned ACWM service")
    else:
        fcntl.flock(gpu_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if compute or int(memory)>512:raise RuntimeError("Allocated GPU not idle for episode admission")
    started=time.time();save(resources/(args.name+".start.json"),dict(started_unix=started,pid=os.getpid(),gpu_uuid=uuid,host=socket.gethostname(),split=case["split"],inventory=inventory))
    summary=dict(status="BOOT_ERROR",name=args.name,condition=args.condition,case_key=args.case_key,split=case["split"],
        native_success=None,full_episode=True,short_smoke=False,inference_mode='reasoning_'+args.reasoning_effort if args.provider=='openai' else THINKING_MODE,
        provider=args.provider,requested_model=model,reasoning_effort=args.reasoning_effort,episode_profile=profile,
        execution_prefix_max=None if args.condition=='native' else EXEC_PREFIX,
        context_policy="native_full_prompt_and_unabridged_history" if profile['history']=='full' else "compact_native_API_with_api_help; persistent_session_summary; last_3_assistant_turns; initial_and_recent_real_images; active_preview_pinned")
    class EpisodeDeadline(RuntimeError):pass
    def interrupted(*_):raise EpisodeDeadline("Owned episode watchdog deadline")
    signal.signal(signal.SIGTERM,interrupted)
    toolkit=None;transport=None;oldcwd=Path.cwd()
    try:
        with simulator(out,case_index=index,gpu=0,boot_timeout=600,_prepared=True) as toolkit:
            summary["startup_s"]=time.time()-started;summary["status"]="RUNNING"
            if os.environ.get('PYRUALEAN_DEVICE_IDENTITY'):
                from .leased_entry import verify_torch_device
                summary['runtime_cuda_identity']=verify_torch_device()
            backend=(NativeBackend if args.condition=="native" else ReviewBackend)(toolkit);adapter=get_adapter("robodojo_xpl_rgb")
            cell=host.Cell("arx_x5",case["member"]["task"],0,cuda_device=0)
            card=adapter.host_module().dump_card(toolkit,cell,out)
            ledger=Ledger();robo=adapter.robot_cls(backend,ledger=ledger,primitives=profile['primitives'])
            workspace=out/"workspace";workspace.mkdir()
            remaining=policy_remaining(profile,started,time.time())
            options=dict(arm="cells",workspace=workspace,program_timeout_s=remaining,images=profile['images'],feedback=profile['feedback'],max_turns=profile['python_cells'])
            native_arm=ArmToolkit if profile['prompt']=='upstream_full' else ContextToolkit
            arm=native_arm(robo,**options) if args.condition=="native" else HorizonToolkit(robo,**options,native_toolkit=toolkit,condition=args.condition,out=out)
            prompt=episode_prompt(card,adapter,profile)
            prompt_template=episode_prompt(card,adapter,profile,include_card=False)
            if args.condition!="native":prompt+="\n"+NOTES
            if args.condition!="native":prompt_template+="\n"+NOTES
            (out/"prompt.txt").write_text(prompt)
            (out/'prompt_template.txt').write_text(prompt_template)
            import hashlib
            summary['prompt_template_sha256']=hashlib.sha256(prompt_template.encode()).hexdigest()
            summary['tools_schema_sha256']=hashlib.sha256(json.dumps(arm.get_tools_spec(),sort_keys=True).encode()).hexdigest()
            from .validation import policy_contract
            summary['shared_policy']=policy_contract(reasoning_effort=args.reasoning_effort,episode_profile=profile,condition=args.condition)
            profile_file=RUN/'preliminary_protocol_frozen_v2.json'
            if profile_file.exists():
                frozen_profile=json.loads(profile_file.read_text())
                recovery_file=RUN/'preliminary_recovery_attempts_v2.json'
                recovery=json.loads(recovery_file.read_text()) if recovery_file.exists() else {}
                if args.name in frozen_profile['episode_names'].values() or args.name in recovery:
                    for key in ('prompt_template_sha256','tools_schema_sha256','shared_policy','requested_model','reasoning_effort','case_key'):
                        if summary.get(key)!=frozen_profile[key]:raise RuntimeError('Preliminary comparison configuration mismatch: '+key)
            if args.provider=='openai':
                from .openai_transport import OpenAITransport,OPENAI_ROOT
                transport=OpenAITransport(out/'requests',split=case['split'],purpose='openai_development_episode',
                    model=model,https_proxy=args.https_proxy,persistent_http=True,reasoning_effort=args.reasoning_effort,cache_static_prompt=profile['cache_static_prompt'],
                    episode_request_limit=profile['episode_requests'],history_policy=profile['history'],http_timeout_cap_s=profile['http_timeout_cap_s'],transport_envelope=profile['transport_envelope'],
                    parallel_tool_calls=profile['parallel_tool_calls'],cache_policy=profile['cache_policy'])
                summary['operational_transport']=dict(static_instruction_cache=profile['cache_static_prompt'],metadata_warmup_attempts=2,
                    note='Cache markers do not change visible instructions or images. Earlier accepted runs were uncached and uncensored; do not attribute latency/cost differences solely to ACWM.')
                endpoint=OPENAI_ROOT+'/chat/completions';extra_body={'reasoning_effort':args.reasoning_effort}
                # Warm up the one persistent HTTPS connection before the first model call.
                # Metadata-only failures do not consume a generation; preserve both attempts.
                for attempt in range(2):
                    try:transport._post('/models',{},120,'model_registry',method='GET');break
                    except RuntimeError:
                        if attempt:raise
                        time.sleep(1)
            else:
                transport=AuditedTransport(out/'requests',split=case['split'])
                endpoint=ENDPOINT;extra_body={'reasoning_effort':'low','thinking':{'type':THINKING_MODE}}
            os.chdir(workspace)
            remaining=policy_remaining(profile,started,time.time())
            policy_started=time.time();summary['policy_started_unix']=policy_started
            save(out/'episode_profile.json',profile)
            run_options=runtime_options(profile)
            run_options['extra_body']=extra_body
            generation=run_openai_agent(prompt,list(card.images.values()),arm,model=model,
                base_url=endpoint,api_key=None,max_turns=profile['python_cells'],budget_s=remaining,out_dir=out,
                **run_options,transport=transport,on_timeout=lambda:robo._stop_episode("timeout"),
                should_stop=backend.episode_over)
            summary['policy_wall_s']=time.time()-policy_started
            summary.update(generation=generation,finish=arm.finish,cell_turns=len(arm.turns),
                native_actions=backend.env_steps(),api_requests=transport.requests)
            save(out/"tool_turns.json",arm.turns)
            toolkit.conclude()
            summary["native_success"]=toolkit.solved();summary["native_episode_over"]=toolkit.episode_over()
            summary["episode_request_limit_hit"]=transport.episode_limit_hit
            summary["status"]="PROVIDER_ERROR" if generation.get("status")=="error" and not transport.episode_limit_hit else "COMPLETE_EPISODE"
            summary["method_effectiveness_claimed"]=False
    except Exception as exc:
        summary.update(status="ENGINEERING_ERROR" if summary["status"]=="RUNNING" else summary["status"],
            error=type(exc).__name__+": "+str(exc),traceback=traceback.format_exc())
        if isinstance(exc,EpisodeDeadline):
            summary["status"]="EPISODE_TIMEOUT" if "startup_s" in summary else "BOOT_TIMEOUT"
            if toolkit is not None and toolkit.episode_over():summary["native_success"]=toolkit.solved()
    finally:
        if transport is not None and hasattr(transport,'close'):transport.close()
        os.chdir(oldcwd)
        summary["wall_s"]=time.time()-started;save(out/"episode_result.json",summary)
        save(resources/(args.name+".release.json"),dict(ended_unix=time.time(),elapsed_gpu_seconds=time.time()-started,gpu_uuid=uuid,pid=os.getpid()))
        fcntl.flock(gpu_lock,fcntl.LOCK_UN);gpu_lock.close();fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
    print(json.dumps({k:v for k,v in summary.items() if k not in ("generation","traceback")}),flush=True)
    return 0 if summary["status"]=="COMPLETE_EPISODE" else 1


if __name__=="__main__":raise SystemExit(main())
