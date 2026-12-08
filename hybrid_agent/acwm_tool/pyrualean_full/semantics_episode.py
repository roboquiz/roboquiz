"""Native-semantics candidate harness on fixed canonical layouts."""
import argparse,difflib,hashlib,importlib.util,json,os,subprocess,time
from pathlib import Path
import yaml
R=Path('.')
RUN=Path('./runs/evaluation')
OLD=Path('./runs/evaluation')
def save(p,x): p.write_text(json.dumps(x,indent=2,ensure_ascii=False,default=str)+'\n')
def main():
 p=argparse.ArgumentParser();p.add_argument('--layout',type=int,required=True);p.add_argument('--name',required=True);p.add_argument('--condition',choices=['none','adaptive'],required=True);a=p.parse_args()
 out=RUN/'episodes'/a.name
 from pyrualean_full.resources import check_budget
 check_budget('development')
 from .a800_runtime import runtime_probe,stage_patches,install_render_gate
 runtime_probe(out)
 install_render_gate()
 from pyrualean_full.leased_entry import verify_torch_device
 identity=verify_torch_device()
 from pyrualean.hosts import xpolicylab_robodojo as host
 from pyrualean.play import play_episode
 import pyrualean.play as play_module
 from pyrualean.hosts import xpolicylab_robodojo_rgb as rgb_host
 from .native_harness import NativeHorizonToolkit,ReviewBackend,NOTES
 from .motion_audit import install as install_motion_audit
 # Only the tested policy interface changes; same native simulator and task inputs.
 rgb_host.make_backend=lambda toolkit:ReviewBackend(toolkit)
 native_prompt=play_module.build_prompt
 play_module.build_prompt=lambda *args,**kwargs:native_prompt(*args,**kwargs)+'\n'+NOTES
 def candidate_arm(robo,*args,**kwargs):
  native=robo._backend.toolkit
  install_motion_audit(native,out)
  return NativeHorizonToolkit(robo,*args,native_toolkit=native,condition=a.condition,out=out,**kwargs)
 play_module.ArmToolkit=candidate_arm
 from pyrualean_full.config import PYRUA_LEAN_ROOT, SIMULATOR_ROOT
 from pyrualean_full.openai_transport import OpenAITransport,OPENAI_ROOT
 # RoboExam integrates pyrua_lean directly in tree
 # In-tree pyrua_lean
 original_stage=host.lay_out
 def stage(bench,source,xpolicylab,**options):
  result=original_stage(bench,source,xpolicylab,**options)
  changes={}
  def change(path,text):
   before=path.read_text();path.write_text(text)
   changes[str(path.relative_to(bench))]=dict(before_sha256=hashlib.sha256(before.encode()).hexdigest(),after_sha256=hashlib.sha256(text.encode()).hexdigest(),diff=''.join(difflib.unified_diff(before.splitlines(True),text.splitlines(True))))
  # Serial evaluation has one active environment; no physics parameters change.
  path=bench/'env_cfg/sim/sim_config.yml';cfg=yaml.safe_load(path.read_text());cfg['scene']['num_envs']=1
  change(path,yaml.safe_dump(cfg,sort_keys=False))
  lab=Path(importlib.util.find_spec('isaaclab').origin).resolve().parents[3]
  exp_src=lab/'apps/isaaclab.python.kit';text=exp_src.read_text()
  expected='"isaacsim.asset.importer.urdf" = {version = "2.4.31", exact = true}'
  assert text.count(expected)==1
  exp=out/'isaaclab.clean.kit';exp.write_text(text.replace(expected,expected.replace('2.4.31','2.4.30')).replace('${app}',str(exp_src.parent)))
  cache=Path(os.environ['PYRUALEAN_SIMULATOR_CACHE']);cache.mkdir(parents=True,exist_ok=True)
  path=bench/'scripts/eval_policy.sh';text=path.read_text();assert text.count('KIT_ARGS=""')==1
  text=text.replace('KIT_ARGS=""',f'KIT_ARGS=" --/renderer/multiGpu/enabled=false --/renderer/activeGpu=0 --/physics/cudaDevice=0 --/crashreporter/enabled=false --portable-root {cache}/kit --/exts/omni.kit.registry.nucleus/cachePath={cache}/registry --/app/extensions/registryEnabled=false --/log/file={out}/kit.log"')
  text=text.replace('python -u src/eval_client/main.py',f'python -u src/eval_client/main.py --experience {exp}')
  change(path,text)
  # Expose the native physics clock required by the existing slice tracking audit.
  path=bench/'XPolicyLab/policy/PyRUA_Lean/deploy.py';text=path.read_text()
  assert text.count('    return info\n')==1
  text=text.replace('    return info\n', '    dt=float(task_env.sim.physics_dt)\n    info["simulation_time_s"]=float(task_env.sim._sim_step_counter)*dt\n    info["control_dt_s"]=float(task_env.obs_manager.collect_interval)*dt\n    info["physics_dt_s"]=dt\n    return info\n')
  change(path,text)
  for path,text in stage_patches(bench,out).items():change(path,text)
  # Confirm task, reward, camera, robot, layout loader and policy files remain exact copies.
  checks={}
  for directory in ['task','env','env_cfg','src','XPolicyLab/policy/PyRUA_Lean']:
   origin=(PYRUA_LEAN_ROOT/'integrations/xpolicylab/PyRUA_Lean') if directory.startswith('XPolicyLab') else R/directory
   for f in (bench/directory).rglob('*'):
    if not f.is_file() or '__pycache__' in f.parts:continue
    rel=str(f.relative_to(bench))
    if rel in changes:continue
    src=origin/f.relative_to(bench/directory)
    assert src.is_file() and src.read_bytes()==f.read_bytes(),rel
    checks[rel]=hashlib.sha256(f.read_bytes()).hexdigest()
  save(out/'operational_staging.json',dict(changes=changes,unchanged_files=checks,task_or_reward_patch=False,external_runtime_injection=False))
  return result
 host.lay_out=stage
 os.environ.update(PATH='python3'+os.environ['PATH'],CUDA_VISIBLE_DEVICES=os.environ['PYRUALEAN_CUDA_VISIBLE_DEVICES'],ROBODOJO_MAX_BASH_RETRIES='1',OMNI_KIT_ACCEPT_EULA='YES',SAM3_CHECKPOINT_PATH=str(OLD.parents[2]/'runtime/caches/pyrualean_acwm_full_20261102_v1/sam3.pt'))
 # Key stays in its existing 0600 file, never in the agent prompt or environment.
 transport=OpenAITransport(out/'requests',model='gpt-6.1-sol',purpose='openai_development_episode_native_semantics',https_proxy='http://127.0.0.1:19474',persistent_http=True,reasoning_effort='high',cache_static_prompt=False,episode_request_limit=None,history_policy='semantic_images',http_timeout_cap_s=None,transport_envelope='native',parallel_tool_calls=None,cache_policy='provider_default')
 started=time.time();resource=OLD/'resource_sessions';resource.mkdir(exist_ok=True)
 save(resource/(a.name+'.start.json'),dict(started_unix=started,pid=os.getpid(),gpu_uuid=os.environ['BENCHMARK_GPU_UUID'],split='development',phase='native_semantics_'+a.condition))
 try:
  result=play_episode(host.Cell('arx_x5','push_T',a.layout,cuda_device=0),out,arm='cells',model='gpt-6.1-sol',reasoning_effort='high',budget_s=5400,max_turns=100,images='on-demand',feedback='pure',guides=False,runtime='openai',robot='robodojo_xpl_rgb',primitives='no-vla',base_url=OPENAI_ROOT+'/chat/completions',boot_options=dict(source_root=str(R),xpolicylab_root=str(R/'XPolicyLab'),eval_seed=0,boot_timeout_s=600),openai_options=dict(transport=transport,max_tokens=8192,nudges=20,retries=10,request_timeout_s=900,tool_choice='auto',image_max_side=0,temperature=None,extra_body={'reasoning_effort':'high'}))
  save(out/'clean_entry_audit.json',dict(upstream_commit='20dbb21e823030077ff4ddd4463cb91e36277515',runtime_cuda_identity=identity,model='gpt-6.1-sol',reasoning_effort='high',api_requests=transport.requests,candidate_harness=True,action_slicing=False,acwm=a.condition=='adaptive',condition=a.condition,contract='pyrualean.native_complete_candidate.v2',history_compaction=False,image_only_retirement=True,episode_request_limit=None,source_entry='pyrualean.play.play_episode',wall_s=time.time()-started))
  print(json.dumps({k:result.get(k) for k in ['status','environment_success','finish','reason','env_steps','policy_wall_s']},default=str),flush=True)
  return 0 if result.get('status')!='error' else 1
 finally:
  transport.close();host.lay_out=original_stage
  save(resource/(a.name+'.release.json'),dict(ended_unix=time.time(),elapsed_gpu_seconds=time.time()-started,gpu_uuid=os.environ['BENCHMARK_GPU_UUID'],pid=os.getpid()))
if __name__=='__main__':raise SystemExit(main())
