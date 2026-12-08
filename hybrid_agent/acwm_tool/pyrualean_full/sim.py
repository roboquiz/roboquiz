"""Private RoboDojo source/config staging over the existing PyRUA bridge."""
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess

import yaml

from pyrualean.hosts import xpolicylab_robodojo as host

from .config import PYRUA_LEAN_ROOT, SIMULATOR_ROOT, RUN as DEFAULT_RUN, CACHE, SAM3
from pyrualean_acwm.planning import plain,nominal_ee20,measured_ee20,pose_errors
import numpy as np


@contextmanager
def simulator(out, *, case_index=0, gpu=0, boot_timeout=300, _prepared=False, env_only=False):
    source=Path(__file__).resolve().parents[1]
    out=Path(out)
    if _prepared:
        if not out.is_dir() or any(out.iterdir()):raise RuntimeError("Reserved attempt must be an empty directory")
    else:out.mkdir(parents=True,exist_ok=False)
    case=json.loads((DEFAULT_RUN/"sample_manifest.json").read_text())["cases"][case_index]
    inputs={}
    for name in ("layout","runtime"):
        path=Path(case[name]);actual=hashlib.sha256(path.read_bytes()).hexdigest()
        if actual!=case[name+"_sha256"]:raise RuntimeError("Frozen source input changed: "+name)
        inputs[name]=dict(path=str(path),sha256=actual)
    (out/"source_input_verification.json").write_text(json.dumps(inputs,indent=2)+"\n")
    versions={}
    for name,path in [("integration",source),("PyRUA-Lean",PYRUA_LEAN_ROOT),("XPolicyLab",source/"XPolicyLab")]:
        versions[name]=dict(commit=subprocess.check_output(["git","-C",str(path),"rev-parse","HEAD"],text=True).strip(),
            tracked_diff_sha256=hashlib.sha256(subprocess.check_output(["git","-C",str(path),"diff","HEAD","--"])).hexdigest())
    (out/"source_versions.json").write_text(json.dumps(versions,indent=2)+"\n")
    original_stage,original_only=host.lay_out,host.only_layout
    def stage(bench,root,xpolicylab,**options):
        result=original_stage(bench,root,xpolicylab,**options)
        runtime=json.loads(Path(case["runtime"]).read_text())
        top=yaml.safe_load((bench/"env_cfg/arx_x5.yml").read_text())
        for name in ("sim","scene","camera","robot"):
            cfg=runtime[name]
            if name=="sim":cfg.update(device="cuda:0",seed=[0]);cfg["scene"]["num_envs"]=1
            if name=="robot":
                for robot in cfg["robots"]:robot["need_planner"]=False
            (bench/"env_cfg"/name/(top["config"][name]+".yml")).write_text(yaml.safe_dump(cfg,sort_keys=False))
        (bench/"task/RoboDojo/config"/(case["member"]["task"]+".yml")).write_text(yaml.safe_dump(runtime["task_env"],sort_keys=False))
        seed=bench/"env/seed_manager/seed_manager.py"
        extension=f'''
def _acwm_init_eval(self,completed_layout_ids=None,abandoned_layout_ids=None):
    import hashlib,json
    from pathlib import Path
    path=Path({case["layout"]!r})
    actual=hashlib.sha256(path.read_bytes()).hexdigest()
    if actual!={case["layout_sha256"]!r}:raise RuntimeError("ACWM layout input changed")
    self.eval_seed=0
    self.seed_info={{0:{{"scene_layout":str(path)}}}}
    self.seed_list=[0]
    self.st_idx,self.ed_idx,self.idx,self.type=0,1,0,"eval"
    self._current_batch_seeds=None
    Path({str(out/"actual_layout_loading.json")!r}).write_text(json.dumps(dict(layout=str(path),sha256=actual,pid=os.getpid())))
SeedManager.init_eval=_acwm_init_eval
'''
        seed.write_text(seed.read_text()+extension)
        deploy=bench/"XPolicyLab/policy/PyRUA_Lean/deploy.py"
        text=deploy.read_text()
        text=text.replace('            obs = TASK_ENV.get_obs()\n',
                          '            obs = TASK_ENV.get_obs()\n'+f'            obs["instruction"] = {case["member"]["instruction"]!r}\n')
        text=text.replace('    return info\n','''    dt=float(task_env.sim.physics_dt)
    info["simulation_time_s"]=float(task_env.sim._sim_step_counter)*dt
    info["control_dt_s"]=float(task_env.obs_manager.collect_interval)*dt
    info["physics_dt_s"]=dt
    return info
''',1)
        deploy.write_text(text)
        # Diagnostic-only failure evidence; never included in policy observations.
        # Preserve the original predicate and its call order exactly.
        reward=bench/'env/reward_manager/reward_manager.py'
        reward.write_text(reward.read_text()+f'''
_acwm_original_mark_env_failed = RewardManager._mark_env_failed
def _acwm_audit_mark_env_failed(self, env_idx):
    try:
        import json,traceback
        from pathlib import Path
        _taken=getattr(self.env,"take_action_cnt",None)
        _event=dict(env_idx=int(env_idx),native_step=int(_taken[env_idx]) if _taken is not None else None,
            query_contract=repr(self.query_list[env_idx]),caller=traceback.format_stack(limit=4),
            audit_only=True,policy_observation_unchanged=True)
        with Path({str(out/'native_failure_events.jsonl')!r}).open("a") as _f:_f.write(json.dumps(_event)+"\\n")
    except Exception:
        pass
    return _acwm_original_mark_env_failed(self,env_idx)
RewardManager._mark_env_failed = _acwm_audit_mark_env_failed
''')
        cache=Path(os.environ.get('PYRUALEAN_SIMULATOR_CACHE',str(CACHE/"simulator_shared")))
        cache.mkdir(parents=True,exist_ok=True)
        lab=Path(importlib.util.find_spec("isaaclab").origin).resolve().parents[3]
        experience_source=lab/"apps/isaaclab.python.kit"
        text=experience_source.read_text()
        expected='"isaacsim.asset.importer.urdf" = {version = "2.4.31", exact = true}'
        if text.count(expected)!=1:raise RuntimeError("Unknown IsaacLab experience dependency")
        experience=out/"isaaclab.acwm.kit"
        experience.write_text(text.replace(expected,expected.replace("2.4.31","2.4.30")).replace("${app}",str(experience_source.parent)))
        launcher=bench/"scripts/eval_policy.sh"
        text=launcher.read_text().replace('KIT_ARGS=""',
             f'KIT_ARGS=" --/renderer/multiGpu/enabled=false --/renderer/activeGpu={gpu} --/physics/cudaDevice=0 --/crashreporter/enabled=false'
             f' --portable-root {cache}/kit --/exts/omni.kit.registry.nucleus/cachePath={cache}/registry'
             f' --/app/extensions/registryEnabled=false --/log/file={out}/kit.log"')
        text=text.replace('python -u src/eval_client/main.py',f'python -u src/eval_client/main.py --experience {experience}')
        launcher.write_text(text)
        (out/"case.json").write_text(json.dumps(case,indent=2)+"\n")
        return result
    host.lay_out=stage;host.only_layout=lambda *a,**k:Path(case["layout"])
    toolkit=None;daemons=[]
    os.environ.update(CUDA_VISIBLE_DEVICES=os.environ.get('PYRUALEAN_CUDA_VISIBLE_DEVICES',str(gpu)),ROBODOJO_MAX_BASH_RETRIES="1",OMNI_KIT_ACCEPT_EULA="YES",SAM3_CHECKPOINT_PATH=str(SAM3))
    try:
        toolkit,daemons=host.boot(host.Cell("arx_x5",case["member"]["task"],0,cuda_device=gpu),out,
                                 env_only=env_only,source_root=str(source),xpolicylab_root=str(source/"XPolicyLab"),
                                 boot_timeout_s=boot_timeout,depth=False)
        env=toolkit._primitives.env;original_step=env.step
        original_execute=toolkit.execute_tool
        def audited_tool(name,args):
            previous=getattr(toolkit,"_full_active_tool",None);toolkit._full_active_tool=name
            try:return original_execute(name,args)
            finally:toolkit._full_active_tool=previous
        toolkit.execute_tool=audited_tool
        def audited_step(action):
            before=dict(env.get_status());obs,reward,done,info=original_step(action);after=dict(env.get_status())
            row=np.asarray([*action["left_arm_joint_state"],action["left_ee_joint_state"][0],
                *action["right_arm_joint_state"],action["right_ee_joint_state"][0]],float)
            event=dict(native_action=row.tolist(),before=before,after=after,origin_tool=getattr(toolkit,"_full_active_tool",None),
                actual_joint_state={a:plain(obs["state"][a+"_arm_joint_state"]) for a in ("left","right")})
            if int(after.get("step",-1))==int(before.get("step",-1))+1:
                actual=measured_ee20(obs["state"],dict(left=float(row[6]),right=float(row[13])))
                nominal=nominal_ee20(row);position,angle=pose_errors(nominal,actual)
                event.update(actual_measured_ee20=actual.tolist(),nominal_ee20=nominal.tolist(),position_error_m=position,
                    rotation_error_deg=angle,actual_dt_s=after["simulation_time_s"]-before["simulation_time_s"],post_observation_available=True)
            else:event.update(post_observation_available=False,terminal=env.episode_over())
            with (out/"physical_trace.jsonl").open("a") as stream:stream.write(json.dumps(event)+"\n")
            return obs,reward,done,info
        env.step=audited_step
        yield toolkit
    finally:
        if toolkit is not None:
            try:toolkit.conclude()
            except Exception:pass
        for daemon in reversed(daemons):
            try:daemon.stop()
            except Exception:pass
        host.lay_out,host.only_layout=original_stage,original_only
