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

from .gateway import DEFAULT_RUN
from .planning import plain


@contextmanager
def simulator(out, *, case_index=0, gpu=0, boot_timeout=300, _prepared=False):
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
    for name,path in [("integration",source),("PyRUA-Lean",source/"PyRUA-Lean"),("XPolicyLab",source/"XPolicyLab")]:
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
        cache=Path("./runs/caches")/out.name
        cache.mkdir(parents=True,exist_ok=False)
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
    os.environ.update(CUDA_VISIBLE_DEVICES=str(gpu),ROBODOJO_MAX_BASH_RETRIES="1",OMNI_KIT_ACCEPT_EULA="YES")
    try:
        toolkit,daemons=host.boot(host.Cell("arx_x5",case["member"]["task"],0,cuda_device=gpu),out,
                                 env_only=True,source_root=str(source),xpolicylab_root=str(source/"XPolicyLab"),
                                 boot_timeout_s=boot_timeout,depth=False)
        yield toolkit
    finally:
        if toolkit is not None:
            try:toolkit.conclude()
            except Exception:pass
        for daemon in reversed(daemons):
            try:daemon.stop()
            except Exception:pass
        host.lay_out,host.only_layout=original_stage,original_only
