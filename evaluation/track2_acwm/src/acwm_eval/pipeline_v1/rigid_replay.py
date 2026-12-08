"""One reference-only rigid-scene replay using existing RoboDojo runtime.
No model, reader, policy, replanning, or object writes after start.
"""
import os,sys,json,time,traceback,argparse
from pathlib import Path
from .artifacts import checked,load,ref,write,empty_output,array_sha

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--config",required=True);ap.add_argument("--branch",required=True);ap.add_argument("--output",required=True)
    a=ap.parse_args();cfg=json.loads(Path(a.config).read_text());out=empty_output(a.output)
    write(out/"config.json",cfg)
    repo=Path(cfg["runtime_repo"]);sys.path.insert(0,str(repo))
    # Isaac Vulkan indices are physical; explicit single physical device, no masked-index ambiguity.
    inherited=os.environ.get("CUDA_VISIBLE_DEVICES");os.environ["CUDA_VISIBLE_DEVICES"]="2"
    os.environ["ACCEPT_EULA"]="Y";os.environ["PYTHONUNBUFFERED"]="1"
    write(out/"execution_environment.json",{"inherited_CUDA_VISIBLE_DEVICES":inherited,"Isaac_CUDA_VISIBLE_DEVICES":"2","sim_device":"cuda:0","active_gpu":2,"physics_gpu":0,"multi_gpu":False})
    for binding in cfg["bindings"].values():checked(binding)
    import h5py,numpy as np
    from isaaclab.app import AppLauncher
    args=argparse.Namespace(headless=True,enable_cameras=True,device="cuda:0",livestream=0,
                            experience=str(repo/"third_party/IsaacLab/apps/isaaclab.python.headless.rendering.kit"),
                            kit_args="--/log/file="+str(out/"kit.log")+" --enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera")
    original=AppLauncher._create_app
    def create(self):
        self._sim_app_config.update(active_gpu=2,physics_gpu=0,multi_gpu=False,limit_cpu_threads=15)
        return original(self)
    AppLauncher._create_app=create
    os.chdir(out)
    app=env=None
    try:
        app=AppLauncher(args).app
        import torch,carb
        from omegaconf import OmegaConf
        from task.RoboDojo.task_registry import load_task_class
        from env.robot_manager.control_manager import MetaControl
        def cpu(v):
            if hasattr(v,"detach"):v=v.detach().cpu().numpy()
            return np.asarray(v)
        resolved=OmegaConf.create(load(cfg["bindings"]["runtime"]))
        resolved.sim.device="cuda:0"
        _,cls=load_task_class(cfg["task"])
        env=cls(resolved,app)
        env.scene_manager.layout_manager.set_saved_layout(0,load(cfg["bindings"]["layout"]))
        env.reset(seed=[cfg["seed"]]);env.scene_manager.apply_saved_poses([0]);env.success=[True];env.end_flag=[False]
        stable,unstable=env.scene_manager.layout_manager.check_layout_stability(env,render=False)
        assert stable and not unstable,"layout unstable"
        env.robot_manager.set_origin_endpose();env.robot_manager.set_robot_init_state()
        for i in range(cfg["warmup_ticks"]):
            env.sim_step(render=False)
            if i%10==0:env.render()
        env.robot_manager.set_origin_endpose();env.robot_manager.set_robot_init_state()
        rm=env.robot_manager
        robots={arm:rm.get_robot_by_arm_name(arm) for arm in cfg["arms"]}
        entities={arm:rm.robot_key[rm.robot_list.index(robot)] for arm,robot in robots.items()}
        def state():
            return {arm:{"q":cpu(ent.data.joint_pos).tolist(),"qd":cpu(ent.data.joint_vel).tolist(),
                         "target":cpu(ent.data.joint_pos_target).tolist(),"root_state":cpu(ent.data.root_state_w).tolist()}
                    for arm,ent in entities.items()}
        manager=env.scene_manager.layout_manager
        original_pose=manager.get_instance_pose
        def cpu_pose(env_idx,label=None,inst_name=None,relative=True):
            name=inst_name or manager.get_instance_name(env_idx,label)
            if manager.instance_type_by_env[env_idx].get(name)=="geometry":
                obj=manager.get_scene_object(env_idx,name)
                pose=cpu(obj.get_state(is_relative=False)["root_pose"]).reshape(-1).copy()
                if relative:pose[:3]-=cpu(env.scene_manager.env_origins[env_idx]).reshape(-1)[:3]
                return pose[:3],pose[3:]
            p,q=original_pose(env_idx,label,inst_name,relative)
            return cpu(p).reshape(-1),cpu(q).reshape(-1)
        manager.get_instance_pose=cpu_pose
        def poses():
            result={}
            for label in cfg["object_labels"]:
                p,q=env.scene_manager.layout_manager.get_instance_pose(env_idx=0,label=label,relative=True)
                result[label]=np.concatenate([cpu(p).reshape(-1)[:3],cpu(q).reshape(-1)[:4]]).tolist()
            return result
        with h5py.File(checked(cfg["bindings"]["hdf5"]),"r") as f:
            controls={k:np.asarray(f["control/applied/"+k]) for k in f["control/applied"]}
            times=np.asarray(f["control/timeline/sim_time_seconds"])
            assert np.allclose(times,np.arange(len(times))*.004,rtol=0,atol=1e-9)
            initial_q={arm:np.asarray(f["state/"+arm+"_joint_state"][0]) for arm in robots}
        initial=poses();qerror={}
        for arm,robot in robots.items():
            actual=cpu(rm.get_joint(robot,[0])[0])
            qerror[arm]=float(np.max(np.abs(actual-initial_q[arm])))
        pose_error={label:float(np.linalg.norm(np.asarray(initial[label][:3])-cfg["initial_object_poses"][label][:3])) for label in initial}
        write(out/"initial_state.json",{"robot":state(),"objects":initial,"source_pose_error_m":pose_error,"source_joint_max_error":qerror,"physx_warmstart_serialized":False})
        assert max(pose_error.values())<=cfg["initial_pose_atol_m"],"source initial object mismatch"
        assert max(qerror.values())<=cfg["initial_q_atol"],"source initial robot mismatch"
        from pxr import UsdPhysics,PhysxSchema
        import omni.usd,omni.physics.tensors as tensors
        settings=carb.settings.get_settings();settings.set_bool("/physics/disableContactProcessing",False)
        stage=omni.usd.get_context().get_stage();robot_paths=[];object_paths=[]
        for prim in stage.Traverse():
            path=str(prim.GetPath())
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                if "/robot" in path.lower():robot_paths.append(path)
                elif any(path.startswith(prefix) for prefix in cfg["contact_object_prefixes"]):object_paths.append(path)
                else:continue
                PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr().Set(0.)
        assert robot_paths and len(object_paths)==len(cfg["dynamic_labels"]),str((robot_paths,object_paths))
        tv=tensors.create_simulation_view("torch");tv.set_subspace_roots("/")
        cv=tv.create_rigid_contact_view(object_paths,filter_patterns=[robot_paths for _ in object_paths],max_contact_data_count=8192)
        rcv=tv.create_rigid_contact_view(robot_paths,max_contact_data_count=8192)
        body=tv.create_rigid_body_view(object_paths)
        write(out/"contact_setup.json",{"robot_paths":robot_paths,"object_paths":object_paths,"disabled":settings.get("/physics/disableContactProcessing"),"dt":float(env.dt),"positive_control_required":True})
        def capture():
            env.render();images={}
            for i,name in enumerate(env.camera_manager.camera_names[0]):
                raw=env.capture_manager.tiled_cameras[i]._annotators["rgba"].get_data(device="cpu")
                if isinstance(raw,dict):raw=raw["data"]
                rgb=np.asarray(raw)
                if rgb.ndim==4:rgb=rgb[0]
                assert rgb.shape==(480,640,4) and rgb.dtype==np.uint8 and rgb.var()>0
                images[name]=rgb[:,:,:3].copy()
            return images
        env.reward_manager.init_state();env.run_reward()
        frames=[];object_trace=[];observed=[];contact=[]
        frames.append(capture());object_trace.append(poses())
        branch=cfg["branches"][a.branch]
        expected_ticks=cfg["horizon_ticks"];assert expected_ticks%60==0
        robot_limits={arm:cpu(ent.data.soft_joint_pos_limits).tolist() for arm,ent in entities.items()}
        write(out/"limits.json",robot_limits)
        requested=[];applied=[]
        for tick in range(expected_ticks):
            source=min(tick,len(times)-1)
            if branch.get("hold_after_tick") is not None:source=min(source,branch["hold_after_tick"]-1)
            command={}
            for arm,robot in robots.items():
                for component,name in [(arm,robot.arm_name),(arm.replace("_arm","_ee"),robot.gripper_name)]:
                    position=controls[component+"_joint_state"][source].copy()
                    velocity=controls[component+"_joint_velocity"][source].copy()
                    if component==cfg["perturbation"]["arm"] and branch.get("delta_rad",0) and cfg["perturbation"]["start_tick"]<=tick<cfg["perturbation"]["end_tick"]:
                        position[cfg["perturbation"]["joint_index"]]+=branch["delta_rad"]
                    command[rm.process_name(name)]={"position":position.tolist(),"velocity":velocity.tolist()}
            requested.append(command)
            before=int(env.sim._sim_step_counter);env.step([MetaControl(command)]);env.sim_step(render=False)
            assert int(env.sim._sim_step_counter)==before+1
            applied.append({arm:cpu(ent.data.joint_pos_target).tolist() for arm,ent in entities.items()})
            matrix=cpu(cv.get_contact_force_matrix(.004))
            assert matrix.shape==(len(object_paths),len(robot_paths),3) and np.isfinite(matrix).all()
            rnet=cpu(rcv.get_net_contact_forces(.004))
            assert rnet.shape==(len(robot_paths),3) and np.isfinite(rnet).all()
            other=rnet+matrix.sum(axis=0)
            contact.append({"max_robot_other_force_N":float(np.linalg.norm(other,axis=-1).max()),"robot_net_force_xyz_N":rnet.tolist(),"target_force_on_robot_xyz_N":(-matrix.sum(axis=0)).tolist(),"tick":tick,"physical_time":(tick+1)*.004,"max_robot_object_force_N":float(np.linalg.norm(matrix,axis=-1).max()),"object_transforms":cpu(body.get_transforms()).tolist(),"object_velocities":cpu(body.get_velocities()).tolist()})
            env.reward_manager.step([0])
            if (tick+1)%60==0:
                frames.append(capture());object_trace.append(poses());observed.append(state())
            if (tick+1)%600==0:print(json.dumps({"stage":"replay","tick":tick+1}),flush=True)
        reward=cpu(env.reward_manager.get_reward()).tolist()
        np.savez_compressed(out/"rgb.npz",**{name:np.stack([x[name] for x in frames]) for name in frames[0]})
        write(out/"requested_commands.json",requested);write(out/"applied_commands.json",applied)
        write(out/"observed_states.json",observed);write(out/"object_poses.json",object_trace)
        write(out/"contact.json",contact)
        report={"pipeline_execution":"PASS","task":cfg["task"],"branch":a.branch,"controls":expected_ticks,
                "frames":len(frames),"physical_time":(np.arange(len(frames))*.24).tolist(),"source_control_ticks":len(times),
                "real_hold_ticks":expected_ticks-len(times),"reward":reward,"env_success":env.success,
                "task_success":bool(reward[0]>=1 and env.success[0]),"new_predictions":0,
                "max_robot_object_force_N":max(x["max_robot_object_force_N"] for x in contact),
                "rgb":ref(out/"rgb.npz"),"config":ref(a.config),"complete_replay_noise_qualification":"REQUIRES_REPEAT"}
        write(out/"result.json",report);print(json.dumps(report),flush=True)
    except BaseException:
        write(out/"failure.json",{"traceback":traceback.format_exc()});raise
    finally:
        if env is not None:
            try:env.close()
            except Exception:pass
        if app is not None:
            try:app.close()
            except Exception:pass
