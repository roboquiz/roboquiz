"""Offline native URDF FK binding from audited joint telemetry (reference side only)."""
from pathlib import Path
import json,xml.etree.ElementTree as ET,importlib.util
from .artifacts import checked,load,read,ref,write,empty_output

class OfflineFK:
    def __init__(self,urdf,config):
        import numpy as np
        self.np=np;self.cfg=config
        tree=ET.parse(urdf).getroot();parents={j.find("child").get("link"):j for j in tree.findall("joint")}
        link=config["ee_link"];self.chain=[]
        while link!=config["base_link"]:
            j=parents[link];self.chain.append(j);link=j.find("parent").get("link")
        self.chain.reverse()
    def __call__(self,q,base):
        from scipy.spatial.transform import Rotation
        np=self.np;q=np.asarray(q);base=np.asarray(base)
        names=self.cfg["arm_joints_name"]+self.cfg["gripper_joints_name"];values=dict(zip(names,q))
        t=np.eye(4);t[:3,3]=base[:3];t[:3,:3]=Rotation.from_quat(base[[4,5,6,3]]).as_matrix()
        for j in self.chain:
            o=j.find("origin");attr={} if o is None else o.attrib
            a=np.eye(4);a[:3,3]=np.fromstring(attr.get("xyz","0 0 0"),sep=" ")
            a[:3,:3]=Rotation.from_euler("xyz",np.fromstring(attr.get("rpy","0 0 0"),sep=" ")).as_matrix()
            kind=j.get("type")
            if kind!="fixed":
                v=values[j.get("name")];axis=np.fromstring(j.find("axis").get("xyz"),sep=" ")
                if kind in ["continuous","revolute"]:a[:3,:3]=a[:3,:3]@Rotation.from_rotvec(v*axis).as_matrix()
                elif kind=="prismatic":a[:3,3]+=a[:3,:3]@(axis*v)
                else:raise ValueError(kind)
            t=t@a
        t[:3,:3]=t[:3,:3]@np.asarray(self.cfg["delta_matrix"])
        return np.r_[t[:3,3],Rotation.from_matrix(t[:3,:3]).as_quat()[[3,0,1,2]]]

def bind(config,replay,output,action_adapter):
    import numpy as np,h5py,yaml
    from scipy.spatial.transform import Rotation
    from PIL import Image
    out=empty_output(output);cfg=read(config);d=Path(replay);r=read(d/"result.json")
    assert r["pipeline_execution"]=="PASS";load(r["config"]);checked(r["rgb"])
    robot=Path(cfg["runtime_repo"])/"Assets/Robots/x5"
    robotcfg=yaml.safe_load((robot/"robot_config.yml").read_text())
    fk=OfflineFK(robot/robotcfg["urdf_path"],robotcfg)
    errors=[]
    with h5py.File(checked(cfg["bindings"]["hdf5"]),"r") as f:
        for arm in cfg["arms"]:
            q=np.concatenate([f["state/"+arm+"_joint_state"][:],f["state/"+arm.replace("_arm","_ee")+"_joint_state"][:]],axis=1)
            base=f["state/"+arm+"_base_pose"][:];gt=f["state/"+arm+"_ee_pose_world"][:]
            calc=np.stack([fk(x,b) for x,b in zip(q,base)])
            pos=np.linalg.norm(calc[:,:3]-gt[:,:3],axis=1)
            rot=(Rotation.from_quat(calc[:,[4,5,6,3]]).inv()*Rotation.from_quat(gt[:,[4,5,6,3]])).magnitude()
            errors.append({"arm":arm,"samples":len(q),"maximum_position_error_m":float(pos.max()),"maximum_rotation_error_rad":float(rot.max())})
    # Same native calibration tolerances as the frozen live JointToEEFBinder.
    assert max(x["maximum_position_error_m"] for x in errors)<.003,errors
    assert max(x["maximum_rotation_error_rad"] for x in errors)<.02,errors
    states=[read(d/"initial_state.json")["robot"]]+read(d/"observed_states.json")
    applied=read(d/"applied_commands.json");assert len(states)==49 and len(applied)==2880
    current=[];target=[];grip=[]
    low,high=robotcfg["gripper_scale"]
    for k in range(48):
        c=[];t=[];g=[]
        for arm in cfg["arms"]:
            state=states[k][arm];base=np.asarray(state["root_state"])[0,:7]
            actual=np.asarray(state["q"])[0];command=np.asarray(applied[(k+1)*60-1][arm])[0]
            c.append(fk(actual,base));t.append(fk(command,base))
            width=(command[6]-low)/(high-low)
            if robotcfg["gripper_move"]["sign"]==-1:width=1-width
            assert -1e-6<=width<=1+1e-6,width
            g.append(width)
        current.append(c);target.append(t);grip.append(g)
    current=np.asarray(current);target=np.asarray(target);grip=np.asarray(grip)
    spec=importlib.util.spec_from_file_location("frozen_cosmos_action_adapter",action_adapter);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    actions=module.dual_arm_command_to_cosmos(current[:,0],target[:,0],grip[:,0],current[:,1],target[:,1],grip[:,1],motion_scale=1,invert_gripper=False)
    assert actions.shape==(48,14) and actions.dtype==np.float32 and np.isfinite(actions).all()
    np.save(out/"native_actions.npy",actions);np.savez_compressed(out/"eef_binding.npz",current=current,target=target,gripper=grip)
    raw=np.load(checked(r["rgb"]),allow_pickle=False);np.savez_compressed(out/"initial_observation.npz",**{k:raw[k][0] for k in raw.files})
    video=np.stack([np.asarray(Image.fromarray(f).resize((320,256),Image.Resampling.BILINEAR)) for f in raw["cam_head"]])
    np.save(out/"reference_cam_head.npy",video)
    result={"pipeline_execution":"PASS","scope":"URDF calibrated on native source states; telemetry FK reconstruction, no new replay",
        "source_result":ref(d/"result.json"),"action_adapter":ref(action_adapter),"urdf":ref(robot/robotcfg["urdf_path"]),"robot_config":ref(robot/"robot_config.yml"),
        "calibration":errors,"robot_state":ref(d/"observed_states.json"),"actual_target":ref(d/"applied_commands.json"),"initial_state":ref(d/"initial_state.json"),
        "actions":ref(out/"native_actions.npy"),"reference":ref(out/"reference_cam_head.npy"),"initial":ref(out/"initial_observation.npz"),
        "physical_time":r["physical_time"],"seed":2027,"future_gt_used":False,"frames":49,"chunks":6,
        "action_binding":"state at physics60*k to actual command target at60*(k+1)-1; native normalized applied gripper; frozen Cosmos conversion scale1",
        "gripper_range":[float(grip.min()),float(grip.max())],"privileged_state_to_prediction_reader":False}
    write(out/"binding.json",result);return {"pipeline_execution":"PASS","calibration":errors,"gripper_range":result["gripper_range"]}
def main():
    import argparse
    p=argparse.ArgumentParser()
    for k in ["config","replay","output","action-adapter"]:p.add_argument("--"+k,required=True)
    a=vars(p.parse_args());print(json.dumps(bind(**a)))
