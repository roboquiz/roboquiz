"""Measured PhysX contact evidence for new7; no planned-motion or proximity flags."""
from __future__ import annotations
import gzip
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

SOURCE_ID="new7.physx_filtered_contacts.v2"
FORCE_N=.001
SEPARATION_M=.003
OPPOSITION_DOT=-.2
FILTERS=("left_finger0","left_finger1","right_finger0","right_finger1","table")

def array(v):
    if hasattr(v,"detach"): v=v.detach().cpu().numpy()
    elif hasattr(v,"numpy"): v=v.numpy()
    return np.asarray(v)

def pair_force(pair):
    n=np.asarray(pair["normal_world"],float)
    f=np.asarray(pair["normal_force_n"],float).reshape(-1)
    p=np.asarray(pair["point_world_m"],float)
    d=np.asarray(pair["separation_m"],float).reshape(-1)
    count=pair["count"]
    if count == 0 and n.size == 0 and p.size == 0:
        n,p=n.reshape(0,3),p.reshape(0,3)
    if (type(count) is not int or count<0 or n.shape!=(count,3) or p.shape!=(count,3)
            or f.shape!=(count,) or d.shape!=(count,)
            or not all(np.isfinite(x).all() for x in (n,f,p,d))):
        raise ValueError("invalid or incomplete raw contact pair")
    active=(np.abs(f)>=FORCE_N)&(d<=SEPARATION_M)
    if count and active.any() and np.max(np.abs(np.linalg.norm(n[active],axis=1)-1))>.01:
        raise ValueError("invalid active PhysX normal/normal-force convention: "+str(dict(
            count=count,minimum_force_n=float(f.min()),maximum_force_n=float(f.max()),
            normal_norms=np.linalg.norm(n,axis=1).tolist(),active=active.tolist())))
    # A cached zero-force patch has no force direction. It cannot establish
    # grasp/support; its raw contact count still conservatively blocks release.
    result=(n[active]*f[active,None]).sum(0)
    if "net_normal_force_world_n" in pair:
        net=np.asarray(pair["net_normal_force_world_n"],float)
        # Matrix includes even sub-threshold patches, so compare the full sum.
        full=(n*f[:,None]).sum(0)
        if net.shape!=(3,) or not np.isfinite(net).all() or np.linalg.norm(full-net)>max(.001,.01*np.linalg.norm(net)):
            raise ValueError("signed raw contact force does not match independent PhysX force matrix")
    return result

def derive_contact_state(raw):
    if raw.get("source_id")!=SOURCE_ID or raw.get("valid") is not True:
        raise ValueError("missing validated PhysX contact source")
    filter_keys=tuple(raw.get("filter_keys",FILTERS))
    if len(set(filter_keys))!=len(filter_keys) or not set(FILTERS).issubset(filter_keys):
        raise ValueError("raw contact filter identity incomplete")
    held,released,supported={},{},{}
    for label,row in raw["objects"].items():
        if set(row)!=set(filter_keys): raise ValueError("raw contact filters incomplete")
        force={key:pair_force(value) for key,value in row.items()}
        hands=[]
        for arm in ("left","right"):
            a,b=(force[arm+"_finger"+str(i)] for i in range(2))
            na,nb=np.linalg.norm(a),np.linalg.norm(b)
            if min(na,nb)>=FORCE_N and float(np.dot(a,b)/(na*nb))<=OPPOSITION_DOT:
                hands.append(arm)
        if len(hands)>1: raise ValueError("ambiguous simultaneous two-arm grasp")
        held[label]=hands[0] if hands else None
        released[label]=all(row[key]["count"]==0 for key in filter_keys if key!="table")
        supported[label]="table" if force["table"][2]>=FORCE_N else None
    return dict(held_by=held,released=released,supported=supported)

def combine_receivers(receivers,filter_keys):
    result={}
    for key in filter_keys:
        pairs=[row[key] for row in receivers.values()]
        for pair in pairs:pair_force(pair)
        result[key]=dict(count=sum(p["count"] for p in pairs),
            net_normal_force_world_n=np.asarray([p["net_normal_force_world_n"] for p in pairs]).sum(0).tolist())
        for field in ("normal_force_n","normal_world","point_world_m","separation_m"):
            result[key][field]=[v for pair in pairs for v in pair[field]]
    return result

class MeasuredContacts:
    source_id=SOURCE_ID
    binding_filename="contact_binding.v2.json"
    derive=staticmethod(derive_contact_state)
    def __init__(self,env,labels,output,receiver_paths=None,extra_filters=None,advance_sensor_registration=False):
        from isaacsim.core.api.sensors import RigidContactView
        self.labels=tuple(labels);self.views={};self.binding={};self.dt=float(env.dt)
        fingers=[];other_body_paths=[];other_body_keys=[]
        for arm in ("left_arm","right_arm"):
            robot=env.robot_manager.get_robot_by_arm_name(arm)
            key=env.robot_manager.robot_key[env.robot_manager.robot_list.index(robot)]
            urdf=ET.parse(robot.urdf_path).getroot()
            child=[urdf.find(f"joint[@name='{name}']/child").get("link") for name in robot.gripper_joints_name]
            if len(child)!=2: raise ValueError("exactly two physical finger links required")
            paths=list(key.root_physx_view.link_paths[0])
            for name in child:
                matches=[p for p in paths if p.rsplit("/",1)[-1]==name]
                if len(matches)!=1: raise ValueError("finger rigid-body mapping ambiguous")
                fingers.append(matches[0])
            finger_set={p for p in paths if p.rsplit("/",1)[-1] in child}
            for index,path in enumerate(paths):
                if path not in finger_set:
                    other_body_paths.append(path)
                    other_body_keys.append(arm.replace("_arm","")+"_body_"+str(index))
        table=env.scene_manager._tables[0].prim_path
        extra_filters=extra_filters or {}
        if set(extra_filters)&set((*FILTERS,*other_body_keys)):raise ValueError("duplicate physical contact filter")
        filters=[*fingers,*other_body_paths,*extra_filters.values(),table]
        self.filter_keys=(*FILTERS[:-1],*other_body_keys,*extra_filters,"table")
        for label in self.labels:
            obj=env.task_object(label)
            paths=list(receiver_paths[label]) if receiver_paths is not None else list(obj._rigid_prim_view.prim_paths)
            if not paths: raise ValueError("contact provider requires bound physical receiver bodies")
            view=RigidContactView(paths,[list(filters) for _ in paths],name="new7_contact_"+label,prepare_contact_sensors=(env.task_name != 'clear_keyboard_then_close_laptop'),
                                  disable_stablization=False,max_contact_count=4096)
            if advance_sensor_registration:
                # Apply observational contact-report API before creating its tensor view.
                # A real pre-trial step allows PhysX to register newly added reporters.
                env.sim_step(render=False)
                destination=Path(output);destination.mkdir(parents=True,exist_ok=True)
                diagnostic=dict(label=label,receiver_paths=paths,filter_keys=self.filter_keys,
                    filter_paths=filters,actual_registration_step_completed=True)
                laptop=getattr(self,"laptop",None)
                if laptop is not None:
                    diagnostic["actual_articulation_link_paths"]=list(laptop._articulation_view._physics_view.link_paths[0])
                (destination/("contact_sensor_registration_"+label+".json")).write_text(json.dumps(diagnostic,indent=2)+"\n")
            view.initialize()
            if view.num_shapes!=len(paths) or view.num_filters!=len(self.filter_keys):
                raise ValueError("PhysX contact matrix identity/shape differs")
            self.views[label]=view
            self.binding[label]=dict(receiver=paths[0] if len(paths)==1 else paths,receivers=paths,filters=dict(zip(self.filter_keys,filters)))
        self.output=Path(output)
        self.output.mkdir(parents=True,exist_ok=True)
        (self.output/self.binding_filename).write_text(json.dumps(dict(source_id=self.source_id,
            filter_keys=self.filter_keys,all_robot_rigid_body_contacts_cover_release=True,dt_seconds=self.dt,force_units="N_signed_normal_scalar",force_convention="scalar_times_normal_is_vector;cross_checked_with_PhysX_matrix",point_frame="world",binding=self.binding,
            physics_changed=False,stabilization_modified=False),indent=2)+"\n")
        self.stream=gzip.open(self.output/"physics_evidence.jsonl.gz","xt")
        self.last_raw=None
        self.calibrated=False

    def read_raw(self):
        result=dict(source_id=self.source_id,valid=True,filter_keys=list(self.filter_keys),objects={})
        for label,view in self.views.items():
            f,p,n,d,count,start=[array(v) for v in view.get_contact_force_data(dt=self.dt)]
            receivers=self.binding[label]["receivers"];nr=len(receivers)
            net=array(view.get_contact_force_matrix(dt=self.dt)).reshape(nr,len(self.filter_keys),3)
            counts=count.reshape(nr,len(self.filter_keys));starts=start.reshape(nr,len(self.filter_keys))
            if counts.sum()>=4096:raise ValueError("raw contact capacity saturated")
            per_receiver={}
            for receiver_index,path in enumerate(receivers):
                row={}
                for i,key in enumerate(self.filter_keys):
                    begin,c=int(starts[receiver_index,i]),int(counts[receiver_index,i])
                    if begin<0 or c<0 or begin+c>len(f):raise ValueError("invalid raw contact range")
                    sl=slice(begin,begin+c)
                    row[key]=dict(count=c,net_normal_force_world_n=net[receiver_index,i].tolist(),
                        normal_force_n=f[sl].reshape(-1).tolist(),normal_world=n[sl].tolist(),
                        point_world_m=p[sl].tolist(),separation_m=d[sl].reshape(-1).tolist())
                per_receiver[path]=row
            result.setdefault("receiver_evidence",{})[label]=per_receiver
            result["objects"][label]=combine_receivers(per_receiver,self.filter_keys)
        return result

    def calibrate_initial_support(self):
        raw=self.read_raw();derived=self.derive(raw)
        ok=all(derived["held_by"][k] is None and derived["released"][k] is True
               and derived["supported"][k]=="table" for k in self.labels)
        (self.output/"contact_initial_calibration.json").write_text(json.dumps(dict(passed=ok,
            scope="actual table contact positive and distant open hands negative; grasp positive still pending",
            raw=raw,derived=derived),indent=2)+"\n")
        if not ok: raise ValueError("measured initial support/contact negative calibration failed")
        self.calibrated=True

    def __call__(self,env,frame):
        if not self.calibrated: raise ValueError("contact provider not calibrated")
        raw=self.read_raw()
        self.last_raw=raw
        try:
            derived=self.derive(raw)
        except Exception as error:
            failed=dict(time=frame["time"],poses=frame["poses"],raw=raw,derivation_error=str(error))
            (self.output/"contact_derivation_failure.json").write_text(json.dumps(failed,indent=2)+"\n")
            self.stream.write(json.dumps(failed)+"\n");self.stream.flush()
            raise
        self.stream.write(json.dumps(dict(time=frame["time"],poses=frame["poses"],raw=raw,derived=derived))+"\n")
        self.stream.flush()
        return derived

    def close(self):
        self.stream.close()
