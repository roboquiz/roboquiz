# Adapted from benchmark2027 capture commit f0e56acade267f9f8aeeb6ba3f51daa0f8dca423
"""B06 raw floating-articulation, lid release, keyboard/mat support evidence."""
import json
from collections import deque
import numpy as np
from .six_task_contacts import MeasuredContacts,combine_receivers,derive_contact_state,pair_force,FORCE_N,array

SOURCE_ID="new7.physx_fixture_contacts.v4"

def reduced(raw,objects):
    keys=tuple(raw["robot_filter_keys"])+("table",)
    return dict(source_id="new7.physx_filtered_contacts.v2",valid=True,filter_keys=list(keys),
        objects={label:{k:row[k] for k in keys} for label,row in objects.items()})

def derive_laptop(raw):
    if raw.get("source_id")!=SOURCE_ID or raw.get("valid") is not True:raise ValueError("missing laptop physical source")
    receivers=raw["receiver_evidence"]
    if set(receivers)!=set(raw["objects"]):raise ValueError("missing receiver evidence")
    for label,rows in receivers.items():
        if combine_receivers(rows,raw["filter_keys"])!=raw["objects"][label]:raise ValueError("aggregate differs from actual body contacts")
    derived=derive_contact_state(reduced(raw,raw["objects"]))
    for label,row in raw["objects"].items():
        for key,support in raw["support_filters"].items():
            if support!=label and pair_force(row[key])[2]>=FORCE_N:derived["supported"][label]=support
    joint=raw["physical_joint_states"]["laptop"]
    if len(joint)!=1:raise ValueError("laptop must have one actual revolute joint")
    j=next(iter(joint.values()));lo,hi,q=map(float,(j["lower"],j["upper"],j["position"]))
    if not np.isfinite([lo,hi,q]).all() or hi<=lo:raise ValueError("invalid laptop joint readback")
    derived["laptop_angle_deg"]=float(np.rad2deg(hi-q))
    lid=raw["lid_receiver"]
    if lid not in receivers["laptop"]:raise ValueError("physical lid identity missing")
    state=derive_contact_state(reduced(raw,dict(lid=receivers["laptop"][lid])))
    derived["lid_released"]=state["released"]["lid"];derived["lid_held_by"]=state["held_by"]["lid"]
    return derived

def lid_finger_contact_norms(raw):
    """Same existing raw force definition; one finger suffices for pushing."""
    rows=raw["receiver_evidence"]["laptop"][raw["lid_receiver"]]
    return {side:max(float(np.linalg.norm(pair_force(rows[side+"_finger"+str(i)])))
        for i in range(2)) for side in ("left","right")}

def articulation_body_poses(env,obj):
    view=obj._articulation_view._physics_view
    paths=list(view.link_paths[0]);values=array(view.get_link_transforms())[0]
    if len(paths)!=len(values):raise ValueError("articulation body tensor binding differs")
    origin=array(env.scene_manager.env_origins[0]).reshape(3)
    return {path:np.r_[value[:3]-origin,value[[6,3,4,5]]].tolist() for path,value in zip(paths,values)}

def articulation_asset_root(obj):
    # SingleArticulation may resolve prim_path to its root rigid link.
    # RoboDojo retains the authored reference root separately.
    path=getattr(obj,"usd_prim_path",obj.prim_path)
    root=obj.stage.GetPrimAtPath(path)
    if not root.IsValid():raise ValueError("actual articulation reference root is invalid")
    return root

class LaptopContacts(MeasuredContacts):
    source_id=SOURCE_ID
    binding_filename="contact_binding.v4.json"
    derive=staticmethod(derive_laptop)
    def __init__(self,env,labels,output):
        from pxr import Usd,UsdPhysics,PhysxSchema
        self.actual_normal_force_history=deque(maxlen=25)
        self.actual_lid_force_history=deque(maxlen=128)
        self.env=env;self.laptop=env.task_object("laptop")
        root=articulation_asset_root(self.laptop)
        parts=[str(p.GetPath()) for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        base=[p for p in parts if p.endswith("/E_body_1")];lid=[p for p in parts if p.endswith("/E_displayer_5")]
        if len(base)!=1 or len(lid)!=1:
            (output/"laptop_receiver_binding_failure.json").write_text(json.dumps(dict(
                root=str(root.GetPath()),resolved_prim_path=self.laptop.prim_path,
                reference_root=getattr(self.laptop,"usd_prim_path",None),rigid_body_paths=parts),indent=2)+"\n")
            raise ValueError("native laptop base/lid mapping ambiguous")
        for p in Usd.PrimRange(root):
            if p.IsA(UsdPhysics.FixedJoint):
                j=UsdPhysics.FixedJoint(p)
                if not j.GetBody0Rel().GetTargets() and j.GetJointEnabledAttr().Get() is not False:
                    raise ValueError("B06 laptop base is unexpectedly world-fixed")
        reporters={path:dict(present=self.laptop.stage.GetPrimAtPath(path).HasAPI(PhysxSchema.PhysxContactReportAPI),
            threshold=PhysxSchema.PhysxContactReportAPI(self.laptop.stage.GetPrimAtPath(path)).GetThresholdAttr().Get()) for path in parts}
        (output/"floating_contact_reporter_preflight.json").write_text(json.dumps(dict(
            reporters=reporters,actual_link_paths=list(self.laptop._articulation_view._physics_view.link_paths[0]),
            added_before_physics_initialization=True),indent=2)+"\n")
        if not all(v["present"] and v["threshold"]==0 for v in reporters.values()):
            raise ValueError("floating body contact reporting must be prepared before physics initialization")
        self.lid_receiver=lid[0];self.support_filters={"support_keyboard":"laptop","support_mat":"mat"}
        paths={"laptop":parts}
        for label in labels:
            if label not in ("laptop","mat"):paths[label]=list(env.task_object(label)._rigid_prim_view.prim_paths)
        extras={"support_keyboard":base[0],"support_mat":env.task_object("mat").prim_path}
        super().__init__(env,tuple(paths),output,receiver_paths=paths,extra_filters=extras)
        binding=json.loads((self.output/self.binding_filename).read_text())
        self.robot_filter_keys=[k for k in self.filter_keys if k.startswith(("left_","right_"))]
        binding.update(support_filters=self.support_filters,robot_filter_keys=self.robot_filter_keys,
            physical_joint_bindings=self.joints(),lid_receiver=self.lid_receiver,base_receiver=base[0],
            body_pose_source="actual PhysX articulation link transforms, xyzw converted to wxyz",world_fixed_base=False)
        (self.output/self.binding_filename).write_text(json.dumps(binding,indent=2)+"\n")
    def joints(self):
        return {"laptop":{name:{k:float(info[k]) for k in ("position","lower","upper")}
            for name,info in self.laptop.get_all_joints_info().items()}}
    def read_raw(self):
        raw=super().read_raw()
        raw.update(physical_joint_states=self.joints(),lid_receiver=self.lid_receiver,
            support_filters=self.support_filters,robot_filter_keys=self.robot_filter_keys,
            actual_body_poses=articulation_body_poses(self.env,self.laptop))
        forces={label:{side:-sum(float(v["net_normal_force_world_n"][2]) for key,v in row.items()
                    if key.startswith(side+"_")) for side in ["left","right"]} for label,row in raw["objects"].items()}
        self.actual_normal_force_history.append(dict(native_tick=int(self.env._new7_tick),forces=forces))
        self.actual_lid_force_history.append(dict(native_tick=int(self.env._new7_tick),finger_norms_n=lid_finger_contact_norms(raw)))
        return raw
    def calibrate_initial_support(self):
        raw=self.read_raw();d=self.derive(raw)
        ok=all(d["released"][k] is True and d["held_by"][k] is None and
            d["supported"][k] in ("table","laptop") for k in self.labels)
        (self.output/"contact_initial_calibration.json").write_text(json.dumps(dict(passed=ok,
            scope="actual floating laptop/table and keyboard/obstacle support, zero robot contacts",
            raw=raw,derived=d),indent=2)+"\n")
        if not ok:raise ValueError("B06 physical keyboard/table support calibration failed")
        self.calibrated=True
