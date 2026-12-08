# Adapted from benchmark2027 capture commit a49d1872feb8763d7b2e320a9b391de1e3cb0421
"""Actual articulated-link contacts, world anchors, and physical joint readbacks."""
import json
import numpy as np
from .six_task_contacts import MeasuredContacts,combine_receivers,derive_contact_state,array,pair_force,FORCE_N

SOURCE_ID="new7.physx_articulated_contacts.v3"

def derive_articulated(raw):
    if raw.get("source_id")!=SOURCE_ID or raw.get("valid") is not True:
        raise ValueError("missing articulated physical source")
    per=raw["receiver_evidence"]
    if set(per)!=set(raw["objects"]):raise ValueError("missing per-link receiver evidence")
    for label,receivers in per.items():
        actual=combine_receivers(receivers,raw["filter_keys"])
        if actual!=raw["objects"][label]:raise ValueError("aggregated contact evidence differs from actual links")
    derived=derive_contact_state({**raw,"source_id":"new7.physx_filtered_contacts.v2"})
    ratios={}
    for label,joints in raw["physical_joint_states"].items():
        if len(joints)!=1:raise ValueError("button must have one physical joint")
        j=next(iter(joints.values()))
        lo,hi,q=map(float,(j["lower"],j["upper"],j["position"]))
        if not np.isfinite([lo,hi,q]).all() or hi<=lo:raise ValueError("invalid physical joint readback")
        ratios[label]=(q-lo)/(hi-lo)
    derived["button_ratios"]=ratios
    pressed={}
    for label,paths in raw["press_receivers"].items():
        if not paths or not set(paths).issubset(per[label]):raise ValueError("missing physical button-cap body")
        pressed[label]=any(np.linalg.norm(pair_force(per[label][path][key]))>=FORCE_N
            for path in paths for key in raw["filter_keys"] if key!="table")
    derived["button_robot_contact"]=pressed
    return derived

class ArticulatedContacts(MeasuredContacts):
    source_id=SOURCE_ID
    binding_filename="contact_binding.v3.json"
    derive=staticmethod(derive_articulated)
    def __init__(self,env,labels,output,extra_filters=None):
        from pxr import Usd,UsdPhysics
        paths={};self.fixed_anchors={};self.press_receivers={};self.env=env
        for label in labels:
            obj=env.task_object(label)
            if hasattr(obj,"_rigid_prim_view"):
                paths[label]=list(obj._rigid_prim_view.prim_paths);continue
            root=obj.stage.GetPrimAtPath(getattr(obj,"usd_prim_path",obj.prim_path))
            paths[label]=[str(p.GetPath()) for p in Usd.PrimRange(root)
                if p.HasAPI(UsdPhysics.RigidBodyAPI)]
            caps=[]
            for p in Usd.PrimRange(root):
                if p.IsA(UsdPhysics.PrismaticJoint):
                    caps.extend(str(x) for x in UsdPhysics.PrismaticJoint(p).GetBody1Rel().GetTargets())
            if len(caps)!=1 or caps[0] not in paths[label]:raise ValueError("physical button cap mapping is ambiguous")
            self.press_receivers[label]=caps
            anchors=[]
            for p in Usd.PrimRange(root):
                if p.IsA(UsdPhysics.FixedJoint):
                    j=UsdPhysics.FixedJoint(p);b0=[str(x) for x in j.GetBody0Rel().GetTargets()]
                    b1=[str(x) for x in j.GetBody1Rel().GetTargets()]
                    if not b0 and len(b1)==1 and b1[0] in paths[label] and j.GetJointEnabledAttr().Get() is not False:
                        anchors.append(dict(path=str(p.GetPath()),body0=b0,body1=b1,enabled=True))
            if not anchors:raise ValueError("button world-fixed base has not been physically bound")
            self.fixed_anchors[label]=anchors
        super().__init__(env,labels,output,receiver_paths=paths,extra_filters=extra_filters)
        binding=json.loads((self.output/self.binding_filename).read_text())
        binding["actual_world_fixed_anchors"]=self.fixed_anchors
        binding["physical_joint_bindings"]=self.joint_readback()
        binding["press_receivers"]=self.press_receivers
        (self.output/self.binding_filename).write_text(json.dumps(binding,indent=2)+"\n")
    def joint_readback(self):
        result={}
        for label in self.labels:
            obj=self.env.task_object(label)
            if label in self.fixed_anchors:
                result[label]={name:{k:float(info[k]) for k in ("position","lower","upper")}
                    for name,info in obj.get_all_joints_info().items()}
        return result
    def read_raw(self):
        raw=super().read_raw();raw["physical_joint_states"]=self.joint_readback()
        raw["press_receivers"]=self.press_receivers
        return raw
    def calibrate_initial_support(self):
        raw=self.read_raw();derived=self.derive(raw)
        ok=all(derived["released"][label] is True and derived["held_by"][label] is None and
            (label in self.fixed_anchors and derived["button_ratios"][label]>=.9
             or derived["supported"][label]=="table") for label in self.labels)
        (self.output/"contact_initial_calibration.json").write_text(json.dumps(dict(passed=ok,
            scope="world-fixed actual articulation binding, released joint, zero robot contacts; no fictitious table support",
            raw=raw,derived=derived,world_fixed_anchors=self.fixed_anchors),indent=2)+"\n")
        if not ok:raise ValueError("articulated initial contact/joint calibration failed")
        self.calibrated=True
