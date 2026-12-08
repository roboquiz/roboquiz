# Adapted from benchmark2027 capture commit a49d1872feb8763d7b2e320a9b391de1e3cb0421
"""B11 real mallet-cap contact points and head/handle identity; no cue-time access."""
import json
import numpy as np
from .six_task_contacts import pair_force,FORCE_N,SEPARATION_M
from .six_task_articulation import ArticulatedContacts,derive_articulated
from .six_task_geometry import rotation
SOURCE_ID="new7.physx_mallet_contacts.v5"

def contact_part(points_world,weights,tool_pose,cap_center,head_bounds):
    p=np.asarray(points_world,float).reshape(-1,3);w=np.asarray(weights,float)
    if not len(p):return dict(button_contact_part="none",contact_center_error=None)
    if w.shape!=(len(p),) or not np.isfinite(p).all() or not np.isfinite(w).all() or (w<=0).any():
        raise ValueError("invalid physical tool-cap contact points")
    local=rotation(tool_pose[3:]).inv().apply(p-np.asarray(tool_pose[:3]))
    lower,upper=np.asarray(head_bounds,float)
    head=bool(np.all((local>=lower-1e-5)&(local<=upper+1e-5)))
    center=np.average(p,axis=0,weights=w)
    return dict(button_contact_part="head" if head else "handle",
        contact_center_error=float(np.linalg.norm(center[:2]-np.asarray(cap_center)[:2])))

def derive_mallet(raw):
    if raw.get("source_id")!=SOURCE_ID:raise ValueError("missing actual mallet contact source")
    state=derive_articulated({**raw,"source_id":"new7.physx_articulated_contacts.v3"})
    cap=raw["press_receivers"]["button"]
    points=[];weights=[];robot_contact=False
    for path in cap:
        pairs=raw["receiver_evidence"]["button"][path]
        for key,pair in pairs.items():
            force=pair_force(pair)
            if key.startswith(("left_","right_")) and np.linalg.norm(force)>=FORCE_N:robot_contact=True
        pair=pairs[raw["tool_filter_key"]]
        f=np.abs(np.asarray(pair["normal_force_n"],float));d=np.asarray(pair["separation_m"],float)
        for i in np.flatnonzero((f>=FORCE_N)&(d<=SEPARATION_M)):
            points.append(pair["point_world_m"][i]);weights.append(float(f[i]))
    measured=contact_part(points,weights,raw["tool_task_pose"],raw["physical_cap_center_world"],raw["head_bounds_local"])
    if robot_contact:measured["button_contact_part"]="robot"
    state.update(measured)
    return state

class MalletContacts(ArticulatedContacts):
    source_id=SOURCE_ID
    binding_filename="contact_binding.v5.json"
    derive=staticmethod(derive_mallet)
    def __init__(self,env,labels,output,initial):
        paths=list(env.task_object("mallet")._rigid_prim_view.prim_paths)
        if len(paths)!=1:raise ValueError("mallet physical rigid body ambiguous")
        self.initial=initial;self.tool_filter_key="tool_mallet"
        # Actual enabled native head-mesh and sphere union bounds, cross-checked against
        # frozen mesh and functional beat frames. The shaft begins at y=.01360.
        self.head_bounds=[[-.013000001,-.013000001,-.013000001],[.013000001,.013000001,.013000001]]
        super().__init__(env,labels,output,extra_filters={self.tool_filter_key:paths[0]})
        p=self.output/self.binding_filename;binding=json.loads(p.read_text())
        binding.update(tool_filter_key=self.tool_filter_key,head_bounds_local=self.head_bounds,
            tool_asset=initial["objects"]["mallet"]["asset"],
            tool_metadata_sha256=initial["objects"]["mallet"]["metadata_sha256"],
            source_of_head_bounds="unchanged native head collision mesh plus Sphere in mallet00000; separate handle Cylinder")
        p.write_text(json.dumps(binding,indent=2)+"\n")
    def read_raw(self):
        raw=super().read_raw();poses=self.env.measured_poses(["mallet","button"])
        obj=self.initial["objects"]["button"];vertices=np.asarray(obj["bbox_vertices"])
        local=np.r_[vertices[:,:2].mean(0),vertices[:,2].max()-.003]
        center=np.asarray(poses["button"][:3])+rotation(poses["button"][3:]).apply(local)
        raw.update(tool_filter_key=self.tool_filter_key,tool_task_pose=poses["mallet"],
            physical_cap_center_world=center.tolist(),head_bounds_local=self.head_bounds)
        return raw
