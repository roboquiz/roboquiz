"""Pure compound plans with native waypoint speeds and explicit gripper commands."""
from dataclasses import dataclass
import copy,json
import numpy as np
from pyrualean.hosts import robodojo_kinematics as kin
from pyrualean.hosts import robodojo_tools as motion
from pyrualean_acwm.planning import digest,joint14,nominal_ee20,native_action,measured_ee20,pose_errors,Snapshot

HORIZON=96
JOINT_STEP_RAD=.05


@dataclass(frozen=True)
class Plan:
    plan_id:str
    snapshot_hash:str
    spec:dict
    joint_targets:np.ndarray
    ee20:np.ndarray
    boundaries:tuple
    active_steps:int

    def verify(self):
        assert self.plan_id==digest(dict(snapshot=self.snapshot_hash,spec=self.spec,joints=self.joint_targets,
            ee20=self.ee20,boundaries=self.boundaries,hz=25)),"Frozen compound plan changed"

    def save(self,path):
        path.mkdir(parents=True,exist_ok=False);self.verify()
        np.savez(path/"actions.npz",joint14=self.joint_targets,nominal_ee20=self.ee20,timestamps_s=np.arange(1,97)/25)
        (path/"plan.json").write_text(json.dumps(dict(plan_id=self.plan_id,snapshot_hash=self.snapshot_hash,spec=self.spec,
            boundaries=self.boundaries,active_steps=self.active_steps,hz=25,
            semantics="nominal link6 FK of future joint targets; proxy for measured-next-EE training conditions",tail="real hold commands"),indent=2)+"\n")


def compile_plan(snapshot,spec,home_joints):
    if set(spec)!={"steps"}:raise ValueError("Candidate keys must be exactly ['steps']; got "+str(sorted(spec)))
    if not 1<=len(spec["steps"])<=12:raise ValueError("A candidate must contain 1..12 typed steps")
    row=joint14(snapshot.state,snapshot.grips);rows=[];boundaries=[]
    resolved=copy.deepcopy(spec)
    def append(values):
        rows.append(values.copy())
    for step in resolved["steps"]:
        op=step.get("op")
        if op=="move":
            if not set(step)<={"op","arm","xyz","pitch","yaw","roll","path"}:raise ValueError("Unknown move field")
            arm=step["arm"];offset=0 if arm=="left" else 7
            if arm not in kin.ARMS:raise ValueError("Invalid arm")
            xyz=np.asarray(step["xyz"],float)
            if xyz.shape!=(3,) or not np.isfinite(xyz).all() or not (-.65<=xyz[0]<=.65 and -.58<=xyz[1]<=.48 and .76<=xyz[2]<=1.35):
                raise ValueError("Move target outside registered tabletop workspace")
            q=row[offset:offset+6].copy()
            target,want=motion._target(arm,q,xyz,step.get("pitch"),step.get("yaw"),step.get("roll"))
            options=[]
            targets=[target]
            if row[offset+6]>=.9:
                flipped,_=motion._target(arm,q,xyz,want[0],want[1],want[2]+180);targets.append(flipped)
            for target in targets:
                ways,path,error,note=motion._plan(arm,q,target,step.get("path","auto"),home_joints)
                if error is None and ways:
                    options.append((note is not None,float(np.abs(np.asarray(ways[-1])-q).sum()),ways))
            if not options:
                alternatives=motion._alternatives(arm,q,xyz,want,home_joints)
                raise ValueError("Kinematic refusal: "+str(error)+"; reachable alternatives: "+str(alternatives))
            _,_,ways=min(options,key=lambda x:(x[0],x[1]))
            for way in ways:
                previous=row[offset:offset+6].copy();way=np.asarray(way,float)
                count=max(1,int(np.ceil(np.max(np.abs(way-previous))/JOINT_STEP_RAD)))
                for k in range(1,count+1):
                    row[offset:offset+6]=previous+(way-previous)*k/count;append(row)
            # Fixed settling commands are part of the imagined/executed sequence.
            for _ in range(2):append(row)
        elif op=="grip":
            if set(step)!={"op","arm","command"} or step["arm"] not in kin.ARMS or step["command"] not in ("open","close"):
                raise ValueError("grip requires arm and open/close command")
            row[6 if step["arm"]=="left" else 13]=1. if step["command"]=="open" else 0.
            for _ in range(motion.GRIP_MAX_ACTIONS):append(row)
        elif op=="wait":
            if set(step)!={"op","steps"} or type(step["steps"]) is not int or not 1<=step["steps"]<=16:raise ValueError("Invalid wait")
            for _ in range(step["steps"]):append(row)
        else:raise ValueError("Unknown compound operation")
        boundaries.append(len(rows))
    active=min(len(rows),HORIZON)
    rows=rows[:HORIZON]
    while len(rows)<HORIZON:rows.append(rows[-1].copy())
    joints=np.asarray(rows,np.float64);ee20=np.asarray([nominal_ee20(x) for x in joints],np.float32)
    boundaries=tuple(boundaries)
    plan_id=digest(dict(snapshot=snapshot.fingerprint,spec=resolved,joints=joints,ee20=ee20,boundaries=boundaries,hz=25))
    joints.setflags(write=False);ee20.setflags(write=False)
    return Plan(plan_id,snapshot.fingerprint,resolved,joints,ee20,boundaries,active)


def execute_slice(env,plan,start,*,max_steps=16,record=None):
    plan.verify();end=min(start+max_steps,plan.active_steps)
    later=[b for b in plan.boundaries if b>start]
    if later:end=min(end,min(later))
    if end<=start:raise ValueError("Selected compound plan is complete; generate another plan")
    trace=[];last_grips=None
    for i in range(start,end):
        row=plan.joint_targets[i];before=dict(env.get_status())
        obs,_,done,info=env.step(native_action(row));after=dict(env.get_status())
        grips={"left":float(row[6]),"right":float(row[13])};last_grips=grips
        event=dict(plan_id=plan.plan_id,action_index=i,native_action=row.tolist(),nominal_ee20=plan.ee20[i].tolist(),status=after)
        if int(after.get("step",-1))!=int(before.get("step",-1))+1:
            if env.episode_over():
                event.update(terminal=True,post_observation_available=False);trace.append(event)
                if record:record(i,obs,event)
                break
            raise RuntimeError("Native step did not advance once")
        actual=measured_ee20(obs["state"],grips);position,rotation=pose_errors(plan.ee20[i],actual)
        dt=after["simulation_time_s"]-before["simulation_time_s"]
        if abs(dt-.04)>1e-6:raise RuntimeError("Native action clock differs from 25Hz")
        event.update(post_observation_available=True,actual_measured_ee20=actual.tolist(),position_error_m=position,
            rotation_error_deg=rotation,actual_dt_s=dt,tracking_proxy_within_5mm_half_degree=max(position)<=.005 and max(rotation)<=.5)
        trace.append(event)
        if record:record(i,obs,event)
        if done or max(position)>.03 or max(rotation)>3:
            event["stopped_for_tracking_or_terminal"]=True;break
    return trace,last_grips
