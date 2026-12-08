"""Typed VLM proposal and action-specific video ranking over the PyRUA backend."""
import base64
import json
from pathlib import Path

import numpy as np
from pyrualean.hosts import robodojo_kinematics as kin

from .gateway import GatewayChat,message
from .planning import compile_move


def image_block(path):
    return dict(type="image_url",image_url=dict(url="data:image/png;base64,"+base64.b64encode(Path(path).read_bytes()).decode()))


def tool_result(response,name):
    for call in message(response).get("tool_calls",[]):
        if call.get("function",{}).get("name")==name:return json.loads(call["function"]["arguments"])
    raise RuntimeError("Required native tool call absent: "+name)


def call(client,name,description,parameters,content,purpose):
    tool=dict(type="function",function=dict(name=name,description=description,parameters=parameters))
    # DeepSeek thinking routes can reject forced-function tool_choice. Auto is
    # compatible; tool_result and the planner still reject any absent/invalid call.
    return client.complete([dict(role="user",content=content)],tools=[tool],
          tool_choice="auto",max_tokens=2048,purpose=purpose)


def propose(client,snapshot,images,feedback=""):
    arms={}
    for arm in kin.ARMS:
        q=snapshot.state[arm+"_arm_joint_state"];t=kin.fk(arm,q)
        arms[arm]=dict(tcp_xyz=kin.tcp(t).tolist(),angles_pitch_yaw_roll=list(kin.angles(t[:3,:3])),previous_gripper_command=snapshot.grips[arm])
    feasible=[]
    for arm in kin.ARMS:
        for delta in [(0,.02,.02),(0,.03,.01),(0,.01,.03),(0,0,.03),(.01,.01,.02),(-.01,.01,.02)]:
            spec=dict(label="reachable example",arm=arm,xyz=(np.asarray(arms[arm]["tcp_xyz"])+delta).tolist(),path="auto")
            try:compile_move(snapshot,spec)
            except ValueError:continue
            feasible.append(spec)
    if len(feasible)<3:raise ValueError("Insufficient kinematically feasible local examples")
    prompt=("You control the observed RoboDojo dual ARX-X5 robot through PyRUA. Task: "+snapshot.instruction+
       ". Current measured robot/TCP state: "+json.dumps(arms)+
       ". Propose exactly three DISTINCT short free-space next-move alternatives toward the task. "
       "This qualification is NONCONTACT: keep TCP at z>=0.89m, keep grippers unchanged, preserve orientation, "
       "and keep each endpoint within 0.04m of that arm's current TCP. "
       "Use world meters. Choose a reachable arm and x/y/z. Include different approach directions/heights. "
       "The following endpoints already passed our pure IK planner and are safe examples you may use exactly: "+json.dumps(feasible)+
       ". Select three useful distinct alternatives, preferably from these reachable examples; label them in short English. "
       "Do not claim task success from a proposed motion. Return the propose_candidates tool. "+
       ("The previous attempt failed validation: "+feedback if feedback else ""))
    spec=dict(type="object",properties=dict(label=dict(type="string"),arm=dict(type="string",enum=["left","right"]),
               xyz=dict(type="array",items=dict(type="number"),minItems=3,maxItems=3),path=dict(type="string",enum=["auto","line","joint"])),
               required=["label","arm","xyz","path"],additionalProperties=False)
    schema=dict(type="object",properties=dict(candidates=dict(type="array",items=spec,minItems=3,maxItems=3)),required=["candidates"],additionalProperties=False)
    response=call(client,"propose_candidates","Propose three bounded physical TCP moves",schema,
                  [dict(type="text",text=prompt),*[image_block(p) for p in images]],"online_candidate_proposal")
    candidates=tool_result(response,"propose_candidates")["candidates"]
    if len(candidates)!=3:raise RuntimeError("Wrong candidate count")
    for spec in candidates:
        if set(spec)!={"label","arm","xyz","path"}:raise ValueError("Invalid candidate schema")
        current=np.asarray(arms[spec["arm"]]["tcp_xyz"]);target=np.asarray(spec["xyz"],dtype=float)
        if target.shape!=(3,) or not np.isfinite(target).all() or np.linalg.norm(target-current)>.040001 or target[2]<.89:
            raise ValueError("VLM candidate violates noncontact qualification bounds")
    return candidates,response


def rank(client,snapshot,plans,sheet,mode):
    descriptions=[dict(index=i,plan_id=p.plan_id,description=p.spec,seconds=1.28) for i,p in enumerate(plans)]
    prompt=("Task: "+snapshot.instruction+". Choose one next motion from "+json.dumps(descriptions)+
       ". This is a short, noncontact qualification action; all candidates passed kinematic checks. "
       "Prefer useful positioning toward the task and less risk/occlusion. Do not claim success. "
       +( "The sheet shows CURRENT REAL observations repeated for layout consistency. There are no predicted future frames. " if mode=="without" else
          "The sheet is SYNTHETIC ACWM predictions for each labelled candidate, not real future evidence. Compare initial,0.32,0.64,1.28-second images across all three cameras. ")+
       "Select the candidate index with the select_candidate tool and briefly explain the observable reason.")
    schema=dict(type="object",properties=dict(candidate_index=dict(type="integer",minimum=0,maximum=2),reason=dict(type="string")),
                required=["candidate_index","reason"],additionalProperties=False)
    response=call(client,"select_candidate","Choose one of the frozen executable plans",schema,
                  [dict(type="text",text=prompt),image_block(sheet)],"online_choice_"+mode)
    choice=tool_result(response,"select_candidate")
    if type(choice.get("candidate_index")) is not int or not 0<=choice["candidate_index"]<len(plans):raise ValueError("Out-of-range VLM choice")
    return choice,response
