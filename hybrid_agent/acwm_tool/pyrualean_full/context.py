"""Shared bounded context for complete episodes; runtime variables stay persistent."""
import dataclasses,inspect,json
from pathlib import Path
import numpy as np
from pyrualean.arms import ArmToolkit,ArmResult,arm_contract,robot_words
from pyrualean.prompt import knowledge_text

METHODS=("state","image","show","locate","segment","back_project","move_to","set_gripper","home","camera_meta")


def compact_prompt(card,adapter,remaining,*,include_card=True):
    contract=arm_contract("cells",budget_s=int(remaining),max_env_steps=card.max_env_steps,max_programs=None,
        images="on-motion",feedback="rich",guides=False,budget_mode="calls",robot=robot_words(adapter,"full"))
    entries=[]
    for name in METHODS:
        method=getattr(adapter.robot_cls,name,None)
        if method is None:continue
        doc=inspect.getdoc(method) or ""
        signature=inspect.signature(method)
        parameters=list(signature.parameters.values())
        if parameters and parameters[0].name=='self':signature=signature.replace(parameters=parameters[1:])
        entries.append(f"robo.{name}{signature}\n"+doc.split("\n\n")[0][:600])
    from pyrualean.robodojo_xpl_rgb import ObjectSight,SeenPoint
    return_types=[]
    for cls in (ObjectSight,SeenPoint):
        return_types.append(cls.__name__+' fields: '+', '.join(f.name+': '+str(f.type) for f in dataclasses.fields(cls))+'\n'+(inspect.getdoc(cls) or ''))
    important="""Shared context policy and data contract:
Use api_help(topic) for the full unabridged docstring whenever argument names or result fields are unclear. The API itself is unchanged.
robo.state() returns a State with left/right ArmState: tcp_pos, pitch/yaw/roll, gripper, joints, eef_pos/eef_quat. Gripper measurements use 1=open, 0=closed; native set_gripper COMMANDS use +1=close, -1=open, 0=keep.
Move coordinates are world metres at the grasp-point TCP, 0.145m beyond link6. Angles are degrees: pitch 90 points down, yaw is table heading, roll turns the fingers. Use the robot's perception and feedback; don't assume a target is reachable.
Task success is unavailable online; the native verdict arrives after the client ends the episode. Check the visible goal, recover when needed, and return both arms home before calling finish.
The shared wall budget includes simulator initialization; the runtime enforces the remaining deadline. Batch work and leave room for actual interaction, verification and recovery.
The Python session stays persistent. Earlier dialogue may be summarized using actual session variables and tool feedback. Earlier source cells remain as cell_NNN.py in this workspace; inspect a specific file if needed. Original task and current real observations remain available. Historical synthetic pictures are never current evidence.
Batch related perception and geometry calculations within one Python cell and reuse measured values. Reserve calls for actual manipulation, checking its result and recovery. The public locate/back_project APIs already implement camera geometry; api_help documents their result fields.
"""
    parts=[contract,"# Robot API signatures\n"+"\n\n".join(entries),important,
        "# Public perception return fields\n"+'\n\n'.join(return_types),knowledge_text(adapter.knowledge,primitives="full").strip()]
    if include_card:parts.append(card.render())
    return "\n\n".join(parts)


def describe(value,depth=0):
    if value is None or isinstance(value,(bool,int,float)):return value
    if isinstance(value,str):return value[:500]
    if isinstance(value,np.ndarray):
        result=dict(type="ndarray",shape=list(value.shape),dtype=str(value.dtype))
        if value.size<=64:result['values']=value.tolist()
        return result
    if depth<2 and dataclasses.is_dataclass(value) and not isinstance(value,type):
        return dict(type=type(value).__name__,fields={f.name:describe(getattr(value,f.name),depth+1) for f in dataclasses.fields(value) if not f.name.startswith('_')})
    if depth<2 and isinstance(value,(tuple,list)):return [describe(x,depth+1) for x in value[:8]]
    if depth<2 and isinstance(value,dict):return {str(k):describe(v,depth+1) for k,v in list(value.items())[:8]}
    if inspect.isfunction(value):return dict(type="function",name=value.__name__,signature=str(inspect.signature(value)))
    return dict(type=type(value).__name__)


class ContextToolkit(ArmToolkit):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.context_feedback=[]

    def get_tools_spec(self):
        return super().get_tools_spec()+[dict(name="api_help",description="Read the full native robot API documentation without moving.",
            input_schema=dict(type="object",properties=dict(topic=dict(type="string",enum=list(METHODS))),required=["topic"],additionalProperties=False))]

    def publish_context(self,result,tool):
        ignored={"robo","np","numpy","math","time","display","log"}
        symbols={name:describe(value) for name,value in self._globals.items() if not name.startswith("_") and name not in ignored}
        summary=dict(tool=tool)
        for key in ("exception","error","value","stdout","state","bundle_id","plan_id","subgoal","cursor","plan_prefix_complete","next_operation"):
            if key in result.result:summary[key]=str(result.result[key])[:1000]
        self.context_feedback.append(summary);self.context_feedback=self.context_feedback[-10:]
        data=dict(persistent_python_variables=symbols,recent_tool_feedback=self.context_feedback,cell_index=self._cell_index,
            note="Deterministic summary of model-created variables and public tool results; no hidden environment state.")
        (self.workspace.parent/"session_context.json").write_text(json.dumps(data,ensure_ascii=False,default=str)+"\n")

    def execute_tool(self,name,input_dict):
        if name=="api_help":
            topic=input_dict.get("topic")
            if topic not in METHODS:result=ArmResult(dict(error="Unknown public API topic"))
            else:
                method=getattr(type(self.robo),topic)
                result=ArmResult(dict(topic=topic,signature=str(inspect.signature(method)),documentation=inspect.getdoc(method)))
        else:result=super().execute_tool(name,input_dict)
        self.publish_context(result,name);return result
