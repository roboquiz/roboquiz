"""Fixed image-only motion-reading diagnostic, separate from online control."""
import argparse
import json

import numpy as np
from PIL import Image,ImageDraw

from .agent import call,tool_result,image_block
from .gateway import DEFAULT_RUN,GatewayChat


def main():
    p=argparse.ArgumentParser();p.add_argument("name");args=p.parse_args()
    source=DEFAULT_RUN/args.name/"decision_00"
    out=DEFAULT_RUN/"motion_reading_diagnostic";out.mkdir(exist_ok=False)
    protocol=dict(source=str(source),candidates=[0,1,2],input="predicted head camera initial/final only; no action descriptions",
        expected_from="frozen candidate arm, not revealed in prompt",no_rerun_selection=True,scope="motion visibility/readability, not action ranking benefit")
    (out/"protocol.json").write_text(json.dumps(protocol,indent=2)+"\n")
    results=[]
    for i in protocol["candidates"]:
        plan=json.loads((source/f"plan_{i}/plan.json").read_text())
        with np.load(source/f"preview_{i}/prediction.npz",allow_pickle=False) as archive:frames=archive["cam_head"]
        canvas=Image.new("RGB",(640,280),"black");draw=ImageDraw.Draw(canvas)
        canvas.paste(Image.fromarray(frames[0]),(0,24));canvas.paste(Image.fromarray(frames[-1]),(320,24))
        draw.text((4,4),"SYNTHETIC initial",fill="white");draw.text((324,4),"SYNTHETIC +1.28 seconds",fill="white")
        image=out/f"pair_{i}.png";canvas.save(image)
        schema=dict(type="object",properties=dict(moving_arm=dict(type="string",enum=["left","right","both","unclear"]),
            reason=dict(type="string")),required=["moving_arm","reason"],additionalProperties=False)
        try:
            response=call(GatewayChat(),"describe_motion","Identify visible robot arm motion",schema,
                [dict(type="text",text="Compare the initial and final synthetic robot images. Which arm visibly changes position? Left/right means image-left/image-right. Both cameras show the same fixed frontal view. You are not given any action descriptions. Choose unclear if you cannot distinguish a change. Use describe_motion."),image_block(image)],
                "diagnostic_prediction_motion_reading")
            answer=tool_result(response,"describe_motion")
            results.append(dict(candidate=i,expected_arm=plan["spec"]["arm"],answer=answer,
                matched=answer.get("moving_arm")==plan["spec"]["arm"],response=response))
        except Exception as exc:results.append(dict(candidate=i,error=type(exc).__name__+": "+str(exc),matched=False))
        (out/"results.json").write_text(json.dumps(results,indent=2)+"\n")
    print(json.dumps(dict(matched=sum(x["matched"] for x in results),total=len(results),scope=protocol["scope"])))


if __name__=="__main__":main()
