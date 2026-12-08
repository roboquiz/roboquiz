"""Publish a verified stage annex without sealing or replacing historical run outcomes."""
from pathlib import Path
from datetime import datetime,timezone
import json,shutil
from .artifacts import ref,checked,load,read,write,empty_output
def publish(payload_path,output):
    payload=read(payload_path);out=empty_output(output)
    audit=load(payload["audit"]);assert audit["pipeline_execution"]=="PASS"
    for item in payload["artifacts"].values():checked(item)
    state_path=checked(payload["state_before"]);recovery_path=checked(payload["recovery_before"])
    state=read(state_path);recovery=read(recovery_path);key=payload["recovery_key"]
    assert key not in recovery
    shutil.copy2(state_path,out/"project-state.before.json");shutil.copy2(recovery_path,out/"recovery.before.json")
    now=datetime.now(timezone.utc).isoformat()
    state.update(payload["state_patch"]);state["updated_at"]=now;state["evidence_boundary"]+=payload["evidence_boundary_append"]
    entry={**payload["recovery_entry"],"updated_at":now,"artifacts":payload["artifacts"],"audit":payload["audit"],"payload":ref(payload_path)}
    recovery[key]=entry;recovery.update(updated_at=now,stage=state["stage"],next_action=state["next_action"],current_issue=payload["current_issue"])
    state_path.write_text(json.dumps(state,ensure_ascii=False,indent=2)+"\n");recovery_path.write_text(json.dumps(recovery,ensure_ascii=False,indent=2)+"\n")
    shutil.copy2(state_path,payload["state_mirror"])
    write(out/"project-state.after.json",state);write(out/"recovery.after.json",recovery)
    write(out/"AI_GPT_visual_review.json",payload["AI_GPT_visual_review"])
    receipt={"status":"PASS","payload":ref(payload_path),"audit":payload["audit"],"before_state":ref(out/"project-state.before.json"),
       "before_recovery":ref(out/"recovery.before.json"),"after_state":ref(state_path),"after_recovery":ref(recovery_path),
       "state_mirror":ref(payload["state_mirror"]),"historical_goal_complete_preserved":recovery.get("goal_complete"),"post":False}
    write(out/"receipt.json",receipt);return receipt
def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--payload",required=True);p.add_argument("--output",required=True);a=p.parse_args()
    print(json.dumps(publish(a.payload,a.output)))

if __name__ == "__main__":
    main()
