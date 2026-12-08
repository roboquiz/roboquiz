"""Recorded preparation/review/index audits for the metric-first cohort."""
from pathlib import Path
import json
from .artifacts import read,load,checked,write,ref,empty_output
from .contracts import spec_load

def initial(spec_path,inputs_path,payload_path,output):
    spec=spec_load(spec_path);inputs=read(inputs_path);payload=read(payload_path);out=empty_output(output)
    if payload["inputs"]!=ref(inputs_path) or payload["reviewer_type"]!="AI_GPT":raise ValueError("AI receipt binding")
    pages=read(Path(inputs_path).parent/"initial_review.json")
    for page in pages:checked(page["file"])
    reviewed={sid for page in pages for sid in page["ids"]}
    ready={r["id"] for r in inputs["rows"] if r["status"]=="READY"}
    if reviewed!=ready or set(payload["accepted_ids"])|set(payload["rejected_ids"])!=ready:raise ValueError("initial review population")
    result={**payload,"page_refs":pages,"spec":ref(spec_path),"payload":ref(payload_path),
            "human_labels":False,"pixel_ground_truth":False}
    write(out/"review.json",result);return {"review":ref(out/"review.json"),"reviewed":len(ready)}

def index(spec_path,inputs_path,paths,output):
    import numpy as np
    spec=spec_load(spec_path);out=empty_output(output);inputs=read(inputs_path)
    ready={r["id"]:r for r in inputs["rows"] if r["status"]=="READY"}
    result={};checks=[]
    for p in paths:
        data=read(p);name=data["reader"]
        if data["inputs"]!=ref(inputs_path) or data["spec"]!=ref(spec_path):raise ValueError("read manifest binding")
        seen=set()
        for row in data["rows"]:
            pair=(row["id"],row["control"])
            if pair in seen or pair[0] not in ready:raise ValueError("read identity")
            seen.add(pair);item=ready[row["id"]]
            if row["rgb_sha256"]!=item["rgb_sha256"] or row["times_sha256"]!=item["times_sha256"]:raise ValueError("RGB/time binding")
            z=np.load(checked(row["artifact"]))
            for k in z.files:
                if not np.isfinite(z[k]).all():raise ValueError("nonfinite "+k)
                if list(z[k].shape)!=row["array_shapes"][k]:raise ValueError("array shape record")
            times=np.load(item["times"]);T=len(times)
            if name=="flow":
                if z["flow"].shape!=(T-1,*spec["profile"]["flow_hw"],2):raise ValueError("flow shape")
                if not np.array_equal(z["pair_timestamps"],np.stack([times[:-1],times[1:]],-1)):raise ValueError("flow time")
            if name=="A4" and z["middle"].shape!=(T-3,*item["shape"][1:]):raise ValueError("VFI triples")
            if name=="A6" and len(z["features"])!=T:raise ValueError("DINO time")
            if name=="mask":
                if not np.array_equal(z["times"],times):raise ValueError("mask time")
                if not np.array_equal(z["mask_rgb"],(z["logits"]>0).any(axis=1)):raise ValueError("mask logits")
                checked(row["review_page"])
        expected={(sid,c) for sid in ready for c in (["original"] if name=="mask" else spec["protocol"]["controls_gpu"])}
        if seen!=expected:raise ValueError("readout denominator missing")
        if name in result:raise ValueError("duplicate reader manifest")
        result[name]=ref(p);checks.append({"reader":name,"calls":len(seen),"sha256":result[name]["sha256"]})
    write(out/"read_index.json",result);write(out/"verification.json",{"status":"PASS","checks":checks,"inputs":ref(inputs_path)})
    return {"read_index":ref(out/"read_index.json"),"checks":checks}

def mask_review(spec_path,inputs_path,manifest,payload_path,output):
    spec=spec_load(spec_path);raw=read(manifest);payload=read(payload_path);out=empty_output(output)
    if raw["inputs"]!=ref(inputs_path) or payload["mask_manifest"]!=ref(manifest):raise ValueError("mask review binding")
    actual={r["id"]:r for r in raw["rows"]}
    if {r["id"] for r in payload["rows"]}!=set(actual) or len(payload["rows"])!=len(actual):raise ValueError("mask review denominator")
    for r in payload["rows"]:
        x=actual[r["id"]];checked(x["review_page"]);checked(x["artifact"])
        if r["frames"]!=x["review_frames"]:raise ValueError("review frame mismatch")
        r["artifact"]=x["artifact"];r["page"]=x["review_page"]
    payload.update(inputs=ref(inputs_path),spec=ref(spec_path),payload=ref(payload_path),human_labels=False,pixel_ground_truth=False)
    write(out/"review.json",payload);return {"review":ref(out/"review.json"),"N":len(actual)}

def review_kit(spec_path,score_path,output):
    import cv2
    import numpy as np
    spec=spec_load(spec_path);score=read(score_path);out=empty_output(output)
    pages=[];slots=[];items=[]
    for row in score["rows"]:
        if not row.get("review_page"):continue
        p=checked(row["review_page"]);img=cv2.imread(str(p))
        # Keep original worst-frame target and VFI output at their original resolution.
        w=spec["profile"]["width"]
        panel=np.concatenate([img[:,w:2*w],img[:,3*w:4*w]],axis=1)
        panel[:24]=255
        cv2.putText(panel,row["id"]+" frame "+str(row["review_frame"]),(3,16),cv2.FONT_HERSHEY_SIMPLEX,.42,(0,0,0),1)
        slots.append(panel);items.append({"id":row["id"],"frame":row["review_frame"],"source":row["review_page"]})
    for start in range(0,len(slots),8):
        batch=slots[start:start+8]
        while len(batch)<8:batch.append(np.full_like(slots[0],255))
        sheet=np.concatenate([np.concatenate(batch[i:i+2],axis=1) for i in range(0,8,2)],axis=0)
        p=out/("A4_review_"+str(start//8)+".jpg");cv2.imwrite(str(p),sheet,[cv2.IMWRITE_JPEG_QUALITY,95])
        pages.append({"file":ref(p),"items":items[start:start+8]})
    write(out/"pages.json",{"score":ref(score_path),"pages":pages,"meaning":"Original target (left) and VFI reconstructed target (right), preregistered worst triple"})
    return {"pages":ref(out/"pages.json"),"review_items":len(items)}

def compatibility(spec_path,output):
    import numpy as np
    from acwm_eval.openloop_ab import pixel_metrics,jepa_similarity,motion_smoothness,subject_consistency,rmfa
    from .bindings import controls
    spec=spec_load(spec_path);out=empty_output(output)
    old=spec["legacy"];inputs=load(old["inputs"])["rows"];first=inputs[0]
    rgb=np.load(checked({"path":first["rgb"],"sha256":first["rgb_sha256"]}))
    pixel=load(old["pixel"])["rows"][0]["cases"];deltas={}
    for c,old_value in pixel.items():
        actual=pixel_metrics(rgb,controls(rgb,c),eta=spec["protocol"]["eta"])
        for key in ["psnr","ssim","mmse"]:
            deltas["pixel_"+c+"_"+key]=abs(actual[key]-old_value[key])
    fsets={}
    for x in load(old["A3"])["rows"]:
        z=np.load(checked({"path":x["feature"],"sha256":x["feature_sha256"]}))
        fsets.setdefault(x["task"],{}).setdefault(x["control"],[]).append(z["feature"])
    ag=load(old["A3"])["aggregates"]
    for t,f in fsets.items():
        for label,c in [("self","original"),("static_vs_original","static")]:
            r=jepa_similarity(f[c],f["original"])
            deltas["A3_"+t+"_"+label]=abs(r["jepa_similarity"]-ag[t][label]["jepa_similarity"])
    for x in load(old["A4"])["rows"]:
        if x["id"]!=first["id"]:continue
        mid=np.load(checked({"path":x["reconstruction"],"sha256":x["reconstruction_sha256"]}))
        r=motion_smoothness(controls(rgb,x["control"]),mid)
        deltas["A4_"+x["control"]]=abs(r["score"]-x["score"])
    for x in load(old["A6"])["rows"]:
        if x["id"]!=first["id"]:continue
        features=np.load(checked({"path":x["feature"],"sha256":x["feature_sha256"]}))
        r=subject_consistency(features,dynamic_degree=x["motion"]["dynamic_degree"],gamma=spec["protocol"]["gamma"])
        deltas["A6_"+x["control"]]=abs(r["score"]-x["score"])
    flows={(r["id"],r["control"]):r for r in load(old["flow"])["rows"]}
    masks={r["id"]:r for r in load(old["mask"])["rows"]}
    params={k:spec["protocol"][k] for k in ["tau","floor","window_pairs","stride_pairs"]}
    for x in load(old["B2"])["rows"]:
        sid=x["id"];mr=masks[sid];mask=np.load(checked({"path":mr["mask_path"],"sha256":mr["mask_sha256"]}))["mask"]
        def flow(c):
            fr=flows[(sid,c)]
            return np.load(checked({"path":fr["path"],"sha256":fr["sha256"]}))["flow"].astype(np.float64)
        g,p=flow("original"),flow("static");r=rmfa(g,p,mask,**params)
        deltas["B2_"+sid]=abs(r["score"]-x["static_score"])
    if max(deltas.values())>1e-10:raise ValueError("legacy numeric parity failed")
    result={"status":"PASS","max_abs_delta":max(deltas.values()),"deltas":deltas,
            "frozen_bindings":spec["bindings"],"readers_rerun":False,
            "boundary":"saved intermediates/controls only, no new qualification or pixel truth"}
    write(out/"verification.json",result);return result

def a4_review(spec_path,payload_path,output):
    spec=spec_load(spec_path);payload=read(payload_path);out=empty_output(output);kit=load(payload["kit"])
    expected={(i["id"],i["frame"]) for p in kit["pages"] for i in p["items"]}
    actual={(r["id"],r["frame"]) for r in payload["rows"]}
    if expected!=actual or len(actual)!=len(payload["rows"]) or payload["reviewer_type"]!="AI_GPT":raise ValueError("A4 review population")
    for page in kit["pages"]:
        checked(page["file"])
        for i in page["items"]:checked(i["source"])
    write(out/"review.json",{**payload,"payload":ref(payload_path),"spec":ref(spec_path)})
    return {"review":ref(out/"review.json"),"reviewed":len(actual)}

def publish(spec_path,payload_path,output):
    """Publish mutable machine pointers only after immutable evidence verifies."""
    import shutil
    from datetime import datetime,timezone
    spec=spec_load(spec_path);payload=read(payload_path);out=empty_output(output)
    matrix=load(payload["matrix"]);verify=load(payload["verification"]);audit=load(payload["audit"])
    checked(payload["report"])
    if verify["pipeline_execution"]!="PASS" or audit["pipeline_execution"]!="PASS":raise ValueError("verification required")
    if matrix["N_cells"]!=len(spec["tasks"])*len(spec["metrics"]):raise ValueError("matrix incomplete")
    if matrix["spec"]!=ref(spec_path) or verify["spec"]!=ref(spec_path) or audit["spec"]!=ref(spec_path):raise ValueError("evidence binding")
    state_path=checked(payload["state_before"]);recovery_path=checked(payload["recovery_before"])
    state=read(state_path);recovery=read(recovery_path)
    shutil.copy2(state_path,out/"project-state.before.json");shutil.copy2(recovery_path,out/"recovery.before.json")
    now=datetime.now(timezone.utc).isoformat()
    state.update(payload["state_patch"]);state["updated_at"]=now
    state["evidence_boundary"]+=payload["evidence_boundary_append"]
    entry={**payload["recovery_entry"],"updated_at":now,"matrix":payload["matrix"],"verification":payload["verification"],
           "audit":payload["audit"],"report":payload["report"],"payload":ref(payload_path)}
    if "metric_first_expansion_v1" in recovery:raise ValueError("annex pointer already exists")
    recovery["metric_first_expansion_v1"]=entry
    recovery.update(updated_at=now,stage=state["stage"],current_issue="First A/B2 batch delivered with explicit input/mask/statistical limits; historical D2-D4 deferred.")
    # Do not change historical goal_complete or any prior outcomes/costs.
    state_path.write_text(json.dumps(state,ensure_ascii=False,indent=2)+"\n")
    recovery_path.write_text(json.dumps(recovery,ensure_ascii=False,indent=2)+"\n")
    mirror=Path(payload["state_mirror"])
    shutil.copy2(state_path,mirror)
    write(out/"project-state.after.json",state);write(out/"recovery.after.json",recovery)
    write(out/"receipt.json",{"status":"PASS","spec":ref(spec_path),"payload":ref(payload_path),
          "before_state":ref(out/"project-state.before.json"),"before_recovery":ref(out/"recovery.before.json"),
          "after_state":ref(state_path),"after_recovery":ref(recovery_path),"mirror_state":ref(mirror),
          "historical_goal_complete_preserved":recovery.get("goal_complete"),"post_run":False})
    return {"receipt":ref(out/"receipt.json"),"first_batch_complete":entry["first_batch_complete"]}
