"""CPU scoring consumes complete registered denominators; never calls GPU."""
from pathlib import Path
from .artifacts import ref,read,load,write,checked,empty_output
from .contracts import spec_load,validate_rgb_time,expected_windows
from .bindings import controls

def arrays(item,spec):
    import numpy as np
    v=np.load(checked({"path":item["rgb"],"sha256":item["rgb_sha256"]}))
    t=np.load(checked({"path":item["times"],"sha256":item["times_sha256"]}))
    validate_rgb_time(v,t,spec["profile"])
    return v,t

def read_records(manifests,name,inputs_ref):
    result=load(manifests[name])
    if result["inputs"]!=inputs_ref: raise ValueError("readout input mismatch")
    rows=result["rows"];lookup={(r["id"],r["control"]):r for r in rows}
    if len(lookup)!=len(rows): raise ValueError("duplicate readout")
    for r in rows: checked(r["artifact"])
    return lookup

def run(args):
    import numpy as np
    import cv2
    from acwm_eval.openloop_ab import pixel_metrics,jepa_similarity,motion_smoothness,subject_consistency,rmfa
    spec=spec_load(args.spec);package=read(args.inputs);out=empty_output(args.output)
    if package["spec"]!=ref(args.spec): raise ValueError("spec mismatch")
    metric=args.metric;protocol=spec["protocol"]
    manifests=read(args.reads) if args.reads else {}
    reader_name={"A3":"A3","A4":"A4","A6":"A6","B2":"flow"}.get(metric)
    reads=read_records(manifests,reader_name,ref(args.inputs)) if reader_name else {}
    masks=read_records(manifests,"mask",ref(args.inputs)) if metric=="B2" else {}
    reviews={}
    if metric=="B2":
        review=read(args.review)
        if review["mask_manifest"]!=manifests["mask"] or review["reviewer_type"]!="AI_GPT":
            raise ValueError("mask visual review binding")
        reviews={r["id"]:r for r in review["rows"]}
        if len(reviews)!=len(review["rows"]): raise ValueError("duplicate review")
    rows=[];sets={}
    for item in package["rows"]:
        sid=item["id"];task=item["task"]
        row={"id":sid,"task":task,"status":"READOUT_PENDING","values":None}
        if item["status"]!="READY":
            row.update(status=item["status"],reason=item.get("reason"))
            if metric=="B2":
                row["N_expected_windows"]=expected_windows(spec["profile"]["frame_count"],protocol)
                row["windows"]=[{"start_pair":i,"status":"INELIGIBLE_INPUT","score":None,"reason":item.get("reason")} for i in range(0,spec["profile"]["frame_count"]-protocol["window_pairs"],protocol["stride_pairs"])]
            rows.append(row);continue
        video,times=arrays(item,spec)
        if metric=="pixel":
            cases={c:pixel_metrics(video,controls(video,c),eta=protocol["eta"]) for c in protocol["controls_pixel"]}
            own=cases["original"]
            if abs(own["psnr"]-100)>1e-8 or abs(own["ssim"]-1)>1e-8 or own["mmse"]!=0:
                raise ValueError("self pixel control mismatch")
            row.update(status="PASS_ENGINEERING",values=cases)
        elif metric=="B2":
            n=expected_windows(len(video),protocol);row["N_expected_windows"]=n
            review=reviews.get(sid,{})
            if review.get("decision")!="ACCEPTED_ESTIMATED_SAMPLED":
                row.update(status="DEFERRED_VALIDITY",reason=review.get("reason","mask review missing"),
                           windows=[{"start_pair":i,"status":"READOUT_PENDING","score":None} for i in range(0,len(video)-protocol["window_pairs"],protocol["stride_pairs"])])
                rows.append(row);continue
            if any((sid,c) not in reads for c in protocol["controls_gpu"]) or (sid,"original") not in masks:
                row.update(reason="required flow/mask missing",windows=[{"start_pair":i,"status":"READOUT_PENDING","score":None} for i in range(0,len(video)-protocol["window_pairs"],protocol["stride_pairs"])]);rows.append(row);continue
            raw_mask=np.load(checked(masks[(sid,"original")]["artifact"]))
            if not np.array_equal(raw_mask["times"],times): raise ValueError("mask time mismatch")
            mask=raw_mask["mask"]
            h,w=spec["profile"]["flow_hw"]
            if mask.dtype!=bool or mask.shape!=(len(video),h,w): raise ValueError("mask grid")
            expected=np.stack([cv2.resize(m.astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST).astype(bool) for m in raw_mask["mask_rgb"]])
            if not np.array_equal(mask,expected) or not np.array_equal(raw_mask["mask_rgb"],(raw_mask["logits"]>0).any(axis=1)):
                raise ValueError("mask/logit or resize mismatch")
            flows={}
            for c in protocol["controls_gpu"]:
                z=np.load(checked(reads[(sid,c)]["artifact"]))
                if z["flow"].shape!=(len(video)-1,h,w,2) or not np.isfinite(z["flow"]).all(): raise ValueError("flow shape/finite")
                if not np.array_equal(z["pair_timestamps"],np.stack([times[:-1],times[1:]],-1)): raise ValueError("flow time mismatch")
                flows[c]=z["flow"].astype(np.float64)
            params={k:protocol[k] for k in ("tau","floor","window_pairs","stride_pairs")}
            results={}
            for c in protocol["controls_gpu"]:
                value=rmfa(flows["original"],flows[c],mask,**params)
                if len(value["windows"])!=n: raise ValueError("lost B2 denominator")
                dest=out/(sid+"_"+c+"_active.npz");np.savez_compressed(dest,active_mask=value.pop("active_mask"))
                value["active_mask"]=ref(dest);results[c]=value
            row.update(status="AVAILABLE_CONDITIONAL",values=results,mask_review=review,
                       reader_validity="SAMPLED_AI_VISUAL_SUPPORT_NOT_PIXEL_GT",
                       windows=results["static"]["windows"])
        else:
            cases={}
            for c in protocol["controls_gpu"]:
                if (sid,c) not in reads: continue
                record=reads[(sid,c)];z=np.load(checked(record["artifact"]))
                if metric=="A3":
                    f=z["feature"]
                    sets.setdefault(task,{}).setdefault(c,[]).append(f)
                    cases[c]={"feature":record["artifact"],"raw_norm":record["raw_norm"]}
                elif metric=="A4":
                    value=motion_smoothness(controls(video,c),z["middle"])
                    cases[c]=value
                    if c=="original":
                        index=int(np.argmin([r["ssim"] for r in value["per_triple"]]))
                        mid=index+2
                        sheet=np.concatenate([video[mid-1],video[mid],video[mid+1],z["middle"][index]],axis=1)
                        head=np.full((24,sheet.shape[1],3),255,np.uint8)
                        cv2.putText(head,sid+" worst triple "+str(mid)+" : endpoints / true / endpoint / VFI",(5,16),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,0),1)
                        p=out/(sid+"_worst_vfi.jpg");cv2.imwrite(str(p),cv2.cvtColor(np.concatenate([head,sheet]),cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,95])
                        row["review_page"]=ref(p);row["review_frame"]=mid
                elif metric=="A6":
                    cases[c]=subject_consistency(z["features"],dynamic_degree=record["motion"]["dynamic_degree"],gamma=protocol["gamma"])
                    cases[c]["motion"]=record["motion"]
            row.update(status="PASS_ENGINEERING" if len(cases)==len(protocol["controls_gpu"]) else "READOUT_PENDING",values=cases)
        rows.append(row)
    aggregates={}
    if metric=="A3":
        for task,cfg in spec["tasks"].items():
            s=sets.get(task,{});N=len(cfg["episodes"])
            valid=all(len(s.get(c,[]))==N for c in protocol["controls_gpu"]) and N>=2
            aggregates[task]={"status":"AVAILABLE_DIAGNOSTIC" if valid else "READOUT_PENDING","expected":N,
                "observed":{c:len(s.get(c,[])) for c in protocol["controls_gpu"]},"unit":"set",
                "statistical_support":"INSUFFICIENT_N2_CORRELATED_SIMULATION","self":jepa_similarity(s["original"],s["original"]) if valid else None,
                "static_vs_original":jepa_similarity(s["static"],s["original"]) if valid else None}
    result={"schema":"acwm_score_stage_v1","metric":metric,"spec":ref(args.spec),"inputs":ref(args.inputs),
            "read_manifests":manifests,"review":ref(args.review) if args.review else None,
            "expected_samples":package["expected_samples"],"rows":rows,"aggregates":aggregates,
            "evidence_scope":spec["evidence_scope"],"prediction_status":spec["prediction_status"]}
    write(out/"result.json",result)
    return {"metric":metric,"result":ref(out/"result.json"),"rows":len(rows),"statuses":{s:sum(r["status"]==s for r in rows) for s in sorted({r["status"] for r in rows})}}
