"""Execution and validity are separate in every task/metric cell."""
from collections import Counter
from pathlib import Path
from .artifacts import ref,read,load,checked,write,empty_output
from .contracts import spec_load,expected_windows
from .scoring import arrays

def verify(args):
    spec=spec_load(args.spec);inputs=read(args.inputs);stages=read(args.reads);out=empty_output(args.output)
    expected={t+"_"+str(e) for t,c in spec["tasks"].items() for e in c["episodes"]}
    if {r["id"] for r in inputs["rows"]}!=expected or len(inputs["rows"])!=len(expected):raise ValueError("input denominator")
    for r in inputs["rows"]:
        if r["status"]=="READY":arrays(r,spec)
    results={}
    for metric,r in stages.items():
        score=load(r)
        if score["metric"]!=metric or score["spec"]!=ref(args.spec) or score["inputs"]!=ref(args.inputs):raise ValueError("score binding")
        if {x["id"] for x in score["rows"]}!=expected or len(score["rows"])!=len(expected):raise ValueError("score denominator")
        for rr in score["read_manifests"].values():
            raw=load(rr)
            for x in raw["rows"]:checked(x["artifact"])
        for x in score["rows"]:
            if x.get("review_page"):checked(x["review_page"])
            if metric=="B2":
                if len(x["windows"])!=x["N_expected_windows"] or x["N_expected_windows"]!=expected_windows(spec["profile"]["frame_count"],spec["protocol"]):raise ValueError("window denominator")
                if x["values"]:
                    for case in x["values"].values():checked(case["active_mask"])
                elif any(w["score"] is not None for w in x["windows"]):raise ValueError("unknown imputed")
        results[metric]={"score":r,"status_counts":dict(Counter(x["status"] for x in score["rows"]))}
    if set(stages)!={"pixel","A3","A4","A6","B2"}:raise ValueError("stage population incomplete")
    result={"pipeline_execution":"PASS","spec":ref(args.spec),"stages":results,
            "expected_tasks":len(spec["tasks"]),"expected_samples":len(expected),
            "reader_validity":"per metric; execution includes explicit abstention, not all-domain reliability",
            "AIHC_jobs":0,"formal_split":"NOT_RUN"}
    write(out/"verification.json",result);return result

def cell(spec,task,metric,rows,aggregate=None):
    key={"A1":"psnr","A2":"ssim","A5":"mmse"}.get(metric)
    counts=dict(Counter(r["status"] for r in rows))
    available=sum(r["values"] is not None for r in rows)
    result={"task":task,"metric":metric,"expected_videos":len(spec["tasks"][task]["episodes"]),
            "pipeline_execution":"PASS_EXPLICIT_RESULTS_OR_DEFERRALS","available_videos":available,
            "status_counts":counts,"evidence_scope":"engineering_controls","prediction_status":"PREDICTION_NOT_AVAILABLE",
            "protocol":spec["protocol"]["id"],"input_coverage":{"valid":sum(r["status"]!="INELIGIBLE_INPUT" for r in rows),"expected":len(rows)},
            "unknown_reasons":[{"id":r["id"],"status":r["status"],"reason":r.get("reason")} for r in rows if r["values"] is None],
            "metric_result":"CONTROL_VALUES_ONLY" if available else "NO_USABLE_CONTROL_VALUE",
            "reader_validity":"DETERMINISTIC_ALIGNED_RGB_METRIC","migration_cost":"low: common adapter, no per-task Python",
            "next_minimum_action":"Use aligned prediction/reference for actual model evaluation; retain profile binding."}
    if key:result["values"]={r["id"]:{c:v[key] for c,v in r["values"].items()} for r in rows if r["values"]}
    elif metric=="A3":
        result.update(values=aggregate,metric_result=aggregate["status"],reader_validity=aggregate["statistical_support"],
            next_minimum_action="No ranking from N=2 correlated controls; a scientifically registered larger independent set would be needed.")
    else:
        result["values"]={r["id"]:r["values"] for r in rows}
        if metric=="A4":result.update(reader_validity="CONDITIONAL_VFI_RECONSTRUCTION; worst triple AI inspected; rapid/near-camera arm blur",
            migration_cost="low execution, moderate diagnostic review",next_minimum_action="Interpret VFI score jointly with reconstruction artifacts; not task success.")
        if metric=="A6":result.update(reader_validity="CONDITIONAL_DINO_AND_MOTION_GATE; stack gamma unchanged; not calibrated per new task",
            next_minimum_action="Keep raw consistency, dynamic_degree and gate separate; no all-task calibration claim.")
        if metric=="B2":
            result["window_counts"]=dict(Counter(w["status"] for r in rows for w in r["windows"]))
            result["expected_windows"]=sum(r["N_expected_windows"] for r in rows)
            result.update(reader_validity="SAMPLED_AI_ESTIMATED_MASK_SUPPORT_ONLY" if available else "DEFERRED_MASK_OR_INPUT",
                migration_cost="same fixed prompts; per-video review needed; defective masks deferred without tuning",
                next_minimum_action="Use only accepted masks conditionally. Deferred samples require separate mask development/qualification, not current-test tuning.")
    if available==0:result["next_minimum_action"]="Retain explicit missing reasons; do not substitute samples or impute a score."
    return result

def report(args):
    spec=spec_load(args.spec);stages=read(args.reads);out=empty_output(args.output)
    data={m:load(r) for m,r in stages.items()};matrix=[]
    for task in spec["tasks"]:
        for metric in spec["metrics"]:
            stage="pixel" if metric in ("A1","A2","A5") else metric
            rows=[r for r in data[stage]["rows"] if r["task"]==task]
            matrix.append(cell(spec,task,metric,rows,data[stage]["aggregates"].get(task)))
    if len(matrix)!=len(spec["tasks"])*len(spec["metrics"]):raise ValueError("matrix denominator")
    result={"schema":"acwm_task_metric_matrix_v1","spec":ref(args.spec),"stages":stages,"matrix":matrix,
            "N_tasks":len(spec["tasks"]),"N_cells":len(matrix),"no_unconditional_cross_task_macro":True}
    write(out/"matrix.json",result)
    lines=["# A/B2 indomain cross-scene engineering matrix","",
           "Simulation controls only; no ACWM predictions. PASS means complete explicit results/deferrals, not universal reader reliability.",
           "A3 N=2 correlated sets support execution only. A4 interpolation artifacts reviewed. A6 raw/motion/gate retained.",
           "B2 masks received selected-frame AI review, not full-frame or pixel truth.","",
           "| Task | Metric | Available / expected videos | Result | Video statuses |",
           "|---|---|---|---|---|"]
    lines+=["| "+r["task"]+" | "+r["metric"]+" | "+str(r["available_videos"])+"/"+str(r["expected_videos"])+" | "+r["metric_result"]+" | "+str(r["status_counts"])+" |" for r in matrix]
    (out/"matrix.md").write_text("\n".join(lines)+"\n")
    return {"matrix":ref(out/"matrix.json"),"N_cells":len(matrix)}
