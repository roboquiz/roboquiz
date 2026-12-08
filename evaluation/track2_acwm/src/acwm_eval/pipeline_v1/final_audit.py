"""Postcondition audits: pinned scorer parity, full denominators and resources."""
from collections import Counter
from pathlib import Path
import sys
from .artifacts import read,load,checked,write,ref,empty_output,sha
from .contracts import spec_load,expected_windows
from .scoring import arrays

def run(spec_path,inputs_path,paths,output):
    import numpy as np
    spec=spec_load(spec_path); inputs=read(inputs_path); out=empty_output(output)
    stages={}
    for p in paths:
        d=read(p); m=d["metric"]
        if m in stages or d["inputs"]!=ref(inputs_path) or d["spec"]!=ref(spec_path):
            raise ValueError("stage index binding")
        stages[m]=ref(p)
    if set(stages)!={"pixel","A3","A4","A6","B2"}:raise ValueError("stage population")
    ready={r["id"]:r for r in inputs["rows"] if r["status"]=="READY"}
    expected={t+"_"+str(e) for t,c in spec["tasks"].items() for e in c["episodes"]}
    if {r["id"] for r in inputs["rows"]}!=expected or len(expected)!=len(inputs["rows"]):raise ValueError("population")
    if "stack_blocks" in spec["tasks"] or "stack_bowls" not in spec["tasks"] or any(c["subset"]!="indomain" for c in spec["tasks"].values()):
        raise ValueError("user cohort correction")
    sources=read(Path(inputs_path).parent/"source_bindings.json")
    if {r["id"] for r in sources}!=set(ready):raise ValueError("source population")
    for r in sources:
        if r["subset"]!="indomain" or "/indomain/" not in r["hdf5"]["path"]:raise ValueError("source subset")
        checked(r["hdf5"]);checked(r["manifest"])
        _,times=arrays(ready[r["id"]],spec)
        if not np.array_equal(times,np.asarray(r["actual_times"])):raise ValueError("real source time")
    for r in list(spec["legacy"].values())+list(spec["stack_bowls_baseline"].values()):checked(r)
    score=load(stages["B2"])
    if score["inputs"]!=ref(inputs_path) or len(score["rows"])!=len(expected):raise ValueError("B2 index")
    raw={k:load(v) for k,v in score["read_manifests"].items()}
    flows={(r["id"],r["control"]):r for r in raw["flow"]["rows"]}
    masks={r["id"]:r for r in raw["mask"]["rows"]}
    review=load(score["review"])
    decisions={r["id"]:r["decision"] for r in review["rows"]}
    if set(decisions)!=set(ready):raise ValueError("review coverage")
    upstream=Path(spec["run"]).parents[1]/"benchmark2027_acwm_c3_worldsimprobe_reuse_pilot_v1/provenance/upstream/WorldSimProbe_d881a733"
    source=upstream/"src/worldsimprobe/evaluation/task2_action_source/robotseg_flow.py"
    if sha(source)!=load(spec["legacy"]["B2"])["upstream_scorer_sha256"]:raise ValueError("pinned official scorer changed")
    sys.path.insert(0,str(upstream/"src"))
    from worldsimprobe.evaluation.task2_action_source.robotseg_flow import robotseg_masked_gt_reference_flow_metrics as official
    p=spec["protocol"]; n=expected_windows(spec["profile"]["frame_count"],p)
    maxdelta=0.; comparisons=0; details=[]
    for row in score["rows"]:
        if row["N_expected_windows"]!=n or len(row["windows"])!=n:raise ValueError("full nominal denominator")
        if not row["values"]:
            if any(w["score"] is not None for w in row["windows"]):raise ValueError("unknown imputed")
            continue
        sid=row["id"]
        if decisions[sid]!="ACCEPTED_ESTIMATED_SAMPLED":raise ValueError("unreviewed score")
        mask=np.load(checked(masks[sid]["artifact"]))["mask"]
        g=np.load(checked(flows[(sid,"original")]["artifact"]))["flow"].astype(np.float64)
        for c,case in row["values"].items():
            f=np.load(checked(flows[(sid,c)]["artifact"]))["flow"].astype(np.float64)
            native=official(f,g,mask[:-1]|mask[1:],motion_threshold=p["tau"],motion_floor=p["floor"],
                flow_fps=1/spec["profile"]["dt"],window_sec=p["window_pairs"]*spec["profile"]["dt"],
                window_stride_sec=p["stride_pairs"]*spec["profile"]["dt"])
            if native["window_count"]!=n:raise ValueError("native windows")
            values=[]
            for a,b in zip(native["windows"],case["windows"]):
                if b["status"]=="MEASURED":
                    delta=abs(a["score"]-b["score"]);maxdelta=max(maxdelta,delta);comparisons+=1;values.append(b["score"])
                    if delta>1e-10:raise ValueError("native score delta")
                elif b["score"] is not None:raise ValueError("unknown scored")
            if values and abs(float(np.mean(values))-case["score"])>1e-10:raise ValueError("aggregate")
            if c=="original" and values and case["score"]!=100:raise ValueError("self control")
            active=np.load(checked(case["active_mask"]))["active_mask"]
            wanted=(mask[:-1]|mask[1:])&(np.linalg.norm(g,axis=-1)>p["tau"])
            if not np.array_equal(active,wanted):raise ValueError("GT-only active mask")
        windows=row["windows"]; measured=[w for w in windows if w["status"]=="MEASURED"]
        details.append({"id":sid,"static_score":row["values"]["static"]["score"],"measured_windows":len(measured),
                        "minimum_R":min((w["R"] for w in measured),default=None),
                        "maximum_R":max((w["R"] for w in measured),default=None),
                        "active_counts":[w["active_count"] for w in windows]})
    jobs=[]; bound=0.; cpu=0.; failures=[]
    for path in sorted((Path(spec["run"])/"jobs").glob("benchmark2027_mf_*/exit.json")):
        x=read(path); jobs.append({"exit":ref(path),**x})
        if x["GPU_bound_seconds"]:
            if x["physical_gpu"]!=2 or x["gpu_uuid"]!=spec["budget"]["uuid"]:raise ValueError("GPU resource")
            bound+=x["GPU_bound_seconds"]
        else:cpu+=x["wall_seconds"]
        if x["wall_seconds"]>spec["budget"]["job_seconds"]+30:raise ValueError("job budget")
        if x["exit_status"]!=0:failures.append(x["identity"])
    if bound>spec["budget"]["new_GPU_seconds"]:raise ValueError("total GPU budget")
    window_counts=dict(Counter(w["status"] for r in score["rows"] for w in r["windows"]))
    result={"pipeline_execution":"PASS","spec":ref(spec_path),"inputs":ref(inputs_path),
            "cohort":{"tasks":len(spec["tasks"]),"samples":len(expected),"ready":len(ready),"subset":"indomain","excluded":"stack_blocks","included":"stack_bowls"},
            "native_B2_scorer":ref(source),"official_max_abs_delta":maxdelta,"official_window_comparisons":comparisons,
            "B2_expected_windows":len(expected)*n,"B2_window_counts":window_counts,"B2_diagnostics":details,
            "source_bindings":ref(Path(inputs_path).parent/"source_bindings.json"),
            "unchanged_legacy_bindings":spec["legacy"],"unchanged_science_sources":spec["bindings"],
            "budget":{"RTX4090_GPU_bound_seconds":bound,"budget_seconds":spec["budget"]["new_GPU_seconds"],
                "completed_CPU_or_preflight_wall_seconds":cpu,"cost":None,"historical_cost_ledger_reset":False,
                "note":"GPU-bound wall time, not utilization-integrated compute; historical A800 kept separately in original ledger."},
            "jobs_snapshot":jobs,"preserved_failed_jobs":failures,
            "evidence_boundary":"Simulation engineering controls, sampled AI coarse masks only. No new model prediction, generated-domain reliability or pixel accuracy. Main controlled arms/base only; separate support arm excluded. No formal split or sealing."}
    write(out/"stage_index.json",stages);write(out/"verification.json",result)
    return {"verification":ref(out/"verification.json"),"stage_index":ref(out/"stage_index.json"),"native_max_delta":maxdelta,"window_counts":window_counts}
