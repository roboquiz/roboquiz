"""Pure decisions; no images, GT, actions or task outcomes enter aggregation."""
import math
def scalar_gate(value,threshold):
 if value is None or not math.isfinite(value):return "UNKNOWN"
 return "PASS" if value>=threshold else "FAIL"
def conjunction(states):
 assert states and set(states)<={"PASS","FAIL","UNKNOWN"}
 return "FAIL" if "FAIL" in states else "PASS" if all(x=="PASS" for x in states) else "UNKNOWN"
def visibility_summary(series,times):
 if len(series)!=len(times) or len(series)<2:raise ValueError("time/visibility contract")
 if not all(math.isfinite(t) for t in times) or any(b<=a for a,b in zip(times,times[1:])):raise ValueError("nonmonotonic time")
 # Right-endpoint frames support physical intervals (t[i-1],t[i]]; exclude conditioning frame.
 duration=times[-1]-times[0];results=[]
 for side in [0,1]:
  observed=0.;gap=longest=0.
  for i in range(1,len(times)):
   dt=times[i]-times[i-1]
   if series[i][side]:observed+=dt;gap=0.
   else:gap+=dt;longest=max(longest,gap)
  results.append({"time_coverage":observed/duration,"longest_missing_seconds":longest})
 return results
def eef_gate(sam,times,coverage,max_gap):
 evidence=visibility_summary(sam["visibility"],times)
 if any(x is None for x in sam["initial_ids_left_right"]):return "UNKNOWN",evidence
 state="PASS" if all(x["time_coverage"]>=coverage and x["longest_missing_seconds"]<=max_gap+1e-8 for x in evidence) else "UNKNOWN"
 # Track failure alone cannot establish that a generated gripper disappeared.
 return state,evidence
def apply(perceptual,sam,qwen,times,thresholds):
 e,evidence=eef_gate(sam,times,thresholds["eef_coverage"],thresholds["eef_max_gap_seconds"])
 gates={"quality":scalar_gate(perceptual["quality_mean"],thresholds["quality"]),"motion":scalar_gate(perceptual["motion_raw"],thresholds["motion"]),"eef":e,"arm":qwen["arm_integrity"]}
 return {"gates":gates,"overall":conjunction(list(gates.values())),"eef_evidence":evidence,"eef_reason":"tracked_support" if e=="PASS" else "insufficient_observability_not_confirmed_collapse"}
def summary(rows):
 n=len(rows);counts={x:sum(r["overall"]==x for r in rows) for x in ["PASS","FAIL","UNKNOWN"]}
 assert sum(counts.values())==n
 return {"N_all":n,"counts":counts,"pass_rate_full_denominator":counts["PASS"]/n if n else None,"unknown_rate":counts["UNKNOWN"]/n if n else None}
