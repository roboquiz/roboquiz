"""Diagnostics against explicitly typed AI/synthetic reference annotations."""
import argparse,math
from pathlib import Path
from .common import read,write,sha
from .rules import conjunction
def wilson(k,n):
 if not n:return None
 z=1.959963984540054;p=k/n;d=1+z*z/n
 center=(p+z*z/(2*n))/d;half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
 return [center-half,center+half]
def main():
 p=argparse.ArgumentParser()
 for n in ["decisions","inputs","labels","output"]:p.add_argument("--"+n,required=True)
 a=p.parse_args();ds=read(a.decisions);inputs={x["id"]:x for x in read(a.inputs)["rows"]};labs=read(a.labels)
 domains={}
 for domain in ["GT","ACWM","synthetic"]:
  rows=[r for r in ds["rows"] if ("synthetic" if r["synthetic"] else "GT" if r["lane"]=="reference" else "ACWM")==domain]
  gates={}
  for g in ["quality","motion","eef","arm","overall"]:
   nknown=agree=fp=ff=ab=label_unknown=0;errors=[]
   for row in rows:
    x=inputs[row["id"]];truth=(labs["synthetic_labels"][x["control"]] if x["synthetic"] else labs["rows"][x["id"]])
    truth=conjunction([truth[v] for v in ["quality","motion","eef","arm"]]) if g=="overall" else truth[g]
    got=row["overall"] if g=="overall" else row["gates"][g]
    ab+=int(got=="UNKNOWN")
    if truth=="UNKNOWN":label_unknown+=1;continue
    nknown+=1;agree+=int(truth==got)
    fp+=int(truth=="FAIL" and got=="PASS");ff+=int(truth=="PASS" and got=="FAIL")
    if got!=truth:errors.append({"id":row["id"],"annotation":truth,"gate":got})
   gates[g]={"N_all":len(rows),"N_reference_known":nknown,"N_reference_unknown":label_unknown,"N_abstained":ab,"coverage":(len(rows)-ab)/len(rows) if rows else None,"agreement_on_known":agree/nknown if nknown else None,"agreement_wilson_descriptive":wilson(agree,nknown),"false_pass":fp,"false_fail":ff,"disagreements":errors}
  domains[domain]={"annotation_role":"construction" if domain=="synthetic" else "AI_GPT_not_human_ground_truth","gates":gates}
 real=[r for r in ds["rows"] if not r["synthetic"]];n=len(real)
 fp=sum(domains[d]["gates"]["overall"]["false_pass"] for d in ["GT","ACWM"])
 ff=domains["GT"]["gates"]["overall"]["false_fail"]
 ab=sum(r["overall"]=="UNKNOWN" for r in real)
 limited=n>0 and fp==0 and ff==0 and ab/n<=.25
 write(a.output,{"pipeline_execution":"PASS","split":ds["split"],"domains":domains,"limited_pilot_criterion_pass":limited,"criterion_counts":{"N_original":n,"false_pass":fp,"GT_false_fail":ff,"abstentions":ab},"reader_validity":"AI_REFERENCED_SMALL_PILOT_ONLY" if limited else "LIMITED_CRITERION_NOT_MET","scope":"fixed stack_bowls camera/start-pose; correlated source family; not formal B1 or population accuracy","wilson_limitation":"descriptive under binomial assumption; source correlation and AI reference errors are not represented","references":{getattr(a,k):sha(getattr(a,k)) for k in ["decisions","inputs","labels"]}})
if __name__=="__main__":main()
