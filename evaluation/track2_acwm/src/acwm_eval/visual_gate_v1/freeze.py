"""Development-only finite calibration and immutable audit snapshot."""
import argparse,itertools,subprocess
from pathlib import Path
from .common import read,write,sha
from .rules import scalar_gate,eef_gate,apply
CANDIDATES={"quality":[.35,.45,.55,.65,.75],"motion":[.5,1.,1.5,2.],"eef_coverage":[.7,.8,.9],"eef_max_gap_seconds":[.48,.96,1.44]}
def main():
 p=argparse.ArgumentParser()
 for n in ["config","runtime","inputs","perceptual","sam","qwen","labels","environment","qualification","output"]:p.add_argument("--"+n,required=True)
 a=p.parse_args();c=read(a.config);data=read(a.inputs);assert data["split"]=="development"
 pe=read(a.perceptual)["rows"];sa=read(a.sam)["rows"];qw=read(a.qwen)["rows"];lab=read(a.labels)
 assert set(pe)==set(sa)==set(qw)=={x["id"] for x in data["rows"]}
 def label(x,g):return (lab["synthetic_labels"][x["control"]] if x["synthetic"] else lab["rows"][x["id"]])[g]
 def counts(g,decisions):
  fp=fn=ab=known=0
  for x,decision in zip(data["rows"],decisions):
   truth=label(x,g)
   if truth=="UNKNOWN":continue
   known+=1;fp+=int(truth=="FAIL" and decision=="PASS");fn+=int(truth=="PASS" and decision!="PASS");ab+=int(decision=="UNKNOWN")
  return [fp,fn,ab],{"known":known,"false_pass":fp,"good_nonpass":fn,"abstentions":ab}
 selected={};search={}
 for g,key in [("quality","quality_mean"),("motion","motion_raw")]:
  search[g]=[]
  for i,t in enumerate(CANDIDATES[g]):
   count,record=counts(g,[scalar_gate(pe[x["id"]][key],t) for x in data["rows"]])
   search[g].append({"threshold":t,**record,"rank":count+[abs(i-(len(CANDIDATES[g])-1)/2),i]})
  selected[g]=min(search[g],key=lambda z:z["rank"])["threshold"]
 search["eef"]=[]
 for i,cov in enumerate(CANDIDATES["eef_coverage"]):
  for j,gap in enumerate(CANDIDATES["eef_max_gap_seconds"]):
   count,record=counts("eef",[eef_gate(sa[x["id"]],x["physical_time"],cov,gap)[0] for x in data["rows"]])
   search["eef"].append({"coverage":cov,"gap":gap,**record,"rank":count+[abs(i-1)+abs(j-1),i,-j]})
 best=min(search["eef"],key=lambda z:z["rank"]);selected.update(eef_coverage=best["coverage"],eef_max_gap_seconds=best["gap"])
 repo=Path(__file__).resolve().parents[6]
 sources={str(p):sha(p) for p in Path(__file__).parent.glob("*.py")}
 for path,digest in c.get("execution_files",{}).items():
  assert sha(path)==digest,path
  sources[path]=digest
 refs={getattr(a,n):sha(getattr(a,n)) for n in ["config","runtime","inputs","perceptual","sam","qwen","labels","environment","qualification"]}
 assert not subprocess.check_output(["git","status","--porcelain"],text=True).strip(),"freeze requires clean code"
 upstream={"path":c["worldarena"],"commit":subprocess.check_output(["git","-C",c["worldarena"],"rev-parse","HEAD"],text=True).strip(),"tracked_diff":subprocess.check_output(["git","-C",c["worldarena"],"status","--porcelain","--untracked-files=no"],text=True).strip()}
 assert upstream["commit"]==c["worldarena_commit"] and not upstream["tracked_diff"]
 assert read(a.environment)["pipeline_execution"]=="PASS"
 qualification=read(a.qualification);assert qualification["holdout_opened"] is False
 weights={v["path"]:sha(v["path"]) for k,v in read(a.runtime).items() if isinstance(v,dict) and "path" in v}
 for v in read(a.runtime).values():
  if isinstance(v,dict) and "path" in v:assert weights[v["path"]]==v["sha256"]
 for pth in Path(c["qwen"]).iterdir():
  if pth.is_file() and pth.suffix in [".safetensors",".json",".txt",".model"]:weights[str(pth)]=sha(pth)
 weights[c["anypos_checkpoint"]]=sha(c["anypos_checkpoint"])
 assert weights[c["anypos_checkpoint"]]=="c1c1e01a420c7dde7254ec9612d96f0deeb70c6e6bc1f35c99e8cf2f58c9e5e7"
 write(a.output,{"pipeline_execution":"PASS","schema":"worldecho-inspired-frozen-v1","config":c,"thresholds":selected,"candidate_search":search,"references":refs,"source_sha256":sources,"weights":weights,"environment_audit":read(a.environment),"qualification":qualification,"upstream":upstream,"code_commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),"holdout_opened":False,"annotation_type":"AI_GPT_not_human_truth","tie_break":"false_pass, good_nonpass, abstentions, central_candidate; lower quality/motion/coverage and wider gap final tie"})
if __name__=="__main__":main()
