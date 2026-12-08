"""Full-denominator three-valued gate decisions; no trajectory inputs."""
import argparse,csv
from pathlib import Path
from .common import read,write,sha
from .rules import apply,summary
def main():
 p=argparse.ArgumentParser()
 for n in ["inputs","perceptual","sam","qwen","freeze","output"]:p.add_argument("--"+n,required=True)
 a=p.parse_args();out=Path(a.output);out.mkdir();data=read(a.inputs);f=read(a.freeze)
 pe=read(a.perceptual)["rows"];sa=read(a.sam)["rows"];qw=read(a.qwen)["rows"]
 assert set(pe)==set(sa)==set(qw)=={x["id"] for x in data["rows"]}
 rows=[]
 for x in data["rows"]:
  y=apply(pe[x["id"]],sa[x["id"]],qw[x["id"]],x["physical_time"],f["thresholds"])
  rows.append({"id":x["id"],"group":x["group"],"lane":x["lane"],"synthetic":x["synthetic"],"source_file_sha256":x["file_sha256"],**y})
 result={"pipeline_execution":"PASS","qualification":f["qualification"],"qualified_action_following":f["qualification"]["qualified_action_following"],"split":data["split"],"freeze_sha256":sha(a.freeze),"rows":rows,"all_inputs":summary(rows),"original":summary([x for x in rows if not x["synthetic"]]),"synthetic":summary([x for x in rows if x["synthetic"]]),"references":{getattr(a,n):sha(getattr(a,n)) for n in ["inputs","perceptual","sam","qwen","freeze"]},"selection_uncertainty_note":"conditional metrics are not full-cohort action-following; unknown labels and automatic reader error are distinct"}
 write(out/"result.json",result)
 with (out/"decisions.csv").open("x") as h:
  w=csv.DictWriter(h,fieldnames=["id","synthetic","quality","motion","eef","arm","overall"]);w.writeheader()
  for r in rows:w.writerow({"id":r["id"],"synthetic":r["synthetic"],**r["gates"],"overall":r["overall"]})
if __name__=="__main__":main()
