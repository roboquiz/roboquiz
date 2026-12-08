"""Validation-only actual EE readout; never imported by a visual reader."""
import argparse,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from .common import read,write,sha
from .trajectory import differences
def main():
 p=argparse.ArgumentParser()
 for n in ["config","anypos","output"]:p.add_argument("--"+n,required=True)
 a=p.parse_args();c=read(a.config);pred=read(a.anypos);out=Path(a.output);out.mkdir();rows={}
 for row in c["cohort"]:
  if row["lane"]!="reference" or row["id"] not in pred["readouts"]:continue
  manifest=read(row["reference_manifest"]);assert sha(manifest["reference_manifest"])==manifest["reference_manifest_sha256"]
  cap=Path(manifest["reference_manifest"]).parent
  source=cap/"action_pair_a/eef_command_state.npz";binding=cap/"fk_command_binding_preflight.json"
  if not source.is_file() or not binding.is_file():
   rows[row["id"]]={"status":"UNKNOWN","reason":"actual EE state or delta convention missing"};continue
  states=np.load(source)["state"];b=read(binding);assert states.shape==(289,2,7)
  idx=np.array([f["source_index"] for f in manifest["frames"]]);time=idx*.04
  assert np.allclose(time,row["physical_time"],atol=1e-12,rtol=0)
  frames=np.load(row["source_array"])
  for j,f in enumerate(manifest["frames"]):
   assert sha(f["source_file"])==f["source_file_sha256"]
   rgb=np.asarray(Image.fromarray(np.load(f["source_file"])["cam_head"]).resize((320,256),Image.Resampling.BILINEAR))
   assert np.array_equal(rgb,frames[j])
  poses=[]
  for arm in [0,1]:
   raw=states[idx,arm]
   delta=np.array(b["sources"][arm]["delta_matrix"],dtype=float)
   assert delta.shape==(3,3) and np.allclose(delta.T@delta,np.eye(3),atol=1e-6)
   rdelta=Rotation.from_quat(raw[:,[4,5,6,3]]).as_matrix()
   actual=rdelta@delta.T
   poses.append(np.concatenate([raw[:,:3],actual[:,:,:2].transpose(0,2,1).reshape(-1,6)],-1))
  target=np.concatenate(poses,-1);pp=pred["readouts"][row["id"]];assert sha(pp["path"])==pp["sha256"]
  y=np.load(pp["path"]);assert np.array_equal(y["time"],np.array(row["physical_time"]))
  stats,d,angles,valid=differences(y["pose"][1:],target[1:])
  np.savez_compressed(out/(row["id"]+".npz"),actual_pose=target,predicted_pose=y["pose"],time=time,position_m=d,rotation_deg=angles,valid=valid)
  rows[row["id"]]={"status":"ACTUAL_EE_DIAGNOSTIC","metrics":stats,"binding":"same source index 6k; captured actual get_delta_endpose world XYZ/quaternion; undo recorded right-multiplied delta rotation; no target/command used","sources":{str(p):sha(p) for p in [source,binding,Path(row["reference_manifest"])]}}
 write(out/"result.json",{"pipeline_execution":"PASS","rows":rows,"N_evaluated_GT":len(rows),"reader_inputs_unchanged":True,"oracle_only_for_validation":True,"not_formal_B1_qualification":True})
if __name__=="__main__":main()
