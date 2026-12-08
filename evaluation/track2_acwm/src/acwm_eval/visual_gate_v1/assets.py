"""Hash-preserving retrieval of two missing frozen evaluator assets."""
import argparse, subprocess
from pathlib import Path
from .common import write,sha
ASSETS={
 "musiq/musiq_spaq_ckpt-358bb6af.pth":("https://hf-mirror.com/chaofengc/IQA-PyTorch-Weights/resolve/main/musiq_spaq_ckpt-358bb6af.pth","358bb6af275e28ea56821d44fb55c6cb83645db11f394d3ad65b2d149965ab50"),
 "sam3/sam3.pt":("https://modelscope.cn/models/facebook/sam3/resolve/master/sam3.pt","9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e"),
}
def main():
 p=argparse.ArgumentParser();p.add_argument("--root",required=True);p.add_argument("--output",required=True);p.add_argument("--asset",choices=list(ASSETS),required=True);a=p.parse_args()
 out=Path(a.output);out.mkdir();dest=Path(a.root)/a.asset
 url,expected=ASSETS[a.asset];tmp=out/"download.part"
 write(out/"request.json",{"url":url,"expected_sha256":expected,"destination":str(dest),"model_change":False})
 if dest.exists():
  assert sha(dest)==expected
 else:
  dest.parent.mkdir(parents=True,exist_ok=True)
  subprocess.run(["curl","--fail","--location","--silent","--show-error","--connect-timeout","30","--max-time","1500","--output",str(tmp),url],check=True)
  actual=sha(tmp);write(out/"download_hash.json",{"sha256":actual,"bytes":tmp.stat().st_size})
  assert actual==expected,"asset hash mismatch"
  assert not dest.exists();tmp.rename(dest)
 write(out/"result.json",{"pipeline_execution":"PASS","path":str(dest),"sha256":sha(dest),"bytes":dest.stat().st_size})
if __name__=="__main__":main()
