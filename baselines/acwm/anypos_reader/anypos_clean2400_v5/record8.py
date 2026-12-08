"""Unique-attempt CPU/A800 recorder; only owns its child process group."""
import argparse,fcntl,hashlib,json,os,signal,socket,subprocess,time,traceback
from pathlib import Path
def write(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,indent=2,ensure_ascii=False)+"\n")
def sha(p):
 h=hashlib.sha256()
 with Path(p).open("rb") as f:
  for b in iter(lambda:f.read(8*1024**2),b""):h.update(b)
 return h.hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument("--run",type=Path,required=True);p.add_argument("--identity",required=True);p.add_argument("--parent",required=True);p.add_argument("--reason",required=True);p.add_argument("--seconds",type=int,required=True);p.add_argument("--a800",action="store_true");p.add_argument("--result",type=Path);p.add_argument("command",nargs=argparse.REMAINDER);a=p.parse_args()
 assert a.identity.startswith(("roboquiz","roboexam","benchmark2027")) and (a.run/"provenance/governance/run_claim.json").is_file()
 assert not (a.run/"provenance/governance/post_gate.json").exists()
 j=a.run/"jobs"/a.identity;j.mkdir(parents=True,exist_ok=False);cmd=a.command[1:] if a.command[:1]==["--"] else a.command
 env=os.environ.copy();env.update(PYTHONNOUSERSITE="1",PYTHONDONTWRITEBYTECODE="1",OMP_NUM_THREADS="8",MKL_NUM_THREADS="8",OPENBLAS_NUM_THREADS="1",HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false",WANDB_MODE="disabled")
 if not a.a800:env["CUDA_VISIBLE_DEVICES"]=""
 else:env["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
 start=time.time();proc=None;code=1;peak=0;gpu=None;timed=False
 info=dict(identity=a.identity,parent=a.parent,reason=a.reason,argv=cmd,cwd=os.getcwd(),code_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),resource="A800" if a.a800 else "CPU",seconds_limit=a.seconds,host=socket.gethostname(),environment={k:env.get(k) for k in ["CUDA_VISIBLE_DEVICES","PYTHONNOUSERSITE","OMP_NUM_THREADS","HF_HUB_OFFLINE","PYTHONPATH"]})
 write(j/"command.json",info)
 try:
  if a.a800:
   gpu=subprocess.check_output(["nvidia-smi","--query-gpu=uuid,name,memory.total","--format=csv,noheader,nounits"],text=True).strip().splitlines()
   req=os.environ.get("ROBOQUIZ_REQUIRE_GPU_NAME","");min_mb=int(os.environ.get("ROBOQUIZ_MIN_VRAM_MB","16000"))
   assert (not req or all(req in g for g in gpu)) and int(gpu[0].split(",")[-1])>=min_mb,gpu
  write(j/"resource_before.json",{"gpu":gpu,"start_unix":start})
  with (j/"stdout.log").open("wb") as out,(j/"stderr.log").open("wb") as err,(j/"telemetry.jsonl").open("x") as tele:
   proc=subprocess.Popen(cmd,env=env,stdout=out,stderr=err,start_new_session=True)
   write(j/"process.json",{"pid":proc.pid,"pgid":proc.pid,"started_unix":start})
   while proc.poll() is None:
    if a.a800:
     try:
      s=subprocess.check_output(["nvidia-smi","--query-gpu=memory.used,utilization.gpu","--format=csv,noheader,nounits"],text=True,timeout=10).strip()
      peak=max(peak,max(int(line.split(",")[0]) for line in s.splitlines()));tele.write(json.dumps({"time":time.time(),"sample":s})+"\n");tele.flush()
     except Exception as e:tele.write(json.dumps({"time":time.time(),"error":repr(e)})+"\n")
    if time.time()-start>a.seconds:
     timed=True;os.killpg(proc.pid,signal.SIGTERM)
     try:proc.wait(timeout=30)
     except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
     break
    time.sleep(5)
   code=proc.returncode
   if code==0 and a.result:
    result=json.loads(a.result.read_text());assert result["pipeline_execution"]=="PASS"
    write(j/"postcondition.json",{"result":str(a.result),"sha256":sha(a.result),"status":"PASS"})
 except Exception:
  (j/"failure.log").write_text(traceback.format_exc());code=1
 finally:
  if proc is not None and proc.poll() is None:
   os.killpg(proc.pid,signal.SIGTERM)
   try:proc.wait(timeout=30)
   except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
  end=time.time();row={**info,"started_unix":start,"ended_unix":end,"wall_seconds":end-start,"exit_status":code,"timeout":timed,"A800_GPU_bound_seconds":(end-start)*len(gpu) if a.a800 else 0,"peak_device_memory_MiB":peak,"gpu":gpu,"currency_cost":None}
  write(j/"exit.json",row)
  with (a.run/"resource_usage.lock").open("a") as f:
   fcntl.flock(f,fcntl.LOCK_EX)
   with (a.run/"resource_usage.jsonl").open("a") as g:g.write(json.dumps(row)+"\n")
  if code:
   with (a.run/"failure_register.jsonl").open("a") as f:f.write(json.dumps({"identity":a.identity,"evidence":str(j),"exit":code,"classification":"TO_DIAGNOSE"})+"\n")
 print(json.dumps(row),flush=True);raise SystemExit(code)
if __name__=="__main__":main()
