#!/usr/bin/env bash
set -euo pipefail
: "${G05_RUN_ROOT:?}" "${G05_CPU_GATE:?}" "${G05_SOURCE_IDENTITY:?}"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
E="${G05_PYTHON:-./runs/bin/python}"
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=7 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUBLAS_WORKSPACE_CONFIG=:4096:8
export G05_TARGET_GLOBAL_BATCH=128
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$HERE:$HERE/G05/src:$HERE/G05:$HERE/G05/scripts"
export G05_TASK_PROFILE=benchmark2027_ee20_mix24_fm_only_100k_single8
export G05_OUTPUT_DIR="$G05_RUN_ROOT" EXP_NAME=native
export XDG_CACHE_HOME="./runs"
export HF_HOME="$XDG_CACHE_HOME/hf" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
# Single-node NCCL uses local GPU links; no cross-node RDMA qualification claim.
export NCCL_DEBUG=INFO NCCL_IB_DISABLE=1 CUDA_DEVICE_MAX_CONNECTIONS=1
[[ "${WORLD_SIZE:-1}" == 1 && "${RANK:-0}" == 0 ]]
mkdir -p "$G05_RUN_ROOT/launch/node_0" "$G05_RUN_ROOT/preflight" "$TRITON_CACHE_DIR" "$HF_HOME"
exec > >(tee -a "$G05_RUN_ROOT/launch/node_0/entrypoint.log") 2>&1
trap 'rc=$?; echo "$rc" > "$G05_RUN_ROOT/launch/node_0/exit_code.txt"' EXIT
nvidia-smi --query-gpu=index,name,uuid,pci.bus_id,memory.total,memory.used --format=csv
"$E" - <<'PY'
import torch,sys,accelerate,json,os
from pathlib import Path
from benchmark2027_data import sha256
assert torch.cuda.is_available() and torch.version.cuda=='12.8' and torch.cuda.device_count()==8
identity=json.loads(Path(os.environ['G05_SOURCE_IDENTITY']).read_text())
here=Path(os.environ['PYTHONPATH'].split(':')[0])
for name,item in identity['baseline_files'].items():assert sha256(here/name)==item['sha256'],name
print(sys.executable,torch.__version__,torch.version.cuda,accelerate.__version__,flush=True)
PY
# Training-path evidence is reused only after exact source/contract verification.
PRIOR=./checkpoints/training
export G05_REUSED_GPU_RUN="$PRIOR"
Q="$G05_RUN_ROOT/preflight/batch_8";mkdir -p "$Q"
"$E" - "$PRIOR" "$Q" "$HERE" <<'PYREUSE'
from pathlib import Path
import json,sys,hashlib,ast,shutil
prior,q,here=map(Path,sys.argv[1:]);old=json.loads((prior/'source_identity.json').read_text());new=json.loads(Path(__import__('os').environ['G05_SOURCE_IDENTITY']).read_text())
protected=[n for n in old['baseline_files'] if n.startswith(('G05/src/','G05/scripts/','G05/configs/model/','G05/configs/data/')) or n in ['benchmark2027_data.py','benchmark2027_resume.py','benchmark2027_diagnostics.py']]
assert all(old['baseline_files'][n]['sha256']==new['baseline_files'][n]['sha256'] for n in protected)
def fn(path,name):
 tree=ast.parse(path.read_text());return ast.dump(next(x for x in tree.body if isinstance(x,ast.FunctionDef)and x.name==name),include_attributes=False)
oldsource=Path(old['frozen_source'])
for n in ['gpu','config']:assert fn(oldsource/'benchmark2027_mix24_gpu.py',n)==fn(here/'benchmark2027_mix24_gpu.py',n)
for n in ['strict_load','_save_bundle','save_training_bundle']:assert fn(oldsource/'benchmark2027_checkpoint.py',n)==fn(here/'benchmark2027_checkpoint.py',n)
proof=prior/'preflight/batch_8';forwards=[json.loads(p.read_text())for p in proof.glob('forward.rank*.json')]
assert len(forwards)==8 and all(f['qualification_optimizer_updates']==3 and f['checkpoint_action_expert'] and f['native_sampler'] and f['per_gpu_batch']==8 and f['gradient_accumulation']==2 for f in forwards)
assert json.loads((proof/'native_save_restore.json').read_text())['status']=='PASS'
for pattern in ['forward.rank*.json','strict_load.rank*.json','diagnostic.rank*.json','native_save_restore.json','bundle_path.txt']:
 for p in proof.glob(pattern):shutil.copy2(p,q/p.name)
(q/'reused_evidence_identity.json').write_text(json.dumps(dict(prior_run=str(prior),prior_job='qualification-run',protected_training_files=len(protected),training_path_AST_unchanged=True,forward_and_save_proof_reused=True,old_cold_failure_preserved=True,new_inference_checks_required=True),indent=2))
PYREUSE
"$E" -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=8 "$HERE/benchmark2027_mix24_gpu.py" identity "$Q" > "$Q/current_identity.stdout" 2> "$Q/current_identity.stderr"
INFER=none
for BACKEND in pinned_fla torch_reference;do
  D="$G05_RUN_ROOT/preflight/cold_$BACKEND";mkdir -p "$D";cp "$Q/bundle_path.txt" "$D/bundle_path.txt"
  export G05_INFERENCE_BACKEND="$BACKEND"
  set +e
  CUDA_VISIBLE_DEVICES=0 timeout --signal=TERM --kill-after=30 480 "$E" "$HERE/benchmark2027_mix24_gpu.py" cold_a "$D" > "$D/cold_a.stdout" 2> "$D/cold_a.stderr"
  A=$?;echo "$A" > "$D/cold_a.exit"
  B=99
  if [[ "$A" == 0 ]];then
    CUDA_VISIBLE_DEVICES=0 timeout --signal=TERM --kill-after=30 480 "$E" "$HERE/benchmark2027_mix24_gpu.py" cold_b "$D" > "$D/cold_b.stdout" 2> "$D/cold_b.stderr"
    B=$?;echo "$B" > "$D/cold_b.exit"
  fi
  set -e
  if [[ "$A" == 0 && "$B" == 0 ]];then INFER="$BACKEND";break;fi
  echo "Preserved failed inference control: $D (A=$A B=$B)"
done
[[ "$INFER" != none ]] || exit 21
export G05_GPU_GATE="$G05_RUN_ROOT/preflight/gpu_gate.json"
"$E" - "$Q" "$D" "$G05_GPU_GATE" "$INFER" <<'PYGATE'
from pathlib import Path
import json,sys
from benchmark2027_data import MIX24_DATASET,MIX24_STATS_SHA
q,d,gate=map(Path,sys.argv[1:4]);backend=sys.argv[4]
ids=[json.loads(p.read_text())for p in q.glob('current_identity.rank*.json')];assert len(ids)==8 and {x['rank']for x in ids}==set(range(8)) and len({x['host']for x in ids})==1
comparison=json.loads((d/'cold_comparison.json').read_text());assert all(comparison[k] for k in ['bitwise_equal','input_equal','noise_equal','initial_buffers_equal','kernel_plan_equal'])
gate.write_text(json.dumps(dict(status='PASS',dataset=MIX24_DATASET,normalization_sha256=MIX24_STATS_SHA,world_size=8,nodes=1,single_node_verified=True,rdma_verified=False,rdma_applicability='not_applicable_single_node',per_gpu_batch=8,gradient_accumulation=2,global_batch=128,qualification_optimizer_updates=3,steady_state_forward_verified=True,training_qualification_reused_from=str(q/'reused_evidence_identity.json'),inference_backend=backend,cold_evidence=str(d),current_collective_identity_verified=True),indent=2))
PYGATE
export G05_RUN_MODE=formal NCCL_DEBUG_FILE="$G05_RUN_ROOT/launch/nccl.%h.%p.log"
# Fresh original base; the reused qualification checkpoint is never initialization.
"$E" -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=8 "$HERE/benchmark2027_train.py" model.batch_size=8 model.grad_accumulation_steps=2 "benchmark2027_training_draft.inference_backend=$INFER"
