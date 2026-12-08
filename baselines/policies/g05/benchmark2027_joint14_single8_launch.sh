#!/usr/bin/env bash
set -euo pipefail
: "${G05_RUN_ROOT:?}" "${G05_CPU_GATE:?}" "${G05_SOURCE_IDENTITY:?}" "${G05_TRAINING_AUTHORIZATION:?}"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
E="${G05_PYTHON:-./runs/bin/python}"
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=7 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUBLAS_WORKSPACE_CONFIG=:4096:8
export G05_TARGET_GLOBAL_BATCH=128 G05_ACTION_REPRESENTATION=joint14_absolute
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$HERE:$HERE/G05/src:$HERE/G05:$HERE/G05/scripts"
export G05_TASK_PROFILE=benchmark2027_joint14_mix24_fm_only_100k_single8
export G05_OUTPUT_DIR="$G05_RUN_ROOT" EXP_NAME=native
export XDG_CACHE_HOME="./runs"
export HF_HOME="$XDG_CACHE_HOME/hf" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
# One node: local links apply; no inter-node RDMA qualification claim.
export NCCL_DEBUG=INFO NCCL_IB_DISABLE=1 CUDA_DEVICE_MAX_CONNECTIONS=1
[[ "${WORLD_SIZE:-1}" == 1 && "${RANK:-0}" == 0 ]]
mkdir -p "$G05_RUN_ROOT/launch/node_0" "$G05_RUN_ROOT/preflight" "$TRITON_CACHE_DIR" "$HF_HOME"
exec > >(tee -a "$G05_RUN_ROOT/launch/node_0/entrypoint.log") 2>&1
trap 'rc=$?; echo "$rc" > "$G05_RUN_ROOT/launch/node_0/exit_code.txt"' EXIT
nvidia-smi --query-gpu=index,name,uuid,pci.bus_id,memory.total,memory.used --format=csv
"$E" - <<'PY'
import torch,sys,accelerate,json,os
from pathlib import Path
from benchmark2027_data import sha256,MIX24_DATASET
from benchmark2027_joint14 import STATS_SHA
assert torch.cuda.is_available() and torch.version.cuda=='12.8' and torch.cuda.device_count()==8
identity=json.loads(Path(os.environ['G05_SOURCE_IDENTITY']).read_text())
here=Path(os.environ['PYTHONPATH'].split(':')[0])
for name,item in identity['baseline_files'].items():assert sha256(here/name)==item['sha256'],name
cpu=json.loads(Path(os.environ['G05_CPU_GATE']).read_text())
auth=json.loads(Path(os.environ['G05_TRAINING_AUTHORIZATION']).read_text())
assert cpu['status']=='PASS' and cpu['action_representation']=='joint14_absolute'
assert cpu['dataset']==MIX24_DATASET and cpu['normalization_sha256']==STATS_SHA
assert auth['formal_training_authorized'] and auth['old_ee20_job_stopped']
assert auth['action_representation']=='joint14_absolute' and auth['dataset']==MIX24_DATASET
assert (auth['world_size'],auth['per_gpu_batch'],auth['gradient_accumulation'],auth['global_batch'])==(8,8,2,128)
assert auth['max_steps']==100000 and auth['checkpoint_interval']==5000
print(sys.executable,torch.__version__,torch.version.cuda,accelerate.__version__,flush=True)
PY
Q="$G05_RUN_ROOT/preflight/batch_8";mkdir -p "$Q"
# Every rank runs three disposable native-sampler optimizer updates, diagnostics,
# and a single rank0 native checkpoint save/restore. No EE20 evidence is reused.
timeout --signal=TERM --kill-after=30 2700 "$E" -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=8 \
  "$HERE/benchmark2027_joint14_gpu.py" gpu "$Q" 8 > "$Q/node_0.stdout" 2> "$Q/node_0.stderr"
INFER=none
for BACKEND in pinned_fla torch_reference;do
  D="$G05_RUN_ROOT/preflight/cold_$BACKEND";mkdir -p "$D";cp "$Q/bundle_path.txt" "$D/bundle_path.txt"
  export G05_INFERENCE_BACKEND="$BACKEND"
  set +e
  CUDA_VISIBLE_DEVICES=0 timeout --signal=TERM --kill-after=30 480 "$E" "$HERE/benchmark2027_joint14_gpu.py" cold_a "$D" > "$D/cold_a.stdout" 2> "$D/cold_a.stderr"
  A=$?;echo "$A" > "$D/cold_a.exit"
  B=99
  if [[ "$A" == 0 ]];then
    CUDA_VISIBLE_DEVICES=0 timeout --signal=TERM --kill-after=30 480 "$E" "$HERE/benchmark2027_joint14_gpu.py" cold_b "$D" > "$D/cold_b.stdout" 2> "$D/cold_b.stderr"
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
from benchmark2027_data import MIX24_DATASET
from benchmark2027_joint14 import STATS_SHA
q,d,gate=map(Path,sys.argv[1:4]);backend=sys.argv[4]
ids=[json.loads(p.read_text())for p in q.glob('identity.rank*.json')]
assert len(ids)==8 and {x['rank']for x in ids}==set(range(8)) and len({x['host']for x in ids})==1
forwards=[json.loads(p.read_text())for p in q.glob('forward.rank*.json')]
assert len(forwards)==8 and len(list(q.glob('strict_load.rank*.json')))==8
assert len(list(q.glob('diagnostic.rank*.json')))==8
assert all(f['status']=='PASS' and f['action_representation']=='joint14_absolute' and f['normalization_sha256']==STATS_SHA and f['qualification_optimizer_updates']==3 and f['steady_state_forward_verified'] and f['checkpoint_action_expert'] for f in forwards)
assert json.loads((q/'native_save_restore.json').read_text())['status']=='PASS'
comparison=json.loads((d/'cold_comparison.json').read_text())
assert all(comparison[k] for k in ['bitwise_equal','input_equal','noise_equal','initial_buffers_equal','kernel_plan_equal'])
for name in ('cold_a','cold_b'):
 assert json.loads((d/f'{name}.json').read_text())['observation_only_bitwise_equal']
gate.write_text(json.dumps(dict(status='PASS',action_representation='joint14_absolute',dataset=MIX24_DATASET,normalization_sha256=STATS_SHA,world_size=8,nodes=1,single_node_verified=True,rdma_verified=False,rdma_applicability='not_applicable_single_node',per_gpu_batch=8,gradient_accumulation=2,global_batch=128,qualification_optimizer_updates=3,steady_state_forward_verified=True,ee20_evidence_reused=False,inference_backend=backend,cold_evidence=str(d)),indent=2))
PYGATE
export G05_RUN_MODE=formal NCCL_DEBUG_FILE="$G05_RUN_ROOT/launch/nccl.%h.%p.log"
# Formal training starts fresh from the strict base; qualification weights are never initialization.
"$E" -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=8 \
  "$HERE/benchmark2027_train.py" model.batch_size=8 model.grad_accumulation_steps=2 \
  benchmark2027_training_draft.formal_training_authorized=true \
  "benchmark2027_training_draft.inference_backend=$INFER"
