#!/usr/bin/env bash
set -euo pipefail
: "${G05_RUN_ROOT:?}" "${G05_CPU_GATE:?}" "${G05_SOURCE_IDENTITY:?}"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
E="${G05_PYTHON:-./runs/bin/python}"
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$HERE:$HERE/G05/src:$HERE/G05:$HERE/G05/scripts"
export G05_TASK_PROFILE=benchmark2027_ee20_mix24_fm_only_100k
export G05_OUTPUT_DIR="$G05_RUN_ROOT" EXP_NAME=native
export XDG_CACHE_HOME="./runs"
export HF_HOME="$XDG_CACHE_HOME/hf" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export NCCL_DEBUG=INFO NCCL_IB_DISABLE=0 NCCL_SOCKET_IFNAME=eth0
export CUDA_DEVICE_MAX_CONNECTIONS=1
NODE_RANK=${RANK:-0};NNODES=${WORLD_SIZE:-2}
MASTER_HOST=${MASTER_ADDR:?};MASTER_TCP=${MASTER_PORT:-23456}
[[ "$NNODES" == 2 && "$NODE_RANK" -le 1 ]]
mkdir -p "$G05_RUN_ROOT/launch/node_$NODE_RANK" "$TRITON_CACHE_DIR" "$HF_HOME" "$G05_RUN_ROOT/preflight"
exec > >(tee -a "$G05_RUN_ROOT/launch/node_$NODE_RANK/entrypoint.log") 2>&1
trap 'rc=$?; echo "$rc" > "$G05_RUN_ROOT/launch/node_$NODE_RANK/exit_code.txt"' EXIT
export NCCL_DEBUG_FILE="$G05_RUN_ROOT/preflight/nccl.%h.%p.log"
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
# Each candidate is a fresh disposable model. On measured OOM only, use the agreed batch/GA fallback.
for BATCH in 16 8 4 2 1; do
  Q="$G05_RUN_ROOT/preflight/batch_$BATCH"
  mkdir -p "$Q"
  export NCCL_DEBUG_FILE="$Q/nccl.%h.%p.log"
  set +e
  timeout --signal=TERM --kill-after=60 2400 "$E" -m torch.distributed.run --nnodes=2 --nproc-per-node=8 \
    --node-rank="$NODE_RANK" --master-addr="$MASTER_HOST" --master-port="$MASTER_TCP" \
    "$HERE/benchmark2027_mix24_gpu.py" gpu "$Q" "$BATCH" > "$Q/node_$NODE_RANK.stdout" 2> "$Q/node_$NODE_RANK.stderr"
  RC=$?
  set -e
  echo "$RC" > "$Q/node_$NODE_RANK.exit"
  if [[ "$NODE_RANK" == 0 ]]; then
    for ((i=0;i<120;i++)); do [[ -f "$Q/node_1.exit" ]] && break; sleep 1; done
    [[ -f "$Q/node_1.exit" ]] || { echo 'peer missing exit'; exit 10; }
    "$E" - "$Q" "$BATCH" <<'PY'
import json,sys,re
from pathlib import Path
q=Path(sys.argv[1]);b=int(sys.argv[2]);rc=[int((q/f'node_{i}.exit').read_text()) for i in range(2)]
if rc==[0,0]:
 ids=[json.loads(p.read_text()) for p in q.glob('identity.rank*.json')]
 assert len(ids)==16 and len({i['host'] for i in ids})==2
 logs='\n'.join(p.read_text(errors='replace') for p in q.glob('nccl.*.log'))
 assert re.search(r'Using network IB\b',logs) and not re.search(r'Using network Socket\b',logs),'Actual RDMA transport not demonstrated'
 assert len(list(q.glob('forward.rank*.json')))==16
 decision={'action':'pass','batch':b,'ga':16//b,'world_size':16,'rdma_verified':True}
else:
 logs='\n'.join(p.read_text(errors='replace') for p in q.glob('node_*.stderr'))
 oom=bool(re.search(r'out of memory|OutOfMemoryError',logs,re.I))
 decision={'action':'retry_oom' if oom and b>1 else 'fail','batch':b,'exit_codes':rc,'oom':oom}
(q/'decision.json').write_text(json.dumps(decision,indent=2))
PY
  fi
  for ((i=0;i<180;i++)); do [[ -f "$Q/decision.json" ]] && break; sleep 1; done
  ACTION=$("$E" -c 'import json,sys;print(json.load(open(sys.argv[1]))["action"])' "$Q/decision.json")
  if [[ "$ACTION" == pass ]]; then break; fi
  [[ "$ACTION" == retry_oom ]] || { echo "preflight failed: $Q"; exit 11; }
done
[[ "$ACTION" == pass ]] || exit 12
if [[ "$NODE_RANK" == 0 ]]; then
  CUDA_VISIBLE_DEVICES=0 "$E" "$HERE/benchmark2027_mix24_gpu.py" cold_a "$Q" > "$Q/cold_a.stdout" 2> "$Q/cold_a.stderr"
  CUDA_VISIBLE_DEVICES=0 "$E" "$HERE/benchmark2027_mix24_gpu.py" cold_b "$Q" > "$Q/cold_b.stdout" 2> "$Q/cold_b.stderr"
  "$E" - "$Q" "$G05_RUN_ROOT/preflight/gpu_gate.json" <<'PY'
from pathlib import Path
import json,sys
from benchmark2027_data import MIX24_DATASET,MIX24_STATS_SHA
q=Path(sys.argv[1]);d=json.loads((q/'decision.json').read_text())
assert json.loads((q/'cold_comparison.json').read_text())['bitwise_equal']
assert json.loads((q/'native_save_restore.json').read_text())['status']=='PASS'
d.update(status='PASS',dataset=MIX24_DATASET,normalization_sha256=MIX24_STATS_SHA,per_gpu_batch=d['batch'],gradient_accumulation=d['ga'],qualification_optimizer_updates=1,formal_optimizer_updates=0)
Path(sys.argv[2]).write_text(json.dumps(d,indent=2))
PY
fi
export G05_GPU_GATE="$G05_RUN_ROOT/preflight/gpu_gate.json"
for ((i=0;i<1800;i++)); do [[ -f "$G05_GPU_GATE" ]] && break; sleep 1; done
[[ -f "$G05_GPU_GATE" ]] || exit 13
GA=$((16/BATCH))
export G05_RUN_MODE=formal
export NCCL_DEBUG_FILE="$G05_RUN_ROOT/launch/nccl.%h.%p.log"
# Start from the verified original base. Disposable qualification state is never resumed.
"$E" -m torch.distributed.run --nnodes=2 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_HOST" --master-port="$((MASTER_TCP+1))" \
  "$HERE/benchmark2027_train.py" "model.batch_size=$BATCH" "model.grad_accumulation_steps=$GA"
