我已经提交了，检查一下结果
#!/usr/bin/env bash
# Scheduler runs this same command once per node on a 3-node allocation.
exec 2>&1
set -Eeuo pipefail
trap 'rc=$?; printf "[ERROR] probe node=%s line=%s exit=%s command=%s\n" "${NODE_RANK:-unset}" "$LINENO" "$rc" "$BASH_COMMAND"' ERR
trap 'rc=$?; printf "[EXIT] probe node=%s code=%s\n" "${NODE_RANK:-unset}" "$rc"' EXIT
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${COSMOS_PYTHON:-${WORK_ROOT:-./upstream_sources}/venvs/cosmos3-ready-v2/bin/python}"
NODE_RANK="${NODE_RANK:-${RANK:-}}"; export NODE_RANK
NNODES="${NNODES:-${WORLD_SIZE:-3}}"
[[ "$NNODES" == 3 && "$NODE_RANK" =~ ^[012]$ ]] || { echo '[STOP] Expected 3 nodes and node rank 0,1,2'; exit 2; }
: "${MASTER_ADDR:?Platform must supply MASTER_ADDR}"
: "${MASTER_PORT:?Platform must supply MASTER_PORT}"
[[ "$MASTER_PORT" =~ ^[0-9]+$ ]] && (( MASTER_PORT > 0 && MASTER_PORT <= 65535 )) || { echo '[STOP] Invalid MASTER_PORT'; exit 2; }
[[ -x "$PYTHON_BIN" && -f "$HERE/probe_cloud_video_decode.sh" ]] || { echo '[STOP] Missing Python or single-node probe'; exit 2; }
export PROBE_DISTRIBUTED=1 PROBE_WORKERS="${PROBE_WORKERS:-32}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-eth0}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
unset WORLD_SIZE RANK LOCAL_RANK LOCAL_WORLD_SIZE GROUP_RANK
printf '[BOOT] 3-node decode probe: node=%s master=%s:%s workers_per_node=%s; no GPU training\n' "$NODE_RANK" "$MASTER_ADDR" "$MASTER_PORT" "$PROBE_WORKERS"
exec "$PYTHON_BIN" -m torch.distributed.run --nnodes=3 --node_rank="$NODE_RANK" --nproc_per_node=1 \
 --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" --no-python \
 bash "$HERE/probe_cloud_video_decode.sh"
