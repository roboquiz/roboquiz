# Prepared for the next dataset; never falls back to old curated25/official26.
export HYVLA_EE20=1 HYVLA_DATASET_PROFILE=relative_pending
export HYVLA_UV_ENV=./runs
export HYVLA_PRETRAIN=./runs
export NNODES=2 NPROC_PER_NODE=8
export CUDA_HOME=./workspace
export CUDA_INC_PATH="$CUDA_HOME/targets/x86_64-linux/include"
export PATH="$HYVLA_UV_ENV/bin:$CUDA_HOME/bin:$PATH"
# Required at dry-run/launch: HYVLA_DATASET_ROOT, HYVLA_EXPECTED_EPISODES,
# HYVLA_EXPECTED_FRAMES, HYVLA_SOURCE_CONTRACT + _SHA256,
# HYVLA_POLICY_STATS + _SHA256. Statistics must be fitted after the new transforms.
