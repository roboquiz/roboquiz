export HYVLA_EE20=1
export HYVLA_UV_ENV=./runs
export HYVLA_PRETRAIN=./runs
# Native recipe: 2 nodes x8 ranks x batch8 =128, not Pi05 batch256.
export NNODES=2 NPROC_PER_NODE=8
export HYVLA_DATASET_PROFILE=curated25_v4
export CUDA_HOME=./workspace
export CUDA_INC_PATH="$CUDA_HOME/targets/x86_64-linux/include"
export PATH="$HYVLA_UV_ENV/bin:$CUDA_HOME/bin:$PATH"
