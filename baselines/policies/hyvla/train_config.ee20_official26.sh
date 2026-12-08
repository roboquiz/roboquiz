export HYVLA_EE20=1
export HYVLA_UV_ENV=./runs
export HYVLA_PRETRAIN=./runs
export NNODES=2 NPROC_PER_NODE=8 HYVLA_DATASET_PROFILE=official26
export CUDA_HOME=./workspace
export CUDA_INC_PATH="$CUDA_HOME/targets/x86_64-linux/include"
export PATH="$HYVLA_UV_ENV/bin:$CUDA_HOME/bin:$PATH"
