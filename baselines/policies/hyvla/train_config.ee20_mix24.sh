# Full2400 training pool; all scientific settings remain in native Hy-VLA config.
source ./runs
export HYVLA_PRETRAIN=./runs
export CUDA_HOME=./workspace
export CUDA_INC_PATH="$CUDA_HOME/targets/x86_64-linux/include"
export PATH="$HYVLA_UV_ENV/bin:$CUDA_HOME/bin:$PATH"
