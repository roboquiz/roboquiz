# Current review-only training draft; select/audit the next dataset before launch.
export XVLA_EE20_PROFILE=pending
export XVLA_MODEL_PATH="${XVLA_MODEL_PATH:?Set XVLA_MODEL_PATH to the X-VLA checkpoint directory}"
export XVLA_PYTHON="${XVLA_PYTHON:-${XVLA_ENV_DIR:-./runs/xvla-env}/bin/python}"
export NNODES="${NNODES:-2}"
