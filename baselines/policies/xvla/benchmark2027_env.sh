#!/usr/bin/env bash
# Creates only a new dedicated environment. Never updates the borrowed consumer env.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TARGET="${XVLA_ENV_DIR:-./runs/xvla-env}"
if [[ ${1:-check} == create ]]; then
 [[ ! -e "$TARGET" ]] || { echo 'Refusing to recreate an existing environment'; exit 2; }
 BORROW="$(cd "${XVLA_TORCH_ENV:?Set XVLA_TORCH_ENV to the existing Torch environment}" && pwd)"
 CUDA_VISIBLE_DEVICES='' "$BORROW/bin/python" -c 'import torch,torchvision;assert torch.__version__=="2.7.1+cu128" and torch.version.cuda=="12.8";print(torch.__file__,torchvision.__version__)'
 uv venv --python "${XVLA_PYTHON_BASE:-python3.11}" "$TARGET"
 printf '%s\n' "$BORROW/lib/python3.11/site-packages" > "$TARGET/lib/python3.11/site-packages/readonly_torch_dependency_overlay.pth"
 export UV_CACHE_DIR="${XVLA_UV_CACHE:-./runs/cache/uv}"
 export UV_LINK_MODE=copy
 uv pip install --python "$TARGET/bin/python" --no-deps -r "$HERE/requirements.ee20.txt" --index-url "${XVLA_PACKAGE_INDEX:-https://mirrors.aliyun.com/pypi/simple}"
fi
# CUDA availability remains a property of the allocated worker, not this CPU check.
CUDA_VISIBLE_DEVICES='' "$TARGET/bin/python" - <<'PY'
import sys,json,torch,torchvision,transformers,accelerate,timm,einops
print(json.dumps({'python':sys.executable,'torch':torch.__version__,'torch_file':torch.__file__,
 'torchvision':torchvision.__version__,'compiled_cuda':torch.version.cuda,
 'transformers':transformers.__version__,'accelerate':accelerate.__version__,
 'execution_device':'cpu','gpu_qualification':False}))
PY
