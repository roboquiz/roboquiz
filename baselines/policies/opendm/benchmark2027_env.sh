#!/usr/bin/env bash
set -euo pipefail
ENV_DIR="${OPENDM_UV_ENV:-./runs}"
[[ "$ENV_DIR" == ./runs ]] || { echo 'Use the designated uv_env root' >&2; exit 2; }
if [[ "${1:-verify}" == create ]]; then
    [[ ! -e "$ENV_DIR" ]] || { echo 'Refusing to modify an existing/shared environment' >&2; exit 2; }
    uv venv --python "${OPENDM_PYTHON_BASE:-python3.11}" "$ENV_DIR"
    uv pip install --python "$ENV_DIR/bin/python" torch==2.7.1 torchvision==0.22.1 \
        --index-url https://download.pytorch.org/whl/cu128
    uv pip install --python "$ENV_DIR/bin/python" transformers==5.3.0 accelerate==1.14.0 tokenizers==0.22.1 \
        peft==0.19.1 numpy==2.2.6 pyarrow==25.0.1 av==15.1.0 scipy==1.16.2 \
        pillow==11.3.0 safetensors==0.7.0 tyro==1.0.16 flask==3.1.3 loguru==0.7.3 megfile==5.0.18 orjson==3.13.0 \
        albumentations==2.0.8 albucore==0.0.24
fi
"$ENV_DIR/bin/python" - <<'PY'
import sys, torch, transformers, accelerate, json, os
identity=dict(python=sys.executable,torch=torch.__version__,cuda=torch.version.cuda,
    cuda_available=torch.cuda.is_available(),visible_gpus=torch.cuda.device_count(),
    transformers=transformers.__version__,accelerate=accelerate.__version__)
print(json.dumps(identity,indent=2))
assert torch.version.cuda=='12.8'
if os.environ.get('DM05_EXPECT_GPU')=='1':
    assert torch.cuda.is_available() and torch.cuda.device_count()>0
PY
