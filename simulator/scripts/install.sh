#!/usr/bin/env bash
set -euo pipefail

export PIP_USER=0
export PYTHONNOUSERSITE=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SIM_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
ISAACLAB_RL_FRAMEWORK="${ISAACLAB_RL_FRAMEWORK:-none}"
ISAACLAB_REPO="${ROBOQUIZ_ISAACLAB_REPO:-https://github.com/ucwxb/IsaacLab.git}"
ISAACLAB_COMMIT="afca7b09d60d8beb9c1cb28b43066499940b969b"
CUROBO_REPO="${ROBOQUIZ_CUROBO_REPO:-https://github.com/ucwxb/curobo.git}"
CUROBO_COMMIT="d17b54ce32cba095c0b000c4c58777075d11de0e"

info()  { echo -e "\e[1;32m>>> $*\e[0m"; }
warn()  { echo -e "\e[1;33m>>> $*\e[0m"; }
error() { echo -e "\e[1;31m[ERROR] $*\e[0m"; exit 1; }

pip_install() { python -m pip install "$@"; }

pin_runtime_deps() {
  pip_install \
    "numpy==1.26.0" "packaging==23.0" "typing_extensions==4.12.2" \
    "filelock==3.13.1" "websockets==12.0" "click==8.1.7" "psutil==5.9.8" \
    "wheel==0.45.1" "starlette==0.45.3" "scipy==1.15.3" "warp-lang==1.11.0" \
    "onnx>=1.18,<1.22" "ipython<9" "virtualenv==20.30.0"
  python -m pip uninstall -y python-discovery 2>/dev/null || true
}

clone_pinned() {
  local url="$1" commit="$2" dest="$3"
  if [[ -e "$dest/.git" ]] || [[ -d "$dest" && -n "$(ls -A "$dest" 2>/dev/null)" ]]; then
    info "Found existing $dest, keeping it."
    return 0
  fi
  info "Cloning $url @ $commit -> $dest"
  git init -q "$dest"
  git -C "$dest" remote add origin "$url"
  git -C "$dest" fetch --no-tags --depth=1 origin "$commit"
  git -C "$dest" checkout --detach "$commit"
}

setup_base_deps() {
  info "[1/5] Installing base Python requirements..."
  pip_install --upgrade pip
  pip_install -r "$SIM_DIR/scripts/requirements.txt"
  pip_install opencv-python-headless==4.11.0.86 pillow matplotlib "scipy==1.15.3" scikit-learn
}

setup_isaacsim() {
  if ! python -m pip show isaacsim 2>/dev/null | grep -q "5.1.0"; then
    info "[2/5] Installing PyTorch (cu128) + Isaac Sim 5.1..."
    pip_install "numpy==1.26.0" "typing_extensions==4.12.2" "filelock==3.13.1"
    pip_install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 \
      --index-url https://download.pytorch.org/whl/cu128
    pip_install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com
    pin_runtime_deps
  else
    warn "[2/5] IsaacSim 5.1.0 already installed, skipping."
  fi
}

setup_isaaclab() {
  mkdir -p "$SIM_DIR/third_party"
  clone_pinned "$ISAACLAB_REPO" "$ISAACLAB_COMMIT" "$SIM_DIR/third_party/IsaacLab"
  if ! python -m pip show isaaclab &>/dev/null; then
    info "[3/5] Installing IsaacLab..."
    (cd "$SIM_DIR/third_party/IsaacLab" && OMNI_KIT_ACCEPT_EULA=YES TERM=xterm-256color ./isaaclab.sh --install "$ISAACLAB_RL_FRAMEWORK")
    pin_runtime_deps
  else
    warn "[3/5] IsaacLab already installed, skipping."
  fi
}

setup_curobo() {
  mkdir -p "$SIM_DIR/third_party"
  clone_pinned "$CUROBO_REPO" "$CUROBO_COMMIT" "$SIM_DIR/third_party/curobo"
  if ! python - << 'CHK' &>/dev/null
from curobo.batch_motion_planner import BatchMotionPlanner
from curobo.inverse_kinematics import InverseKinematics
CHK
  then
    info "[4/5] Installing cuRobo..."
    python -m pip uninstall -y nvidia-curobo curobo 2>/dev/null || true
    (cd "$SIM_DIR/third_party/curobo" && pip_install -e ".[cu12]" --no-build-isolation)
    pin_runtime_deps
  else
    warn "[4/5] cuRobo already installed, skipping."
  fi
}

setup_metrics() {
  info "[5/5] Installing root RoboQuiz editable package..."
  pip_install -e "$SIM_DIR/.." --no-deps
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  echo "Usage: $0 [--all | --from <base_deps|isaacsim|isaaclab|curobo|metrics>]"
  exit 0
fi

step="${1:-all}"
[[ "$step" == "--all" || "$step" == "-i" || "$step" == "--install" ]] && step="base_deps"
[[ "$step" == "--from" ]] && step="${2:-base_deps}"

case "$step" in
  all|base_deps) setup_base_deps; setup_isaacsim; setup_isaaclab; setup_curobo; setup_metrics ;;
  isaacsim)      setup_isaacsim; setup_isaaclab; setup_curobo; setup_metrics ;;
  isaaclab)      setup_isaaclab; setup_curobo; setup_metrics ;;
  curobo)        setup_curobo; setup_metrics ;;
  metrics)       setup_metrics ;;
  *) error "Unknown step: $step" ;;
esac

info "RoboQuiz simulator installation completed."
