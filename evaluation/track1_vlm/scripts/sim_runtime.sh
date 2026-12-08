#!/usr/bin/env bash
# Launch the simulator side of one episode (called by agentbench.sim.session; not meant to be run by hand).
#
#   sim_runtime.sh PROJECT_ROOT NATIVE_ROOT SIM_PYTHON GPU -m agentbench.runtime.server ...
#
# The session already exports CUDA_VISIBLE_DEVICES, TMPDIR, XDG_CACHE_HOME and HF_HOME from the machine file and
# strips credentials. This script adds the Isaac Sim / RoboDojo process settings the paper runs used and starts
# the server with the simulator client's Python. E2RUA_RUNTIME_ROOT names the directory whose `XPolicyLab/` package
# is put on the path (the bench sets it to the machine file's runtime_root or native_root, the RoboDojo checkout;
# default: NATIVE_ROOT).
set -euo pipefail
AB_PROJECT_ROOT="$1"
AB_NATIVE_ROOT="$2"
AB_SIM_PYTHON="$3"
AB_SIM_GPU="$4"
shift 4
AB_RUNTIME_ROOT="${E2RUA_RUNTIME_ROOT:-$AB_NATIVE_ROOT}"
export AB_EVALUATOR_RUNTIME_ROOT="$AB_RUNTIME_ROOT"
: "${XDG_CACHE_HOME:=${TMPDIR:-/tmp}/e2rua-cache}"
export XDG_CACHE_HOME

# RoboDojo client settings (one environment per process, evaluation seed 0, ARX X5).
export ROBODOJO_ROOT="$AB_NATIVE_ROOT"
export ROBODOJO_SIM_ENV="$(dirname "$(dirname "$AB_SIM_PYTHON")")"
export PATH="$(dirname "$AB_SIM_PYTHON"):$PATH"
export ROBODOJO_NUM_ENVS=1 ROBODOJO_MAX_BASH_RETRIES=0 EVAL_SEED=0 ENV_CFG=arx_x5
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 CUDA_DEVICE_ORDER=PCI_BUS_ID DO_NOT_TRACK=1
# compiled-extension caches (e.g. cuRobo kernels): kept when the environment already names them
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$XDG_CACHE_HOME/torch_extensions}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$XDG_CACHE_HOME/triton}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$XDG_CACHE_HOME/cuda}" MPLCONFIGDIR="${MPLCONFIGDIR:-$XDG_CACHE_HOME/matplotlib}"
export no_proxy="127.0.0.1,localhost${no_proxy:+,$no_proxy}" NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"

# Isaac Sim (Kit) settings: one GPU, path tracing, no registry refresh, caches under XDG_CACHE_HOME.
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y
export ROBODOJO_UNTILED_CAMERAS=0 ROBODOJO_PATH_TRACING=1
ROBODOJO_KIT_ARGS="--/crashreporter/enabled=false --/rtx-transient/resourcemanager/enableTextureStreaming=false"
ROBODOJO_KIT_ARGS="$ROBODOJO_KIT_ARGS --/renderer/multiGpu/enabled=false --/renderer/activeGpu=${AB_SIM_GPU} --/physics/cudaDevice=0"
ROBODOJO_KIT_ARGS="$ROBODOJO_KIT_ARGS --/app/updateOrder/checkForHydraRenderComplete=1000 --/app/renderer/waitIdle=true --/app/hydraEngine/waitIdle=true"
ROBODOJO_KIT_ARGS="$ROBODOJO_KIT_ARGS --portable-root ${XDG_CACHE_HOME}/isaac-kit"
ROBODOJO_KIT_ARGS="$ROBODOJO_KIT_ARGS --/exts/omni.kit.registry.nucleus/cachePath=${XDG_CACHE_HOME}/isaac-registry --/exts/omni.kit.registry.nucleus/cachePrune/enabled=false"
ROBODOJO_KIT_ARGS="$ROBODOJO_KIT_ARGS --/app/extensions/registryEnabled=false"
ROBODOJO_KIT_ARGS="$ROBODOJO_KIT_ARGS --/log/file=${AB_EPISODE_ROOT}/private/kit.log"
export ROBODOJO_KIT_ARGS

# The simulator never sees model credentials.
for AB_ENV_NAME in $(compgen -e); do
  case "$AB_ENV_NAME" in
    *API_KEY*|*API_TOKEN*|*SECRET*|*PASSWORD*|*AUTH_TOKEN*) unset "$AB_ENV_NAME" ;;
  esac
done
export CUDA_VISIBLE_DEVICES="$AB_SIM_GPU"
# The native import starts at client_server, while that package also imports XPolicyLab.utils.client_server by
# its full name: keep both package roots on the path.
export PYTHONPATH="$AB_PROJECT_ROOT/src:$AB_PROJECT_ROOT/vendor/gpt_as_policy:$AB_NATIVE_ROOT:$AB_RUNTIME_ROOT:$AB_RUNTIME_ROOT/XPolicyLab/utils:$AB_NATIVE_ROOT/third_party/curobo"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
exec "$AB_SIM_PYTHON" -B "$@" --kit_args "$ROBODOJO_KIT_ARGS"
