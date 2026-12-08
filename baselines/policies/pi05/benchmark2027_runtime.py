"""GPU bootstrap and numerical replay contract; imports only stdlib before exec."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import sys

CUDNN_LIBS = ("libcudnn.so.9", "libcudnn_graph.so.9", "libcudnn_ops.so.9",
    "libcudnn_cnn.so.9", "libcudnn_adv.so.9", "libcudnn_engines_precompiled.so.9",
    "libcudnn_engines_runtime_compiled.so.9", "libcudnn_heuristic.so.9")
DEFAULT_CUDNN = "./workspace"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_new(path, value):
    with Path(path).open("x") as handle:
        json.dump(value, handle, indent=2)


def environment_plan(env, directory, mode, replay=None, cudnn=None, flags=""):
    env, directory = Path(env).resolve(), Path(directory).resolve()
    cudnn = Path(cudnn or DEFAULT_CUDNN).resolve()
    cuda = env / "cuda128_runtime/nvidia/cuda_runtime/lib/libcudart.so.12"
    required = [cuda, *(cudnn / name for name in CUDNN_LIBS)]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Incomplete CUDA/cuDNN library set: {missing}")
    if mode not in ("capture", "replay"):
        raise ValueError("Numerical mode must be capture or replay")
    if any(word in flags for word in ("autotune", "xla_dump")):
        raise ValueError("Conflicting XLA autotune flags; use the numerical profile controls")
    if mode == "replay":
        if not replay:
            raise ValueError("Replay requires a frozen numerical profile")
        manifest = json.loads(Path(replay).read_text())
        cache = Path(replay).parent / "autotune.textproto"
        if not cache.is_file() or sha(cache) != manifest["autotune_sha256"]:
            raise ValueError("Missing or changed replay autotune record")
        flags += f" --xla_gpu_load_autotune_results_from={cache} --xla_gpu_require_complete_aot_autotune_results=true"
    else:
        flags += f" --xla_gpu_dump_autotune_results_to={directory / 'autotune.textproto'}"
    search = [str(cudnn), *map(str, sorted((env / "cuda128_runtime/nvidia").glob("*/lib"))),
              *map(str, sorted((env / "lib/python3.11/site-packages/nvidia").glob("*/lib")))]
    return dict(PI05_GPU_BOOTSTRAPPED="1", PI05_NUMERICS_DIR=str(directory),
        PI05_NUMERICS_MODE=mode, PI05_REPLAY_PROFILE=str(replay or ""),
        PI05_CUDNN_LIB_DIR=str(cudnn), JAX_PLATFORMS="cuda",
        XLA_FLAGS=flags.strip(), XLA_PYTHON_CLIENT_PREALLOCATE="false",
        LD_LIBRARY_PATH=":".join(search),
        LD_PRELOAD=":".join(map(str, required)),
        PATH=str(env / "lib/python3.11/site-packages/nvidia/cuda_nvcc/bin") + ":" + os.environ.get("PATH", ""))


def bootstrap_environment(env=None):
    target = Path(os.environ["PI05_NUMERICS_DIR"])
    values = environment_plan(env or sys.prefix, target,
        os.environ.get("PI05_NUMERICS_MODE", "capture"), os.environ.get("PI05_REPLAY_PROFILE"),
        os.environ.get("PI05_CUDNN_LIB_DIR"), os.environ.get("XLA_FLAGS", ""))
    target.mkdir(parents=True, exist_ok=False)
    write_new(target / "bootstrap.json", values)
    return values


def ensure_bootstrap(directory):
    if os.environ.get("PI05_GPU_BOOTSTRAPPED") == "1":
        return
    os.environ.setdefault("PI05_NUMERICS_DIR", str(directory))
    os.environ.setdefault("PI05_LOG_ROOT", str(Path(directory).parents[1] / "job_logs"))
    shell = Path(__file__).with_name("gpu_runtime.sh")
    os.execvpe("bash", ["bash", str(shell), sys.executable, *sys.argv], os.environ)


def library_identity():
    import jax
    from jax_cuda12_plugin import _versions
    root = Path(os.environ["PI05_CUDNN_LIB_DIR"]).resolve()
    mapped = sorted({line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                     if "/libcudnn" in line})
    if not mapped or any(Path(path).resolve().parent != root for path in mapped):
        raise RuntimeError(f"Mixed cuDNN library roots: {mapped}")
    if _versions.cuda_runtime_get_version() != 12080:
        raise RuntimeError("Actual CUDA runtime must be12.8")
    identity = dict(jax=jax.__version__, cuda_runtime=12080,
        cudnn_version=_versions.cudnn_get_version(),
        cudnn_files={name: sha(root / name) for name in CUDNN_LIBS},
        gpu_models=[device.device_kind for device in jax.local_devices()])
    if os.environ.get("PI05_NUMERICS_MODE") == "replay":
        expected = json.loads(Path(os.environ["PI05_REPLAY_PROFILE"]).read_text())
        if identity != expected["runtime_identity"]:
            raise RuntimeError("Replay GPU/runtime/library identity differs from the frozen reference")
    return identity


def fingerprint(policy, inputs, noise):
    import numpy as np
    from flax import nnx, traverse_util
    def digest_tree(tree):
        digest = hashlib.sha256()
        for key, value in sorted(traverse_util.flatten_dict(tree).items()):
            array = np.asarray(value)
            digest.update(json.dumps([list(key), list(array.shape), str(array.dtype)]).encode())
            digest.update(array.tobytes())
        return digest.hexdigest()
    source = Path(__file__).parent / "openpi/src/openpi"
    code = {str(path.relative_to(source)): sha(path) for part in ("models", "policies")
            for path in sorted((source / part).glob("*.py"))}
    code["transforms.py"] = sha(source / "transforms.py")
    return dict(parameters=digest_tree(nnx.state(policy._model).filter(nnx.Param).to_pure_dict()),
        processed_input=digest_tree(inputs), noise=hashlib.sha256(np.asarray(noise).tobytes()).hexdigest(),
        source=code, sample_steps=10, inference_augmentation=False)


def freeze_or_check(contract, runtime_identity, destination):
    mode = os.environ["PI05_NUMERICS_MODE"]
    if mode == "replay":
        expected = json.loads(Path(os.environ["PI05_REPLAY_PROFILE"]).read_text())
        if contract != expected["inference_contract"]:
            raise RuntimeError("Replay input/noise/parameter/source contract differs from reference")
        return expected
    import shutil
    destination = Path(destination)
    cache = Path(os.environ["PI05_NUMERICS_DIR"]) / "autotune.textproto"
    if not cache.is_file():
        raise RuntimeError("XLA did not produce an autotune record")
    shutil.copyfile(cache, destination / "autotune.textproto")
    manifest = dict(format="pi05_numeric_profile_v1", runtime_identity=runtime_identity,
        inference_contract=contract, autotune_sha256=sha(destination / "autotune.textproto"))
    write_new(destination / "numerical_profile.json", manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shell", action="store_true")
    args = parser.parse_args()
    if args.shell:
        for key, value in bootstrap_environment().items():
            print(f"export {key}={shlex.quote(value)}")
