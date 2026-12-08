"""Meaningful failure controls for bootstrap identity and strict replay."""
import importlib.util
import json
from pathlib import Path
import pytest

P=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("numeric_runtime",P/"benchmark2027_runtime.py")
runtime=importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)


def library_fixture(tmp_path):
    env=tmp_path/"env"
    cuda=env/"cuda128_runtime/nvidia/cuda_runtime/lib/libcudart.so.12"
    cuda.parent.mkdir(parents=True);cuda.write_bytes(b"cuda")
    libs=tmp_path/"cudnn";libs.mkdir()
    for name in runtime.CUDNN_LIBS:(libs/name).write_bytes(b"library")
    return env,libs


def test_partial_cudnn_is_rejected_before_python_GPU_import(tmp_path):
    env,libs=library_fixture(tmp_path)
    (libs/"libcudnn_ops.so.9").unlink()
    with pytest.raises(FileNotFoundError,match="Incomplete"):
        runtime.environment_plan(env,tmp_path/"cold","capture",cudnn=libs)


def test_replay_refuses_missing_or_tampered_autotune(tmp_path):
    env,libs=library_fixture(tmp_path)
    record=tmp_path/"numerical_profile.json"
    record.write_text(json.dumps(dict(autotune_sha256="wrong")))
    with pytest.raises(ValueError,match="Missing or changed"):
        runtime.environment_plan(env,tmp_path/"replay","replay",record,libs)
    (tmp_path/"autotune.textproto").write_text("changed")
    with pytest.raises(ValueError,match="Missing or changed"):
        runtime.environment_plan(env,tmp_path/"replay","replay",record,libs)


def test_valid_replay_loads_frozen_record_and_requires_completeness(tmp_path):
    env,libs=library_fixture(tmp_path)
    cache=tmp_path/"autotune.textproto";cache.write_text("version: 3")
    record=tmp_path/"numerical_profile.json"
    record.write_text(json.dumps(dict(autotune_sha256=runtime.sha(cache))))
    plan=runtime.environment_plan(env,tmp_path/"replay","replay",record,libs)
    assert "require_complete_aot_autotune_results=true" in plan["XLA_FLAGS"]
    assert "load_autotune_results_from=" in plan["XLA_FLAGS"]
    assert all(str(libs/name) in plan["LD_PRELOAD"] for name in runtime.CUDNN_LIBS)


def test_existing_autotune_flags_are_not_silently_overridden(tmp_path):
    env,libs=library_fixture(tmp_path)
    with pytest.raises(ValueError,match="Conflicting"):
        runtime.environment_plan(env,tmp_path/"cold","capture",cudnn=libs,
                                 flags="--xla_gpu_autotune_level=0")


def test_replay_rejects_changed_noise_or_parameter_contract(tmp_path,monkeypatch):
    record=tmp_path/"numerical_profile.json"
    record.write_text(json.dumps(dict(inference_contract={"noise":"old"})))
    monkeypatch.setenv("PI05_NUMERICS_MODE","replay")
    monkeypatch.setenv("PI05_REPLAY_PROFILE",str(record))
    with pytest.raises(RuntimeError,match="contract differs"):
        runtime.freeze_or_check({"noise":"new"},{},tmp_path)
