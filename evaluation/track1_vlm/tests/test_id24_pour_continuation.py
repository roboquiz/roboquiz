"""Finite post-commit motion is diagnostic; structural/native errors stay errors."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from agentbench.id24.runtime import ID24RuntimeError
from agentbench.runtime import id24_special as special
from agentbench.runtime.id24_fluid import CLOUD_MOTION_ERROR, canonical_fluid_once
from test_id24_special import pour


CONTRACT = "owner_canonical_seed_zero_velocity_one_commit"


def native_comparison(passed):
    return dict(passed=passed, count=2, one_to_one_matched=2 if passed else 1,
                tolerance_m=.003, pointwise_row_error_m=.0047 if not passed else 0.,
                symmetric_nearest_max_m=.0047 if not passed else 0., metric="native metric")


def setup_trial(tmp_path, monkeypatch, *, fail=True, mutate=None, error=None):
    record, binding, receipt, prep, reference = pour(tmp_path)
    env = SimpleNamespace(positions=np.array(reference["positions_local_m"]), matrix=np.eye(4),
                          initializer_calls=0, physics_ticks=0, reset_calls=0, comparator_calls=0)
    original_result = native_comparison(not fail)

    def canonical_fluid_start(env, reference):
        env.initializer_calls += 1
        seed = deepcopy(reference)
        env.positions = np.asarray(seed["positions_local_m"]).copy()
        env.physics_ticks += 1
        env.positions[0, 0] += .0047 if fail else 0
        if mutate:
            mutate(env, seed)
        if error is not None:
            raise error
        env.comparator_calls += 1
        same = deepcopy(original_result)
        if not same["passed"]:
            raise ValueError(CLOUD_MOTION_ERROR)
        return seed, dict(passed=True, version=seed["version"], unrecorded_commit_steps=1,
                          post_step_stability=same)

    owner = SimpleNamespace(canonical_fluid_start=canonical_fluid_start)
    oracle = SimpleNamespace(particle_frame=lambda e: dict(
        prim_path="/particles", local_to_env=e.matrix, positions_local=e.positions))
    monkeypatch.setattr(special, "_owned", lambda r, b, n: owner if n == "pour_single_fluid" else oracle)

    def prepare(**kwargs):
        return special.prepare_pour_trial(env, record, binding=binding, admission=receipt,
            preparation=prep, purpose=kwargs.pop("purpose", "zero_model_qualification"),
            initialization_contract=CONTRACT, **kwargs)

    return env, prepare, original_result, receipt


@pytest.mark.parametrize("fail", [False, True])
def test_original_comparison_retained_one_initializer_one_commit(tmp_path, monkeypatch, fail):
    env, prepare, original, _ = setup_trial(tmp_path, monkeypatch, fail=fail)
    report = prepare()
    assert report["initialization_available"] is True
    assert report["particle_proximity_is_diagnostic"] is True
    assert report["verification"]["passed"] is (not fail)
    assert report["verification"]["post_step_stability"] == original
    assert report["native_initialization_diagnostic"]["native_initializer_returned"] is (not fail)
    assert report["native_initialization_diagnostic"]["checker_recomputed"] is False
    assert report["native_initialization_diagnostic"]["native_functions_replaced"] is False
    assert (env.initializer_calls, env.physics_ticks, env.comparator_calls, env.reset_calls) == (1, 1, 1, 0)
    if fail:
        assert report["native_initialization_diagnostic"]["native_exception"] == {
            "type": "ValueError", "message": CLOUD_MOTION_ERROR}
    with pytest.raises(ID24RuntimeError, match="cannot_repeat"):
        prepare()
    assert (env.initializer_calls, env.physics_ticks, env.comparator_calls) == (1, 1, 1)


def test_default_source_admission_keeps_explicit_contract_without_claiming_qualification(tmp_path, monkeypatch):
    env, prepare, _, receipt = setup_trial(tmp_path, monkeypatch)
    receipt.update(status="admitted", admission_basis="verified_sources",
                   physical_qualification_required=False, initialization_contract=CONTRACT)
    assert prepare(purpose="policy")["verification"]["passed"] is False
    assert env.physics_ticks == 1


@pytest.mark.parametrize("error", [ValueError("native wine count/shape changed"),
    ValueError("single fluid authored transform changed"),
    ValueError("native initial cloud restoration not effective"),
    ValueError(CLOUD_MOTION_ERROR + "."), RuntimeError(CLOUD_MOTION_ERROR)])
def test_other_native_errors_are_not_swallowed(tmp_path, monkeypatch, error):
    env, prepare, _, _ = setup_trial(tmp_path, monkeypatch, error=error)
    with pytest.raises(type(error)) as caught:
        prepare()
    assert caught.value is error
    assert env.initializer_calls == env.physics_ticks == 1
    assert env.comparator_calls == 0


@pytest.mark.parametrize("mutate,match", [
    (lambda e, s: setattr(e, "positions", np.zeros((1, 3))), "live_particle_count"),
    (lambda e, s: e.positions.__setitem__((0, 0), np.nan), "live_particle_count"),
    (lambda e, s: e.positions.__setitem__((0, 0), np.inf), "live_particle_count"),
    (lambda e, s: e.matrix.__setitem__((3, 0), .1), "live_affine"),
    (lambda e, s: s.update(version="wrong"), "canonical_readback"),
    (lambda e, s: s.update(particle_count=3), "canonical_readback"),
    (lambda e, s: s.update(transform_position=[0, 0, .1]), "canonical_readback"),
    (lambda e, s: s.update(transform_rotation=[np.nan, 0, 0, 0]), "canonical_readback"),
])
def test_structural_state_and_transform_errors_still_fail(tmp_path, monkeypatch, mutate, match):
    env, prepare, _, _ = setup_trial(tmp_path, monkeypatch, mutate=mutate)
    with pytest.raises(ID24RuntimeError, match=match):
        prepare()
    assert (env.initializer_calls, env.physics_ticks, env.comparator_calls) == (1, 1, 1)


@pytest.mark.parametrize("bad", [
    {"passed": False, "reason": "particle count, shape or finite state mismatch"},
    {**native_comparison(False), "count": 1},
    {**native_comparison(False), "passed": True},
    {**native_comparison(False), "one_to_one_matched": 2},
    {**native_comparison(False), "pointwise_row_error_m": float("nan")},
    {**native_comparison(False), "tolerance_m": False},
])
def test_exact_error_alone_cannot_mask_missing_or_structural_native_result(bad):
    def initializer(env, reference):
        seed = reference
        same = bad
        raise ValueError(CLOUD_MOTION_ERROR)
    with pytest.raises(ID24RuntimeError, match="post_commit_result_invalid"):
        canonical_fluid_once(initializer, None, {"particle_count": 2})


def test_nested_error_cannot_supply_fake_canonical_locals():
    def unrelated():
        seed = {"particle_count": 2}
        same = native_comparison(False)
        raise ValueError(CLOUD_MOTION_ERROR)
    def initializer(env, reference):
        unrelated()
    with pytest.raises(ID24RuntimeError, match="post_commit_result_invalid"):
        canonical_fluid_once(initializer, None, {"particle_count": 2})


@pytest.mark.parametrize("patch", [
    {"particle_count": True}, {"particle_count": 0},
    {"version": "wrong"}, {"positions_local_m": [[float("nan"), 0, 0], [1, 2, 3]]},
    {"transform_position": [0, 0]}, {"transform_position": [0, 0, float("inf")]},
    {"transform_rotation": [1, 0, 0]}, {"transform_rotation": [float("nan"), 0, 0, 0]},
])
def test_invalid_bound_seed_is_rejected_before_native_mutation(tmp_path, patch):
    record, *_ = pour(tmp_path)
    ref = next(r for r in record["files"] if Path(r["path"]).name == "canonical_fluid_start.json")
    path = Path(ref["path"])
    data = json.loads(path.read_text())
    data["seed"].update(patch)
    path.write_text(json.dumps(data))
    ref["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ID24RuntimeError):
        special.read_pour_initial_state(record)


def test_valueerror_subclass_does_not_enter_exception_continuation():
    class OtherFailure(ValueError):
        pass
    original = OtherFailure(CLOUD_MOTION_ERROR)
    def initializer(env, reference):
        seed = reference
        same = native_comparison(False)
        raise original
    with pytest.raises(OtherFailure) as caught:
        canonical_fluid_once(initializer, None, {"particle_count": 2})
    assert caught.value is original
