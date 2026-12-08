"""Zero-API coverage for the owned, process-scoped context capacity adapter."""

from concurrent.futures import ThreadPoolExecutor
import copy
from pathlib import Path

import pytest

from agentbench import context_capacity
from agentbench.compat import load, verify_vendor
from agentbench.context_capacity import (
    CAPACITY_REVISION,
    CAPACITY_SCHEMA,
    context_capacity_scope,
    validate_context_policy,
)
from agentbench.storage import file_sha, fingerprint


MIB = 1024 * 1024


def capacity_config(limit=8 * MIB):
    return {
        "schema": CAPACITY_SCHEMA,
        "revision": CAPACITY_REVISION,
        "nonimage_hard_bytes": limit,
    }


@pytest.fixture
def pinned_modules():
    """Import only pinned compatibility code, without constructing a policy."""
    backend = load("hybrid_rollout.robodojo.minimax_backend")
    context = load("hybrid_rollout.robodojo.minimax_context")
    original_backend = backend.CONTEXT_CONFIG
    original_context = context.CONTEXT_CONFIG
    original_backend_value = copy.deepcopy(original_backend)
    original_context_value = copy.deepcopy(original_context)
    yield backend, context
    assert backend.CONTEXT_CONFIG is original_backend
    assert context.CONTEXT_CONFIG is original_context
    assert original_backend == original_backend_value
    assert original_context == original_context_value


def test_capacity_contract_constants_and_default_are_explicit():
    assert CAPACITY_SCHEMA == "agentbench.context-capacity.v1"
    assert CAPACITY_REVISION == "complete-transactions-capacity-v1"
    assert validate_context_policy(None) is None


@pytest.mark.parametrize("limit", [262144, 8 * MIB, 60000000])
def test_valid_policy_is_returned_as_independent_copy(limit):
    declared = capacity_config(limit)
    validated = validate_context_policy(declared)
    assert validated == declared
    assert validated is not declared
    validated["nonimage_hard_bytes"] = 524288
    assert declared["nonimage_hard_bytes"] == limit


@pytest.mark.parametrize(
    "invalid",
    [
        {},
        [],
        "capacity",
        False,
        {"revision": CAPACITY_REVISION, "nonimage_hard_bytes": 262144},
        {"schema": CAPACITY_SCHEMA, "nonimage_hard_bytes": 262144},
        {"schema": CAPACITY_SCHEMA, "revision": CAPACITY_REVISION},
        dict(capacity_config(), extra_model_requests=1),
        dict(capacity_config(), schema="other"),
        dict(capacity_config(), revision="other"),
        dict(capacity_config(), nonimage_hard_bytes=True),
        dict(capacity_config(), nonimage_hard_bytes=False),
        dict(capacity_config(), nonimage_hard_bytes=None),
        dict(capacity_config(), nonimage_hard_bytes="8388608"),
        dict(capacity_config(), nonimage_hard_bytes=8388608.0),
        dict(capacity_config(), nonimage_hard_bytes=-1),
        dict(capacity_config(), nonimage_hard_bytes=262143),
        dict(capacity_config(), nonimage_hard_bytes=60000001),
    ],
    ids=[
        "empty", "list", "string", "boolean", "missing-schema", "missing-revision",
        "missing-limit", "extra-field", "wrong-schema", "wrong-revision", "true-limit",
        "false-limit", "null-limit", "string-limit", "float-limit", "negative-limit",
        "below-minimum", "above-maximum",
    ],
)
def test_invalid_policy_is_rejected(invalid):
    with pytest.raises(ValueError, match="Invalid shared context capacity policy"):
        validate_context_policy(invalid)


def test_default_scope_keeps_both_original_objects_and_values(pinned_modules):
    backend, context = pinned_modules
    old_backend, old_context = backend.CONTEXT_CONFIG, context.CONTEXT_CONFIG
    before = copy.deepcopy(old_context)
    with context_capacity_scope(backend) as receipt:
        assert receipt is None
        assert backend.CONTEXT_CONFIG is old_backend
        assert context.CONTEXT_CONFIG is old_context
        assert backend.CONTEXT_CONFIG == before
    assert backend.CONTEXT_CONFIG is old_backend
    assert context.CONTEXT_CONFIG is old_context


def test_explicit_scope_updates_both_guards_and_receipt_only_for_capacity(pinned_modules):
    backend, context = pinned_modules
    old_backend, old_context = backend.CONTEXT_CONFIG, context.CONTEXT_CONFIG
    before = copy.deepcopy(old_context)
    declared = capacity_config()
    expected = dict(before, nonimage_hard_bytes=8 * MIB)
    with context_capacity_scope(backend, declared) as receipt:
        assert backend.CONTEXT_CONFIG is context.CONTEXT_CONFIG
        assert backend.CONTEXT_CONFIG is not old_backend
        assert context.CONTEXT_CONFIG is not old_context
        assert backend.CONTEXT_CONFIG == expected
        assert {
            key for key in before if before[key] != backend.CONTEXT_CONFIG[key]
        } == {"nonimage_hard_bytes"}
        assert set(backend.CONTEXT_CONFIG) == set(before)
        assert old_backend == before and old_context == before
        assert declared == capacity_config()
        assert receipt["schema"] == CAPACITY_SCHEMA
        assert receipt["revision"] == CAPACITY_REVISION
        assert receipt["nonimage_hard_bytes"] == 8 * MIB
        assert receipt["policy_sha256"] == fingerprint(declared)
        assert receipt["effective_config"] == expected
        assert receipt["effective_config"] is not backend.CONTEXT_CONFIG
        assert receipt["effective_config_sha256"] == fingerprint(expected)
        assert receipt["base_config_sha256"] == fingerprint(before)
        assert receipt["base_projection_revision"] == context.CONTEXT_REVISION
        assert receipt["implementation_sha256"] == file_sha(Path(context_capacity.__file__))
        assert receipt["vendor_context_sha256"] == file_sha(Path(context.__file__))
        assert receipt["vendor_backend_sha256"] == file_sha(Path(backend.__file__))
        assert receipt["projection_algorithm_changed"] is False
        assert receipt["physical_action_replay"] is False
        assert receipt["additional_model_requests"] == 0
    assert backend.CONTEXT_CONFIG is old_backend
    assert context.CONTEXT_CONFIG is old_context
    assert receipt["effective_config"] == expected


def test_scope_restores_original_objects_after_exception(pinned_modules):
    backend, context = pinned_modules
    old_backend, old_context = backend.CONTEXT_CONFIG, context.CONTEXT_CONFIG
    with pytest.raises(RuntimeError, match="synthetic caller failure"):
        with context_capacity_scope(backend, capacity_config()):
            raise RuntimeError("synthetic caller failure")
    assert backend.CONTEXT_CONFIG is old_backend
    assert context.CONTEXT_CONFIG is old_context
    with context_capacity_scope(backend, capacity_config(2 * MIB)):
        assert backend.CONTEXT_CONFIG["nonimage_hard_bytes"] == 2 * MIB


def test_consecutive_different_policies_do_not_leak(pinned_modules):
    backend, context = pinned_modules
    old_backend, old_context = backend.CONTEXT_CONFIG, context.CONTEXT_CONFIG
    receipts = []
    for limit in (8 * MIB, 2 * MIB, 262144):
        with context_capacity_scope(backend, capacity_config(limit)) as receipt:
            assert backend.CONTEXT_CONFIG["nonimage_hard_bytes"] == limit
            assert context.CONTEXT_CONFIG["nonimage_hard_bytes"] == limit
            receipts.append(copy.deepcopy(receipt))
        assert backend.CONTEXT_CONFIG is old_backend
        assert context.CONTEXT_CONFIG is old_context
    assert [r["nonimage_hard_bytes"] for r in receipts] == [8 * MIB, 2 * MIB, 262144]
    assert len({r["policy_sha256"] for r in receipts}) == 3


@pytest.mark.parametrize("outer_explicit", [False, True], ids=["default-outer", "explicit-outer"])
@pytest.mark.parametrize("inner_explicit", [False, True], ids=["default-inner", "explicit-inner"])
def test_nested_policy_scopes_are_rejected(pinned_modules, outer_explicit, inner_explicit):
    backend, context = pinned_modules
    outer = capacity_config() if outer_explicit else None
    inner = capacity_config(2 * MIB) if inner_explicit else None
    with context_capacity_scope(backend, outer):
        active = backend.CONTEXT_CONFIG
        with pytest.raises(RuntimeError, match="Overlapping controller policies"):
            with context_capacity_scope(backend, inner):
                pytest.fail("A nested controller policy was accepted")
        assert backend.CONTEXT_CONFIG is active
        assert context.CONTEXT_CONFIG is active
    with context_capacity_scope(backend, capacity_config()):
        pass


@pytest.mark.parametrize("outer_explicit", [False, True], ids=["default-outer", "explicit-outer"])
@pytest.mark.parametrize("inner_explicit", [False, True], ids=["default-worker", "explicit-worker"])
def test_overlapping_threads_are_rejected_without_releasing_owner_lock(
    pinned_modules, outer_explicit, inner_explicit
):
    backend, context = pinned_modules
    outer = capacity_config() if outer_explicit else None
    inner = capacity_config(2 * MIB) if inner_explicit else None

    def attempt_overlap():
        with pytest.raises(RuntimeError, match="Overlapping controller policies"):
            with context_capacity_scope(backend, inner):
                pytest.fail("An overlapping controller policy was accepted")

    with context_capacity_scope(backend, outer):
        active = backend.CONTEXT_CONFIG
        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(attempt_overlap).result(timeout=5)
        assert backend.CONTEXT_CONFIG is active
        assert context.CONTEXT_CONFIG is active
        with pytest.raises(RuntimeError, match="Overlapping controller policies"):
            with context_capacity_scope(backend):
                pytest.fail("Rejected overlap released the owner's lock")
    with context_capacity_scope(backend, capacity_config()):
        pass


def test_invalid_scope_configuration_does_not_hold_lock(pinned_modules):
    backend, context = pinned_modules
    with pytest.raises(ValueError, match="Invalid shared context capacity policy"):
        with context_capacity_scope(backend, dict(capacity_config(), nonimage_hard_bytes=True)):
            pytest.fail("Invalid capacity was accepted")
    with context_capacity_scope(backend, capacity_config()):
        assert backend.CONTEXT_CONFIG is context.CONTEXT_CONFIG


def test_disagreeing_vendor_aliases_are_rejected_and_lock_is_released(pinned_modules):
    backend, context = pinned_modules
    original = backend.CONTEXT_CONFIG
    changed = dict(original, retained_transactions=999)
    try:
        backend.CONTEXT_CONFIG = changed
        with pytest.raises(ValueError, match="configuration aliases disagree"):
            with context_capacity_scope(backend, capacity_config()):
                pytest.fail("Disagreeing vendor aliases were accepted")
        assert backend.CONTEXT_CONFIG is changed
        assert context.CONTEXT_CONFIG is original
    finally:
        backend.CONTEXT_CONFIG = original
    with context_capacity_scope(backend, capacity_config()):
        assert backend.CONTEXT_CONFIG is context.CONTEXT_CONFIG


def test_pinned_vendor_source_hashes_are_unchanged(pinned_modules):
    backend, context = pinned_modules
    paths = [Path(backend.__file__), Path(context.__file__)]
    before = {str(path): file_sha(path) for path in paths}
    verify_vendor()
    with context_capacity_scope(backend, capacity_config()):
        assert {str(path): file_sha(path) for path in paths} == before
    assert {str(path): file_sha(path) for path in paths} == before
    verify_vendor()
