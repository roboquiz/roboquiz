"""Scoped shared context capacity; pinned projection and control code stay intact."""

from __future__ import annotations

import copy
from contextlib import contextmanager
from pathlib import Path
from threading import Lock

from .compat import load
from .storage import file_sha, fingerprint


CAPACITY_SCHEMA = "agentbench.context-capacity.v1"
CAPACITY_REVISION = "complete-transactions-capacity-v1"
_DEFAULT_BYTES = 262144
_MAX_BYTES = 60000000
_POLICY_LOCK = Lock()


def validate_context_policy(config):
    """Only the common nonimage ceiling is configurable; no projection knobs."""
    if config is None:
        return None
    if (
        not isinstance(config, dict)
        or set(config) != {"schema", "revision", "nonimage_hard_bytes"}
        or config.get("schema") != CAPACITY_SCHEMA
        or config.get("revision") != CAPACITY_REVISION
        or type(config.get("nonimage_hard_bytes")) is not int
        or not _DEFAULT_BYTES <= config["nonimage_hard_bytes"] <= _MAX_BYTES
    ):
        raise ValueError("Invalid shared context capacity policy")
    return copy.deepcopy(config)


@contextmanager
def context_capacity_scope(backend, config=None):
    """One active policy per process; both existing guards use one fresh dict.

    The vendor constructor records its effective config before inference. The
    process owns a single policy until this scope exits; old aliases are restored
    even when construction, projection or transport raises. No vendor source or
    original config dictionary is mutated.
    """
    declared = validate_context_policy(config)
    if not _POLICY_LOCK.acquire(blocking=False):
        raise RuntimeError("Overlapping controller policies in one process are forbidden")
    try:
        if declared is None:
            yield None
            return
        context = load("hybrid_rollout.robodojo.minimax_context")
        old_backend = backend.CONTEXT_CONFIG
        old_context = context.CONTEXT_CONFIG
        if not isinstance(old_context, dict) or old_backend != old_context:
            raise ValueError("Pinned context configuration aliases disagree")
        effective = copy.deepcopy(old_context)
        effective["nonimage_hard_bytes"] = declared["nonimage_hard_bytes"]
        receipt = dict(
            **declared,
            policy_sha256=fingerprint(declared),
            effective_config=copy.deepcopy(effective),
            effective_config_sha256=fingerprint(effective),
            base_projection_revision=context.CONTEXT_REVISION,
            base_config_sha256=fingerprint(old_context),
            implementation_sha256=file_sha(Path(__file__)),
            vendor_context_sha256=file_sha(Path(context.__file__)),
            vendor_backend_sha256=file_sha(Path(backend.__file__)),
            scope="one_policy_per_process; original aliases restored on exit",
            projection_algorithm_changed=False,
            physical_action_replay=False,
            additional_model_requests=0,
        )
        try:
            backend.CONTEXT_CONFIG = effective
            context.CONTEXT_CONFIG = effective
            yield receipt
        finally:
            backend.CONTEXT_CONFIG = old_backend
            context.CONTEXT_CONFIG = old_context
    finally:
        _POLICY_LOCK.release()
