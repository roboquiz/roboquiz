"""Bind deferred observers to the candidate that produced a sealed rollout.

Identity caches live only for one campaign invocation. Full media seals are
checked once per source episode; critical identity files are checked again at
every dispatch. No mutable model-config path or private model text is trusted.
"""

from __future__ import annotations

import copy
from pathlib import Path
import re
from urllib.parse import urlsplit

from .storage import encoded, file_sha, fingerprint, read_json, verify_directory


SCHEMA = "agentbench.process-rollout-identity.v1"
VERSION_FIELDS = {"model_version", "model_revision", "model_snapshot"}
PROVIDERS = {
    "local-openai": "local-openai",
    "gateway-chat-completions": "gateway-chat-completions",
    "user-supplied-openai-compatible-gateway": "gateway-chat-completions",
}


class ProcessIdentityInvalid(ValueError):
    category = "process_identity_invalid"


def _fail(reason):
    raise ProcessIdentityInvalid(reason)


def _read(path):
    try:
        value = read_json(path)
        encoded(value)
        if not isinstance(value, dict):
            _fail("source_identity_object_required")
        return value
    except (OSError, ValueError, TypeError):
        _fail("source_identity_json_invalid")


def _binding(root, path, entries):
    relative = path.relative_to(root).as_posix()
    row = entries.get(relative)
    if (
        path.is_symlink()
        or not path.is_file()
        or row is None
        or row.get("sha256") != file_sha(path)
        or row.get("bytes") != path.stat().st_size
    ):
        _fail("source_identity_file_changed_or_unsealed")
    return {"path": relative, "sha256": row["sha256"]}


def _candidate(worker):
    receipt = worker.get("candidate_identity_receipt")
    if receipt is not None:
        if (
            not isinstance(receipt, dict)
            or receipt.get("schema") != "agentbench.candidate-identity.v1"
        ):
            _fail("controller_candidate_identity_receipt_invalid")
        raw = receipt
        if any(
            raw.get(key) != worker.get(key)
            for key in ("model", "endpoint", "accepted_response_models")
        ) or PROVIDERS.get(raw.get("provider")) != PROVIDERS.get(
            worker.get("provider")
        ):
            _fail("controller_candidate_identity_receipt_mismatch")
    else:
        raw = worker
    model, endpoint = raw.get("model"), raw.get("endpoint")
    provider = PROVIDERS.get(raw.get("provider"))
    aliases = raw.get("accepted_response_models")
    if (
        not isinstance(model, str)
        or not model
        or provider is None
        or not isinstance(endpoint, str)
        or not endpoint
        or not isinstance(aliases, list)
        or not aliases
        or any(not isinstance(alias, str) or not alias for alias in aliases)
        or len(set(aliases)) != len(aliases)
    ):
        _fail("controller_candidate_identity_incomplete")
    url = urlsplit(endpoint)
    if (
        url.scheme not in ("http", "https")
        or not url.netloc
        or url.username
        or url.password
        or url.query
        or url.fragment
    ):
        _fail("controller_endpoint_invalid")
    version = raw.get("version", {})
    if not isinstance(version, dict) or set(version) - VERSION_FIELDS:
        _fail("controller_candidate_version_invalid")
    version = dict(version)
    for key in VERSION_FIELDS:
        if key in raw:
            if key in version and version[key] != raw[key]:
                _fail("controller_candidate_version_mismatch")
            version[key] = raw[key]
    if any(not isinstance(value, str) or not value for value in version.values()):
        _fail("controller_candidate_version_invalid")
    return {
        "model": model,
        "provider": provider,
        "endpoint": endpoint,
        "accepted_response_models": sorted(aliases),
        "version": version,
    }


def resolve_process_rollout_identity(episode_root, *, verify_seal=True) -> dict:
    """Return small hash-bound identity evidence; never expose response content.

    ``verify_seal=False`` is only for a caller that already verified the full
    episode seal. Critical files are still checked against its manifest.
    """
    try:
        root = Path(episode_root).resolve(strict=True)
        if type(verify_seal) is not bool or not root.is_dir():
            _fail("sealed_source_episode_required")
        manifest_path = root / "EVIDENCE_MANIFEST.json"
        if manifest_path.is_symlink():
            _fail("source_manifest_symlink_forbidden")
        manifest = verify_directory(root) if verify_seal else _read(manifest_path)
        if manifest.get("schema") != "agentbench.evidence.v1":
            _fail("sealed_source_episode_required")
        entries = {row["path"]: row for row in manifest["files"]}
        if len(entries) != len(manifest["files"]):
            _fail("source_manifest_inventory_invalid")
        result_path = root / "result.json"
        result_binding = _binding(root, result_path, entries)
        result = _read(result_path)
        if (
            not isinstance(result.get("task_name"), str)
            or not result["task_name"]
            or not isinstance(result.get("episode_id"), str)
            or not result["episode_id"]
            or type(result.get("layout_id")) is not int
            or result["layout_id"] < 0
        ):
            _fail("source_episode_identity_incomplete")
        execution = result.get("execution", {})
        if not isinstance(execution, dict):
            _fail("source_execution_identity_invalid")
        reasons = []
        if (
            result.get("schema") != "agentbench.episode-result.v2"
            or result.get("validation_fixture") is True
        ):
            reasons.append("source_is_not_formal_episode_record")
        if (
            result.get("mode") != "live"
            or result.get("actual_online_episode") is not True
        ):
            reasons.append("source_is_not_live_candidate_rollout")
        if (
            result.get("diagnostic_only") is True
            or execution.get("diagnostic_only") is True
        ):
            reasons.append("source_is_diagnostic")
        if execution.get("pilot_native_control_budget") is not None:
            reasons.append("source_has_pilot_control_budget")
        # These host-owned markers distinguish paid flow smoke from formal
        # candidate rollouts even if the task happened to terminate early.
        markers = {
            "controller/pilot_budget_config.json",
            "controller/pilot_control_budget.json",
            "private/native_action_probe_config.json",
            "private/native_action_probe_outcome.json",
        }
        marker_bindings = [
            _binding(root, root / relative, entries)
            for relative in sorted(markers & set(entries))
        ]
        if marker_bindings:
            reasons.append("source_has_diagnostic_controller_marker")
        worker_path = root / "controller/minimax_workspace/worker.json"
        worker_binding, candidate, config_sha, generation_sha = None, None, None, None
        response_bindings, response_models, fingerprints = [], set(), set()
        if worker_path.exists():
            worker_binding = _binding(root, worker_path, entries)
            worker = _read(worker_path)
            candidate = _candidate(worker)
            if (
                worker.get("pilot_only") is True
                or worker.get("flow_smoke_single_action") is True
            ):
                reasons.append("controller_declares_diagnostic")
            generation = worker.get("configured_generation_parameters")
            if not isinstance(generation, dict):
                _fail("controller_generation_receipt_missing")
            generation_sha = fingerprint(generation)
            config_sha = worker.get("candidate_config_sha256")
            if config_sha is not None and not re.fullmatch(
                r"[0-9a-f]{64}", str(config_sha)
            ):
                _fail("controller_config_hash_invalid")
            response_paths = sorted(
                relative
                for relative in entries
                if re.fullmatch(
                    r"controller/minimax_workspace/model_[0-9]{5}_response\.json",
                    relative,
                )
            )
            for relative in response_paths:
                path = root / relative
                response_bindings.append(_binding(root, path, entries))
                row = _read(path)
                response, transport = row.get("response"), row.get("transport")
                if not isinstance(response, dict) or not isinstance(transport, dict):
                    _fail("controller_response_identity_missing")
                actual_model = response.get("model")
                if actual_model not in candidate["accepted_response_models"]:
                    _fail("controller_response_model_mismatch")
                if (
                    transport.get("request_model", candidate["model"])
                    != candidate["model"]
                    or transport.get("response_model", actual_model) != actual_model
                    or transport.get("transport_attempts") != 1
                    or not re.fullmatch(
                        r"[0-9a-f]{64}", str(transport.get("response_sha256", ""))
                    )
                ):
                    _fail("controller_response_transport_identity_invalid")
                response_models.add(actual_model)
                value = response.get("system_fingerprint")
                if value is not None:
                    if not isinstance(value, str) or not value:
                        _fail("controller_system_fingerprint_invalid")
                    fingerprints.add(value)
            if not response_bindings:
                reasons.append("source_has_no_candidate_controller_response")
        else:
            reasons.append("source_has_no_candidate_controller_worker")
        return {
            "schema": SCHEMA,
            "task_name": result["task_name"],
            "layout_id": result["layout_id"],
            "episode_id": result["episode_id"],
            "trajectory_kind": "diagnostic" if reasons else "live_candidate_rollout",
            "mode": result.get("mode"),
            "actual_online_episode": result.get("actual_online_episode") is True,
            "diagnostic_only": bool(reasons),
            "diagnostic_reasons": sorted(set(reasons)),
            "source_manifest_sha256": file_sha(manifest_path),
            "episode_result": result_binding,
            "controller_worker": worker_binding,
            "diagnostic_bindings": marker_bindings,
            "response_bindings": response_bindings,
            "candidate_identity": candidate,
            "controller_config_sha256": config_sha,
            "controller_config_hash_scope": (
                "frozen_candidate_config"
                if config_sha
                else "unavailable_in_legacy_worker; worker_and_generation_bound_separately"
            ),
            "controller_generation_sha256": generation_sha,
            "observed_response_models": sorted(response_models),
            "observed_system_fingerprints": sorted(fingerprints),
            "immutable_snapshot_verified": False,
        }
    except ProcessIdentityInvalid:
        raise
    except (OSError, ValueError, TypeError, KeyError):
        _fail("sealed_source_identity_invalid")


class ProcessIdentityVerifier:
    """Invocation-local seal cache with per-question critical hash rechecks."""

    def __init__(self, config, *, diagnostic=False):
        if type(diagnostic) is not bool:
            _fail("explicit_diagnostic_boolean_required")
        self.config = copy.deepcopy(config)
        self.diagnostic = diagnostic
        self.cache = {}

    def verify(self, source):
        try:
            return self._verify(source)
        except ProcessIdentityInvalid:
            raise
        except (OSError, ValueError, TypeError, KeyError):
            _fail("source_controller_identity_changed")

    def _verify(self, source):
        if not isinstance(source, dict) or not isinstance(source.get("episode"), str):
            if self.diagnostic:
                return {
                    "trajectory_kind": "unverified_diagnostic",
                    "leaderboard_eligible": False,
                }
            _fail("formal_process_source_episode_required")
        try:
            root = Path(source["episode"]).resolve(strict=True)
        except (OSError, ValueError):
            _fail("formal_process_source_episode_required")
        if root not in self.cache:
            self.cache[root] = resolve_process_rollout_identity(root)
        resolved = self.cache[root]
        manifest = root / "EVIDENCE_MANIFEST.json"
        if (
            manifest.is_symlink()
            or file_sha(manifest) != resolved["source_manifest_sha256"]
        ):
            _fail("source_episode_manifest_changed")
        for binding in [
            resolved["episode_result"],
            resolved["controller_worker"],
            *resolved["diagnostic_bindings"],
            *resolved["response_bindings"],
        ]:
            if binding is not None:
                path = root / binding["path"]
                parents = [
                    parent
                    for parent in path.parents
                    if parent != root and parent.is_relative_to(root)
                ]
                if (
                    path.is_symlink()
                    or any(parent.is_symlink() for parent in parents)
                    or not path.resolve(strict=True).is_relative_to(root)
                    or file_sha(path) != binding["sha256"]
                ):
                    _fail("source_controller_identity_changed")
        if source.get("source_manifest_sha256") != resolved["source_manifest_sha256"]:
            _fail("probe_source_episode_seal_mismatch")
        if (
            not (self.diagnostic and "rollout_identity" not in source)
            and source.get("rollout_identity") != resolved
        ):
            _fail("probe_rollout_identity_mismatch")
        if any(
            source.get(key) != resolved[key]
            for key in ("task_name", "episode_id", "layout_id")
        ):
            _fail("probe_rollout_episode_identity_mismatch")
        if not self.diagnostic:
            if resolved["trajectory_kind"] != "live_candidate_rollout":
                _fail("formal_process_requires_live_candidate_rollout")
            candidate = resolved["candidate_identity"]
            expected = {
                "model": self.config["model"],
                "provider": self.config["provider"],
                "endpoint": self.config["endpoint"],
                "accepted_response_models": sorted(
                    self.config["accepted_response_models"]
                ),
                "version": {
                    key: self.config[key]
                    for key in VERSION_FIELDS
                    if key in self.config
                },
            }
            if candidate != expected:
                _fail("process_observer_must_match_own_rollout_candidate")
        return {**copy.deepcopy(resolved), "leaderboard_eligible": not self.diagnostic}

    def verify_response(self, source, response):
        identity = self.verify(source)
        if self.diagnostic or response.get("status") != "normal":
            return
        if response.get("response_model") not in identity["observed_response_models"]:
            _fail("process_actual_model_differs_from_rollout")
        prior = identity["observed_system_fingerprints"]
        current = response.get("system_fingerprint")
        if prior and current is not None and (len(prior) != 1 or current != prior[0]):
            _fail("process_provider_fingerprint_differs_from_rollout")
