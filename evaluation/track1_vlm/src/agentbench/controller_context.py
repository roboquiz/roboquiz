"""Private, immutable inputs to individual controller model decisions.

Requests are staged before budgeting or HTTP. Image bytes are content addressed;
an ordered JSON template reconstructs the exact wire body without storing each
historical image again. Raw provider responses are separate opaque evidence and
are never dependencies of the request that produced them. This is client API
state, not a saved server session, hidden state, or KV cache.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import os
import re
from pathlib import Path

from .storage import encoded, file_sha, fingerprint, read_json, utc, write_bytes_new

REQUEST_SCHEMA = "agentbench.controller-context-request.v1"
ARCHIVE_SCHEMA = "agentbench.controller-context-archive.v1"
_SECRET = re.compile(rb"\b(?:sk-[A-Za-z0-9_-]{16,}|Bearer [A-Za-z0-9._-]{16,})")
_IMAGE = re.compile(r"data:(image/[^;,]+);base64,([A-Za-z0-9+/]*={0,2})\Z")
_CODEX_PROVIDER = "codex-app-server"
_CODEX_TRANSPORT = "agentbench.codex-app-server.v1"
_CODEX_ITEMS = "codex_output_items_v1"
_OPAQUE_POLICY = "codex-typed-opaque-ciphertext.v1"
# Official OpenAI Responses API (agentbench.models.openai_responses): the same
# Responses items in the same reasoning wrapper, under its own envelope.
_RESPONSES_PROVIDER = "openai-responses"
_RESPONSES_TRANSPORT = "agentbench.openai-responses.v1"
# trusted provider -> (envelope key, transport, object) of our client's raw JSON
_TRUSTED_ENVELOPES = {
    _CODEX_PROVIDER: ("codex", _CODEX_TRANSPORT, "codex.app_server.turn"),
    _RESPONSES_PROVIDER: ("responses", _RESPONSES_TRANSPORT, "openai.responses.turn"),
}
_DIAGNOSTIC_KEYS = frozenset({
    "choices", "message", "content", "reasoning_content", "reasoning", "summary",
    "text", "type", "role", "tool_calls", "function", "arguments", "name",
    "codex", "responses", "output_items", "encrypted_content", "messages", "tools", "model",
    "id", "usage", "transport", "object", _CODEX_ITEMS,
})


class ControllerContextError(RuntimeError):
    category = "controller_context_capture_incomplete"


def _wire(value):
    return json.dumps(
        value, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _ordered_json(data):
    """Only the exact ordered JSON emitted by our client is eligible."""
    def unique(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError
            value[key] = item
        return value

    value = json.loads(data, object_pairs_hook=unique)
    if _wire(value) != data:
        raise ValueError
    return value


def _reasoning_receipt(item):
    """Recognize one narrow provider-owned opaque shape, never free text."""
    if not isinstance(item, dict) or set(item) != {
        "type", "id", "summary", "encrypted_content"
    }:
        return None
    cipher = item.get("encrypted_content")
    if (item.get("type") != "reasoning" or item.get("summary") != []
        or not isinstance(item.get("id"), str)
        or re.fullmatch(r"rs_[A-Za-z0-9_-]+", item["id"]) is None
        or not isinstance(cipher, str) or not 1024 <= len(cipher) <= 4 * 1024 * 1024
        or len(cipher) % 4 or re.fullmatch(r"[A-Za-z0-9_-]+={0,2}", cipher) is None):
        return None
    try:
        decoded = base64.b64decode(cipher, altchars=b"-_", validate=True)
    except ValueError:
        return None
    if base64.urlsafe_b64encode(decoded).decode("ascii") != cipher:
        return None
    return _sha(_wire(item))


def _item_list(items):
    if not isinstance(items, list) or not items:
        return False
    seen = set()
    for item in items:
        if not isinstance(item, dict):
            return False
        identifier = item.get("id")
        if identifier is not None:
            if not isinstance(identifier, str) or identifier in seen:
                return False
            seen.add(identifier)
    return True


def _response_projection(raw):
    """Return a scan-only copy plus eligible item hashes; raw is untouched."""
    value = _ordered_json(raw)
    codex = None
    for key, transport, kind in _TRUSTED_ENVELOPES.values():
        envelope = value.get(key) if isinstance(value, dict) else None
        if (isinstance(envelope, dict) and envelope.get("transport") == transport
                and value.get("object") == kind):
            codex = envelope
            break
    choices = value.get("choices") if isinstance(value, dict) else None
    if (codex is None
        or not isinstance(choices, list) or len(choices) != 1
        or not isinstance(choices[0], dict) or choices[0].get("index") != 0):
        raise ValueError
    message = choices[0].get("message")
    if not isinstance(message, dict) or message.get("role") != "assistant":
        raise ValueError
    nested = message.get("reasoning_content")
    if not isinstance(nested, str):
        raise ValueError
    wrapper = _ordered_json(nested.encode("utf-8"))
    items = codex.get("output_items")
    if (not _item_list(items) or not isinstance(wrapper, dict)
        or set(wrapper) != {_CODEX_ITEMS} or wrapper[_CODEX_ITEMS] != items):
        raise ValueError
    receipts = set()
    for item, duplicate in zip(items, wrapper[_CODEX_ITEMS]):
        receipt = _reasoning_receipt(item)
        if receipt:
            receipts.add(receipt)
            item["encrypted_content"] = duplicate["encrypted_content"] = "<opaque-ciphertext>"
    message["reasoning_content"] = _wire(wrapper).decode("utf-8")
    return _wire(value), receipts


def _request_projection(raw, accepted):
    value = _ordered_json(raw)
    if not isinstance(value, dict) or not isinstance(value.get("messages"), list):
        raise ValueError
    for message in value["messages"]:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        nested = message.get("reasoning_content")
        if not isinstance(nested, str):
            continue
        try:
            wrapper = _ordered_json(nested.encode("utf-8"))
        except (ValueError, UnicodeError, TypeError):
            continue
        if (not isinstance(wrapper, dict) or set(wrapper) != {_CODEX_ITEMS}
            or not _item_list(wrapper[_CODEX_ITEMS])):
            continue
        for item in wrapper[_CODEX_ITEMS]:
            receipt = _reasoning_receipt(item)
            if receipt is not None and receipt in accepted:
                item["encrypted_content"] = "<opaque-ciphertext>"
        message["reasoning_content"] = _wire(wrapper).decode("utf-8")
    return _wire(value)


def _credential_diagnostic(data, known_secret=False):
    """Bounded structural evidence only: no match, context, or arbitrary key."""
    fields = []
    def walk(value, path):
        if len(fields) >= 32:
            return
        if isinstance(value, dict):
            for key, item in value.items():
                walk(item, [*path, key if key in _DIAGNOSTIC_KEYS else "<unlisted-key>"])
        elif isinstance(value, list):
            for index, item in enumerate(value):
                walk(item, [*path, index])
        elif isinstance(value, str):
            count = sum(1 for _ in _SECRET.finditer(value.encode("utf-8")))
            if count:
                fields.append(dict(path=path[:24], field_type="str", characters=len(value),
                    generic_matches=count, field_class=("opaque_candidate" if
                        "encrypted_content" in path else "plaintext_or_unverified")))
    try:
        walk(json.loads(data), [])
    except (ValueError, UnicodeError, TypeError):
        pass
    return dict(schema="agentbench.credential-scan-diagnostic.v1", bytes=len(data),
        known_secret_match=bool(known_secret),
        generic_matches=sum(1 for _ in _SECRET.finditer(data)), fields=fields)


def _private_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if path.parent.is_symlink() or path.is_symlink():
        raise ControllerContextError("archive_symlink")
    os.chmod(path.parent, 0o700)
    digest = write_bytes_new(path, data)
    os.chmod(path, 0o600)
    # Publication must survive a crash before the subsequent HTTP dispatch.
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return digest


def _transaction_complete(messages):
    if not isinstance(messages, list):
        return False
    pending, seen = set(), set()
    for message in messages:
        if not isinstance(message, dict):
            return False
        role = message.get("role")
        if pending and role != "tool":
            return False
        if role == "tool":
            identifier = message.get("tool_call_id")
            if not isinstance(identifier, str) or identifier not in pending:
                return False
            pending.remove(identifier)
        elif role == "assistant":
            calls = message.get("tool_calls") or []
            if not isinstance(calls, list):
                return False
            for call in calls:
                identifier = call.get("id") if isinstance(call, dict) else None
                if (
                    not isinstance(identifier, str)
                    or not identifier
                    or identifier in seen
                ):
                    return False
                pending.add(identifier)
                seen.add(identifier)
        elif role not in ("system", "developer", "user"):
            return False
    return not pending


def _identifier(value):
    if type(value) is int and value >= 0:
        return f"{value:06d}"
    if isinstance(value, str) and re.fullmatch(r"[0-9]{6,}", value):
        return value
    raise ControllerContextError("invalid_snapshot_id")


def _safe_path(root, relative):
    root = Path(root)
    if root.is_symlink():
        raise ControllerContextError("archive_symlink")
    root = root.resolve()
    if not isinstance(relative, str):
        raise ControllerContextError("invalid_archive_path")
    path = root / relative
    if Path(relative).is_absolute() or any(p == ".." for p in Path(relative).parts):
        raise ControllerContextError("archive_path_escape")
    current = root
    for part in Path(relative).parts:
        current = current / part
        if current.is_symlink():
            raise ControllerContextError("archive_symlink")
    try:
        resolved = path.resolve(strict=True)
    except OSError:
        raise ControllerContextError("missing_archive_dependency") from None
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ControllerContextError("archive_path_escape")
    return resolved


def _dependency(root, reference):
    if not isinstance(reference, dict):
        raise ControllerContextError("invalid_blob_reference")
    digest = reference.get("sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ControllerContextError("invalid_blob_hash")
    if reference.get("path") != f"blobs/{digest}.bin":
        raise ControllerContextError("invalid_blob_path")
    path = _safe_path(root, reference["path"])
    if path.stat().st_size != reference.get("bytes") or file_sha(path) != digest:
        raise ControllerContextError("archive_blob_checksum")
    return path.read_bytes()


def _snapshot(root, snapshot_id):
    sid = _identifier(snapshot_id)
    path = _safe_path(root, f"requests/{sid}.json")
    try:
        value = read_json(path)
    except (ValueError, UnicodeError):
        raise ControllerContextError("invalid_request_snapshot") from None
    if (
        not isinstance(value, dict)
        or value.get("schema") != REQUEST_SCHEMA
        or value.get("snapshot_id") != sid
        or value.get("record_sha256")
        != fingerprint({k: v for k, v in value.items() if k != "record_sha256"})
    ):
        raise ControllerContextError("request_snapshot_checksum")
    return value


def restore_payload(root, snapshot_id):
    """Restore this request only; never inspect its response or later snapshots."""
    snapshot = _snapshot(root, snapshot_id)
    try:
        payload = json.loads(_dependency(root, snapshot["payload_template"]))
        for image in snapshot["images"]:
            raw = _dependency(root, image["blob"])
            if image["encoding"] == "base64":
                url = image["prefix"] + base64.b64encode(raw).decode("ascii")
            elif image["encoding"] == "utf8_uri":
                url = raw.decode("utf-8")
            else:
                raise ControllerContextError("unknown_image_encoding")
            if _sha(url.encode()) != image["data_url_sha256"]:
                raise ControllerContextError("image_url_checksum")
            current = payload
            for component in image["payload_path"][:-1]:
                current = current[component]
            final = image["payload_path"][-1]
            if current[final] != {"controller_context_image": image["blob"]["sha256"]}:
                raise ControllerContextError("image_reference_mismatch")
            current[final] = url
        wire = _wire(payload)
        if len(wire) != snapshot["wire_bytes"] or _sha(wire) != snapshot["wire_sha256"]:
            raise ControllerContextError("restored_wire_checksum")
        return payload
    except ControllerContextError:
        raise
    except (KeyError, IndexError, TypeError, ValueError, UnicodeError):
        raise ControllerContextError("invalid_request_representation") from None


def restore_wire(root, snapshot_id):
    return _wire(restore_payload(root, snapshot_id))


def verify_context_snapshot(root, snapshot_id):
    """Return the exact copy inventory, excluding current/future API outputs."""
    root = Path(root)
    snapshot = _snapshot(root, snapshot_id)
    configuration = read_json(_safe_path(root, "archive.json"))
    if configuration.get("schema") != ARCHIVE_SCHEMA or configuration.get(
        "control_protocol"
    ) != snapshot["anchor"].get("control_protocol"):
        raise ControllerContextError("archive_protocol_mismatch")
    payload = restore_payload(root, snapshot_id)
    if snapshot["transaction_complete"] != _transaction_complete(
        payload.get("messages")
    ):
        raise ControllerContextError("transaction_boundary_mismatch")
    sid = snapshot["snapshot_id"]
    paths = {
        f"requests/{sid}.json",
        "archive.json",
        snapshot["payload_template"]["path"],
    }
    paths.update(image["blob"]["path"] for image in snapshot["images"])
    dispatch_path = root / "dispatches" / f"{sid}.json"
    status = "prepared_not_dispatched"
    if dispatch_path.exists():
        dispatch = read_json(_safe_path(root, f"dispatches/{sid}.json"))
        if (
            dispatch.get("request_sha256") != file_sha(root / f"requests/{sid}.json")
            or dispatch.get("wire_sha256") != snapshot["wire_sha256"]
        ):
            raise ControllerContextError("dispatch_binding_mismatch")
        paths.add(f"dispatches/{sid}.json")
        status = "attempted_uncertain"
    inventory = []
    for relative in sorted(paths):
        path = _safe_path(root, relative)
        inventory.append(
            dict(path=relative, sha256=file_sha(path), bytes=path.stat().st_size)
        )
    return dict(
        verified=True,
        snapshot=snapshot,
        wire_sha256=snapshot["wire_sha256"],
        dispatch_status=status,
        inventory=inventory,
    )


# Local OpenAI-compatible servers (vLLM, SGLang, Ollama, ...) accept any key, and their docs use placeholders such
# as ``EMPTY``. Those are not credentials, and an ordinary word like "EMPTY" or "none" in a model's reply must not be
# treated as a leaked key. Only values that could plausibly be a real secret are matched verbatim.
PLACEHOLDER_KEYS = frozenset({"empty", "none", "null", "dummy", "no-key", "nokey", "sk-no-key-required", "token",
                              "api-key", "apikey", "your-api-key", "local", "test"})
MIN_SECRET_CHARS = 12


def scannable_secrets(secrets):
    """The configured keys worth matching verbatim: non-empty, not a placeholder, and long enough to be a key."""
    return tuple(s for s in secrets if isinstance(s, str) and len(s.strip()) >= MIN_SECRET_CHARS
                 and s.strip().lower() not in PLACEHOLDER_KEYS)


class ControllerContextArchive:
    def __init__(self, root, *, control_protocol="legacy-eef-1-5", secrets=(),
                 trusted_provider=None):
        self.root = Path(root)
        if self.root.is_symlink():
            raise ControllerContextError("archive_symlink")
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.root, 0o700)
        self.control_protocol = control_protocol
        self._secrets = tuple(s.encode() for s in scannable_secrets(secrets))
        if trusted_provider is not None and trusted_provider not in _TRUSTED_ENVELOPES:
            raise ControllerContextError("untrusted_opaque_provider")
        self._trusted_provider = trusted_provider
        self._accepted_reasoning = set()
        configuration = dict(
            schema=ARCHIVE_SCHEMA,
            control_protocol=control_protocol,
            serialization="json-utf8-compact-ordered.v1",
            private_response_handling="opaque API bytes; never public reasoning or server hidden state",
        )
        if trusted_provider is not None:
            configuration["credential_scan"] = dict(
                provider=trusted_provider, policy=_OPAQUE_POLICY)
        path = self.root / "archive.json"
        if path.exists():
            if read_json(_safe_path(self.root, "archive.json")) != configuration:
                raise ControllerContextError("archive_configuration_mismatch")
        else:
            _private_write(path, encoded(configuration))
        ids = [
            int(p.stem)
            for p in (self.root / "requests").glob("*.json")
            if p.stem.isdigit()
        ]
        self._next_index = max(ids, default=-1) + 1
        if trusted_provider is not None:
            # A reopened private archive trusts only its own hash-verified,
            # accepted responses, never an external allowlist or another run.
            for path in sorted((self.root / "responses").glob("*.json")):
                record = read_json(_safe_path(self.root, f"responses/{path.name}"))
                if (record.get("schema") != "agentbench.controller-context-response.v1"
                    or record.get("credential_scan_policy") != _OPAQUE_POLICY):
                    continue
                snapshot = _snapshot(self.root, record.get("snapshot_id"))
                if (record.get("request_sha256") != file_sha(
                    self.root / "requests" / f"{record['snapshot_id']}.json")
                    or record.get("wire_sha256") != snapshot["wire_sha256"]):
                    raise ControllerContextError("response_request_binding_changed")
                raw = _dependency(self.root, record.get("raw"))
                try:
                    projected, receipts = _response_projection(raw)
                except (ValueError, UnicodeError, TypeError):
                    continue
                if self._has_secret(projected) or any(s in raw for s in self._secrets):
                    raise ControllerContextError("accepted_response_credential_changed")
                self._accepted_reasoning.update(receipts)

    def _has_secret(self, data):
        return bool(_SECRET.search(data)) or any(
            secret in data for secret in self._secrets
        )

    def _credential_scan(self, data, *, response=False, response_format=None):
        known = any(secret in data for secret in self._secrets)
        projected, receipts = data, set()
        if self._trusted_provider in _TRUSTED_ENVELOPES:
            try:
                if response and response_format == "json":
                    projected, receipts = _response_projection(data)
                elif not response:
                    projected = _request_projection(data, self._accepted_reasoning)
            except (ValueError, UnicodeError, TypeError):
                pass  # Unrecognized/forged envelopes retain the full scan.
        rejected = known or bool(_SECRET.search(projected))
        return rejected, receipts, _credential_diagnostic(data, known) if rejected else None

    def _blob(self, data):
        digest = _sha(data)
        relative = f"blobs/{digest}.bin"
        path = self.root / relative
        if path.exists():
            if path.is_symlink() or path.read_bytes() != data:
                raise ControllerContextError("archive_blob_collision")
        else:
            _private_write(path, data)
        return dict(path=relative, sha256=digest, bytes=len(data))

    def before_dispatch(
        self,
        *,
        wire,
        anchor,
        image_audit=None,
        prepared_source_sha256=None,
        projection=None,
        current_observation=None,
    ):
        """Stage an immutable snapshot; this does not mean HTTP was attempted."""
        if not isinstance(wire, bytes):
            raise ControllerContextError("credential_in_request")
        rejected, _, diagnostic = self._credential_scan(wire)
        if rejected:
            evidence = encoded(dict(category="credential_in_request", diagnostic=diagnostic))
            path = self.root / "rejections" / f"{self._next_index:06d}-{_sha(evidence)}.json"
            if not path.exists():
                _private_write(path, evidence)
            elif path.is_symlink() or path.read_bytes() != evidence:
                raise ControllerContextError("credential_diagnostic_changed")
            raise ControllerContextError("credential_in_request")
        try:
            body = json.loads(wire)
            if not isinstance(body, dict) or _wire(body) != wire:
                raise ValueError
        except (ValueError, UnicodeError):
            raise ControllerContextError("request_wire_not_ordered_json") from None
        required = {
            "episode_id",
            "native_tick",
            "decision",
            "model_call",
            "tool_call",
            "request_id",
            "phase",
        }
        if not isinstance(anchor, dict) or not required <= anchor.keys():
            raise ControllerContextError("missing_context_anchor")
        coordinates = {key: copy.deepcopy(anchor[key]) for key in sorted(required)}
        for key in ("native_tick", "decision", "model_call", "tool_call"):
            if type(coordinates[key]) is not int or coordinates[key] < 0:
                raise ControllerContextError("invalid_context_anchor")
        coordinates["control_protocol"] = self.control_protocol
        images = []

        def walk(value, path):
            if isinstance(value, list):
                return [walk(item, [*path, index]) for index, item in enumerate(value)]
            if not isinstance(value, dict):
                return value
            result = {key: walk(item, [*path, key]) for key, item in value.items()}
            if value.get("type") != "image_url":
                return result
            descriptor = value.get("image_url")
            url = descriptor.get("url") if isinstance(descriptor, dict) else descriptor
            if not isinstance(url, str) or not url.startswith("data:image/"):
                return result
            match = _IMAGE.fullmatch(url)
            raw, encoding, prefix, mime = url.encode(), "utf8_uri", None, None
            if match:
                mime, text = match.groups()
                try:
                    decoded = base64.b64decode(text, validate=True)
                    if base64.b64encode(decoded).decode("ascii") == text:
                        raw, encoding, prefix = (
                            decoded,
                            "base64",
                            f"data:{mime};base64,",
                        )
                except ValueError:
                    pass
            reference = self._blob(raw)
            location = (
                [*path, "image_url", "url"]
                if isinstance(descriptor, dict)
                else [*path, "image_url"]
            )
            images.append(
                dict(
                    payload_path=location,
                    blob=reference,
                    encoding=encoding,
                    prefix=prefix,
                    mime=mime,
                    data_url_sha256=_sha(url.encode()),
                )
            )
            marker = {"controller_context_image": reference["sha256"]}
            if isinstance(descriptor, dict):
                result["image_url"]["url"] = marker
            else:
                result["image_url"] = marker
            return result

        template = walk(body, [])
        metadata = dict(
            schema=REQUEST_SCHEMA,
            snapshot_id=_identifier(self._next_index),
            prepared_utc=utc(),
            anchor=coordinates,
            transaction_complete=_transaction_complete(body.get("messages")),
            wire_sha256=_sha(wire),
            wire_bytes=len(wire),
            prepared_source_sha256=prepared_source_sha256,
            payload_template=self._blob(_wire(template)),
            images=images,
            model=body.get("model"),
            generation={
                key: copy.deepcopy(value)
                for key, value in body.items()
                if key not in ("messages", "tools", "model")
            },
            message_count=len(body.get("messages", [])),
            tool_count=len(body.get("tools", [])),
            image_transport=copy.deepcopy(image_audit),
            projection=copy.deepcopy(projection),
            current_observation=copy.deepcopy(current_observation),
            stage="prepared_before_budget_and_dispatch",
        )
        if self._has_secret(encoded(metadata)):
            raise ControllerContextError("credential_in_metadata")
        metadata["record_sha256"] = fingerprint(metadata)
        _private_write(
            self.root / "requests" / f"{metadata['snapshot_id']}.json",
            encoded(metadata),
        )
        self._next_index += 1
        return copy.deepcopy(metadata)

    stage_request = before_dispatch

    def _binding(self, snapshot):
        sid = snapshot["snapshot_id"]
        stored = _snapshot(self.root, sid)
        if snapshot != stored:
            raise ControllerContextError("request_receipt_changed")
        return dict(
            snapshot_id=sid,
            request_sha256=file_sha(self.root / f"requests/{sid}.json"),
            wire_sha256=stored["wire_sha256"],
        )

    def mark_dispatched(self, snapshot, *, wire=None):
        binding = self._binding(snapshot)
        actual = restore_wire(self.root, snapshot["snapshot_id"])
        if wire is not None and wire != actual:
            raise ControllerContextError("dispatch_wire_mismatch")
        record = dict(
            schema="agentbench.controller-context-dispatch.v1",
            **binding,
            utc=utc(),
            status="attempted_uncertain",
            provider_received_not_proven=True,
        )
        _private_write(
            self.root / "dispatches" / f"{snapshot['snapshot_id']}.json",
            encoded(record),
        )
        return record

    def after_response(
        self,
        snapshot,
        *,
        raw,
        http_status,
        complete=True,
        response_format=None,
        response_model=None,
    ):
        if response_format is not None:
            from .gateway_stream import SSE_FORMATS

            if not isinstance(response_format, str) or response_format not in {
                "json",
                *SSE_FORMATS,
            }:
                raise ControllerContextError("response_format_invalid")
            if response_format in SSE_FORMATS and (
                not isinstance(response_model, str) or not response_model.strip()
            ):
                raise ControllerContextError("stream_response_model_binding_required")
        rejected, receipts, diagnostic = self._credential_scan(
            raw, response=True, response_format=response_format)
        if rejected:
            self.after_error(
                snapshot, category="credential_echo", http_status=http_status,
                credential_diagnostic=diagnostic,
            )
            raise ControllerContextError("credential_echo")
        record = dict(
            schema="agentbench.controller-context-response.v1",
            **self._binding(snapshot),
            utc=utc(),
            http_status=http_status,
            complete=bool(complete),
            raw=self._blob(raw),
            opaque=True,
            public_reasoning_exported=False,
        )
        if response_format is not None:
            record["response_format"] = response_format
            record["response_model"] = response_model
        if self._trusted_provider is not None:
            record["credential_scan_policy"] = _OPAQUE_POLICY
        _private_write(
            self.root / "responses" / f"{snapshot['snapshot_id']}.json", encoded(record)
        )
        self._accepted_reasoning.update(receipts)
        return record

    def after_error(
        self,
        snapshot,
        *,
        category,
        http_status=None,
        raw=None,
        complete=False,
        stream_diagnostic=None,
        credential_diagnostic=None,
    ):
        if not isinstance(category, str) or not re.fullmatch(
            r"[a-z0-9_]{1,128}", category
        ):
            raise ControllerContextError("invalid_error_category")
        diagnostic = None
        if stream_diagnostic is not None:
            from .gateway_stream import validate_stream_diagnostic

            try:
                diagnostic = validate_stream_diagnostic(stream_diagnostic)
            except (TypeError, ValueError):
                raise ControllerContextError("invalid_stream_diagnostic") from None
            if diagnostic["category"] != category or (
                raw is not None and diagnostic["response_bytes"] != len(raw)
            ):
                raise ControllerContextError("stream_diagnostic_binding_mismatch")
            if self._has_secret(encoded(diagnostic)):
                raise ControllerContextError("credential_in_stream_diagnostic")
        omitted = raw is not None and self._has_secret(raw)
        record = dict(
            schema="agentbench.controller-context-error.v1",
            **self._binding(snapshot),
            utc=utc(),
            category=category,
            http_status=http_status,
            complete=bool(complete),
            raw=self._blob(raw) if raw is not None and not omitted else None,
            body_omitted="credential_echo" if omitted else None,
            body_sha256=_sha(raw) if raw is not None else None,
            opaque=True,
        )
        if diagnostic is not None:
            record["stream_diagnostic"] = diagnostic
        if credential_diagnostic is not None:
            # This argument is produced only by our structural scanner above.
            # Validate by recomputing its fixed shape, never persist user data.
            if (category != "credential_echo" or not isinstance(credential_diagnostic, dict)
                or set(credential_diagnostic) != {"schema", "bytes", "known_secret_match", "generic_matches", "fields"}
                or credential_diagnostic.get("schema") != "agentbench.credential-scan-diagnostic.v1"
                or not isinstance(credential_diagnostic.get("fields"), list)):
                raise ControllerContextError("invalid_credential_diagnostic")
            for field in credential_diagnostic.get("fields", []):
                if (not isinstance(field, dict) or set(field) != {"path", "field_type", "characters", "generic_matches", "field_class"}
                    or field.get("field_type") != "str"
                    or field.get("field_class") not in {"opaque_candidate", "plaintext_or_unverified"}
                    or not isinstance(field.get("path"), list)
                    or len(field["path"]) > 24
                    or any(not (type(p) is int and p >= 0 or isinstance(p, str) and p in _DIAGNOSTIC_KEYS | {"<unlisted-key>"}) for p in field["path"])
                    or any(type(field.get(k)) is not int or field[k] < 0 for k in ("characters", "generic_matches"))):
                    raise ControllerContextError("invalid_credential_diagnostic")
            if (type(credential_diagnostic.get("bytes")) is not int or credential_diagnostic["bytes"] < 0
                or type(credential_diagnostic.get("generic_matches")) is not int or credential_diagnostic["generic_matches"] < 0
                or type(credential_diagnostic.get("known_secret_match")) is not bool
                or len(credential_diagnostic["fields"]) > 32):
                raise ControllerContextError("invalid_credential_diagnostic")
            record["credential_diagnostic"] = copy.deepcopy(credential_diagnostic)
        _private_write(
            self.root / "errors" / f"{snapshot['snapshot_id']}.json", encoded(record)
        )
        return record
