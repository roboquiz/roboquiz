"""Zero-network evidence for historical, exact controller input snapshots."""

import base64
import copy
import io
import json
import urllib.error

import pytest
from PIL import Image

from agentbench.controller_context import (
    ControllerContextArchive,
    ControllerContextError,
    restore_payload,
    restore_wire,
    verify_context_snapshot,
)
from agentbench.gateway import GatewayChatTransport, GatewayFailure, GatewayVQA
from agentbench.resources import BudgetedTransport, BudgetExceeded


def wire(body):
    return json.dumps(
        body, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode()


def anchor(**changes):
    return dict(
        episode_id="episode",
        native_tick=3,
        decision=1,
        model_call=2,
        tool_call=2,
        request_id="observation-request",
        phase="act",
        **changes,
    )


def payload():
    image = io.BytesIO()
    Image.new("RGB", (16, 12), (123, 45, 67)).save(image, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(image.getvalue()).decode()
    return dict(
        model="fixture",
        messages=[
            dict(role="system", content="Original robot manual."),
            dict(
                role="assistant",
                content=None,
                reasoning_content="opaque-prior-provider-field",
                tool_calls=[
                    dict(
                        id="prior",
                        type="function",
                        function=dict(name="robodojo_act", arguments="{}"),
                    )
                ],
            ),
            dict(role="tool", tool_call_id="prior", content='{"step_id":3}'),
            dict(
                role="user", content=[dict(type="image_url", image_url=dict(url=url))]
            ),
        ],
        tools=[dict(type="function", function=dict(name="robodojo_act"))],
        temperature=0,
        tool_choice="required",
        stream=False,
    )


def config(tmp_path):
    return dict(
        provider="local-openai",
        model="fixture",
        endpoint="http://localhost:18435/v1/chat/completions",
        account_lock=str(tmp_path / "account.lock"),
        min_start_interval_seconds=0,
        diagnostic_only=True,
        image_transport=dict(format="jpeg", quality=90),
    )


class Response:
    status = 200

    def __init__(self, raw):
        self.raw = raw

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def read(self, limit):
        return self.raw


def test_exact_wire_and_images_restore_with_private_opaque_response(tmp_path):
    root = tmp_path / "private/controller_context"
    archive = ControllerContextArchive(root, secrets=("fixture-secret",))
    body = payload()
    snapshot = archive.before_dispatch(wire=wire(body), anchor=anchor())
    archive.mark_dispatched(snapshot)
    raw = b'{"model":"fixture","choices":[{"message":{"reasoning_content":"opaque-current-provider-field","content":"answer"}}]}'
    archive.after_response(snapshot, raw=raw, http_status=200)
    sid = snapshot["snapshot_id"]
    assert restore_payload(root, sid) == body
    assert restore_wire(root, sid) == wire(body)
    verified = verify_context_snapshot(root, sid)
    assert verified["verified"] is True
    assert verified["snapshot"]["transaction_complete"] is True
    assert verified["dispatch_status"] == "attempted_uncertain"
    assert all(
        not row["path"].startswith(("responses/", "errors/"))
        for row in verified["inventory"]
    )
    assert "opaque-current-provider-field" not in json.dumps(verified)
    assert "opaque-prior-provider-field" not in json.dumps(verified)
    assert (root.stat().st_mode & 0o777) == 0o700


def test_tampered_dependency_is_refused(tmp_path):
    archive = ControllerContextArchive(tmp_path)
    snapshot = archive.before_dispatch(wire=wire(payload()), anchor=anchor())
    verified = verify_context_snapshot(tmp_path, snapshot["snapshot_id"])
    blob = next(
        row for row in verified["inventory"] if row["path"].startswith("blobs/")
    )
    (tmp_path / blob["path"]).write_bytes(b"tampered")
    with pytest.raises(ControllerContextError):
        restore_wire(tmp_path, snapshot["snapshot_id"])


def test_credential_refusal_never_persists_the_value(tmp_path):
    credential = "fixture-private-key-do-not-save"
    archive = ControllerContextArchive(tmp_path, secrets=(credential,))
    body = payload()
    body["messages"][0]["content"] = credential
    with pytest.raises(ControllerContextError, match="credential"):
        archive.before_dispatch(wire=wire(body), anchor=anchor())
    snapshot = archive.before_dispatch(wire=wire(payload()), anchor=anchor())
    with pytest.raises(ControllerContextError, match="credential"):
        archive.after_response(snapshot, raw=credential.encode(), http_status=200)
    assert all(
        credential.encode() not in p.read_bytes()
        for p in tmp_path.rglob("*")
        if p.is_file()
    )


def test_final_jpeg_is_staged_and_verified_before_opener(tmp_path):
    root = tmp_path / "private/controller_context"
    archive = ControllerContextArchive(root)
    seen = []

    class Opener:
        def open(self, request, **kwargs):
            sid = transport.controller_context_snapshot["snapshot_id"]
            assert restore_wire(root, sid) == request.data
            assert (root / "dispatches" / f"{sid}.json").is_file()
            seen.append(request.data)
            return Response(
                b'{"model":"fixture","choices":[{"message":{"content":"ok"}}]}'
            )

    transport = GatewayChatTransport(config(tmp_path), None, opener=Opener())
    transport.controller_context_archive = archive
    original = payload()
    transport.stage_controller_payload(original, anchor=anchor())
    sid = transport.controller_context_snapshot["snapshot_id"]
    restored = restore_payload(root, sid)
    uri = restored["messages"][-1]["content"][0]["image_url"]["url"]
    assert uri.startswith("data:image/jpeg;base64,")
    transport.complete(original)
    assert len(seen) == 1 and restore_wire(root, sid) == seen[0]
    assert original == payload()


def test_unstaged_or_changed_body_never_reaches_network(tmp_path):
    class Opener:
        def open(self, *args, **kwargs):
            raise AssertionError("A changed historical request must not be sent")

    transport = GatewayChatTransport(config(tmp_path), None, opener=Opener())
    transport.controller_context_archive = ControllerContextArchive(
        tmp_path / "archive"
    )
    body = payload()
    transport.stage_controller_payload(body, anchor=anchor())
    body["messages"][0]["content"] += "changed"
    with pytest.raises(ControllerContextError):
        transport.complete(body)


def test_prepared_snapshot_exists_without_any_network_dispatch(tmp_path):
    archive = ControllerContextArchive(tmp_path / "archive")
    transport = GatewayChatTransport(config(tmp_path), None)
    transport.controller_context_archive = archive
    transport.stage_controller_payload(payload(), anchor=anchor())
    sid = transport.controller_context_snapshot["snapshot_id"]
    verified = verify_context_snapshot(archive.root, sid)
    assert verified["dispatch_status"] == "prepared_not_dispatched"
    assert verified["snapshot"]["transaction_complete"] is True


@pytest.mark.parametrize("change", ["pending", "orphan", "reused"])
def test_incomplete_tool_transaction_is_archived_but_unselectable(tmp_path, change):
    body = payload()
    if change == "pending":
        body["messages"].pop(2)
    elif change == "orphan":
        body["messages"][2]["tool_call_id"] = "unrelated"
    else:
        body["messages"].extend(copy.deepcopy(body["messages"][1:3]))
    archive = ControllerContextArchive(tmp_path)
    snapshot = archive.before_dispatch(wire=wire(body), anchor=anchor())
    assert snapshot["transaction_complete"] is False
    assert restore_wire(tmp_path, snapshot["snapshot_id"]) == wire(body)


def test_plain_vqa_transport_is_not_implicitly_archived(tmp_path):
    vqa = GatewayVQA(config(tmp_path), None)
    assert vqa.transport.controller_context_archive is None
    assert not (tmp_path / "private/controller_context").exists()


def test_budget_rejection_preserves_prepared_snapshot_without_opener(tmp_path):
    archive = ControllerContextArchive(tmp_path / "archive")

    class NoNetwork:
        def open(self, *args, **kwargs):
            raise AssertionError("Budget rejection must precede network")

    class Budget:
        def before_request(self, body):
            assert len(list((archive.root / "requests").glob("*.json"))) == 1
            raise BudgetExceeded("max_requests")

    base = GatewayChatTransport(config(tmp_path), None, opener=NoNetwork())
    base.controller_context_archive = archive
    base.stage_controller_payload(payload(), anchor=anchor())
    with pytest.raises(BudgetExceeded, match="max_requests"):
        BudgetedTransport(base, Budget()).complete(payload())
    sid = base.controller_context_snapshot["snapshot_id"]
    assert (
        verify_context_snapshot(archive.root, sid)["dispatch_status"]
        == "prepared_not_dispatched"
    )


def test_distinct_same_tick_preparations_deduplicate_image_bytes(tmp_path):
    archive = ControllerContextArchive(tmp_path)
    first = archive.before_dispatch(wire=wire(payload()), anchor=anchor())
    second = archive.before_dispatch(wire=wire(payload()), anchor=anchor())
    assert first["snapshot_id"] != second["snapshot_id"]
    assert first["anchor"] == second["anchor"]
    assert first["images"][0]["blob"] == second["images"][0]["blob"]
    assert first["payload_template"] == second["payload_template"]
    assert len(list((tmp_path / "blobs").glob("*.bin"))) == 2


def test_http_failure_keeps_opaque_prefix_and_request_binding(tmp_path):
    archive = ControllerContextArchive(tmp_path / "archive")
    opaque = b'{"error":{"message":"private provider detail"}}'

    class Rejected:
        def open(self, request, **kwargs):
            raise urllib.error.HTTPError(
                request.full_url, 504, "Rejected", {}, io.BytesIO(opaque)
            )

    base = GatewayChatTransport(config(tmp_path), None, opener=Rejected())
    base.controller_context_archive = archive
    base.stage_controller_payload(payload(), anchor=anchor())
    with pytest.raises(GatewayFailure, match="http_504"):
        base.complete(payload())
    sid = base.controller_context_snapshot["snapshot_id"]
    error = json.loads((archive.root / "errors" / f"{sid}.json").read_text())
    assert error["category"] == "http_504"
    assert (archive.root / error["raw"]["path"]).read_bytes() == opaque
    assert "private provider detail" not in json.dumps(error)
    assert restore_wire(archive.root, sid) is not None


@pytest.mark.parametrize("placeholder", ["EMPTY", "none", "sk-no-key-required", "short-key"])
def test_placeholder_keys_are_not_matched_as_leaked_credentials(tmp_path, placeholder):
    # Local vLLM/SGLang servers accept any key; a reply that says "EMPTY" or "none" is not a credential leak.
    archive = ControllerContextArchive(tmp_path, secrets=(placeholder,))
    snapshot = archive.before_dispatch(wire=wire(payload()), anchor=anchor())
    archive.mark_dispatched(snapshot)
    raw = ('{"model":"fixture","choices":[{"message":{"content":"The bin is %s; the cup is %s."}}]}'
           % (placeholder.upper(), placeholder)).encode()
    archive.after_response(snapshot, raw=raw, http_status=200)
    assert verify_context_snapshot(tmp_path, snapshot["snapshot_id"])["verified"] is True
