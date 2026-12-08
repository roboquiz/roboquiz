import base64
import copy
import hashlib
import io
import json

import pytest
from PIL import Image

from agentbench.gateway import GatewayChatTransport


def settings(tmp_path):
    return dict(
        provider="local-openai",
        endpoint="http://localhost:18435/v1/chat/completions",
        model="fixture",
        account_lock=str(tmp_path / "lock"),
        min_start_interval_seconds=0,
        diagnostic_only=True,
        image_transport={"format": "jpeg", "quality": 95},
    )


def test_final_wire_transcodes_once_and_audit_exists_even_on_http_error(tmp_path):
    import urllib.error

    buf = io.BytesIO()
    Image.new("RGB", (40, 30), (133, 45, 213)).save(buf, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    body = dict(
        model="fixture",
        messages=[
            {
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": url}}],
            }
        ],
    )
    original = copy.deepcopy(body)
    sent = []

    class Opener:
        def open(self, request, **kwargs):
            sent.append(request.data)
            payload = json.loads(request.data)
            actual = payload["messages"][0]["content"][0]["image_url"]["url"]
            assert actual.startswith("data:image/jpeg;base64,")
            assert Image.open(
                io.BytesIO(base64.b64decode(actual.split(",", 1)[1]))
            ).size == (40, 30)
            raise urllib.error.HTTPError(
                request.full_url,
                413,
                "Rejected",
                {},
                io.BytesIO(b'{"error":{"type":"request_too_large"}}'),
            )

    transport = GatewayChatTransport(settings(tmp_path), None, opener=Opener())
    transport.request_audit_root = tmp_path / "transmission"
    # Multiple prepare passes must never recompress images.
    prepared = transport.prepare_payload(transport.prepare_payload(body))
    assert prepared["messages"] == body["messages"]
    for _ in range(2):
        with pytest.raises(Exception) as error:
            transport.complete(prepared)
        assert error.value.category == "http_413"
    assert sent[0] == sent[1] and body == original
    audits = sorted((tmp_path / "transmission").glob("*.json"))
    assert len(audits) == 2
    audit = json.loads(audits[0].read_text())
    assert audit["transmitted_payload_sha256"] == hashlib.sha256(sent[0]).hexdigest()
    assert audit["image_transport"]["lossy"] is True
    assert audit["image_transport"]["image_count"] == 1
    assert audit["image_transport"]["images"][0]["source_mime"] == "image/png"
    assert url not in audits[0].read_text()


def test_formal_config_cannot_enable_diagnostic_transcoding(tmp_path):
    cfg = settings(tmp_path)
    cfg["diagnostic_only"] = False
    with pytest.raises(ValueError, match="diagnostic-only"):
        GatewayChatTransport(cfg, None)
