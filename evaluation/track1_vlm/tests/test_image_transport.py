"""Image compression is explicit, auditable and leaves observation evidence intact."""

import base64
import copy
import hashlib
import io
import json

import pytest
from PIL import Image

from agentbench.image_transport import ImageTransportInvalid, prepare_image_transport

JPEG = {"image_transport": {"format": "jpeg", "quality": 95}}


def test_explicit_quality90_retains_geometry_and_audits_actual_encoding():
    import io
    import base64

    buf = io.BytesIO()
    Image.new("RGB", (640, 480), (125, 72, 219)).save(buf, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    payload = {
        "messages": [
            {
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": url}}],
            }
        ]
    }
    result, audit = prepare_image_transport(
        payload, {"image_transport": {"format": "jpeg", "quality": 90}}
    )
    assert audit["quality"] == audit["images"][0]["quality"] == 90
    assert audit["images"][0]["source_dimensions"] == [640, 480]
    assert audit["images"][0]["transmitted_dimensions"] == [640, 480]
    assert result["messages"][0]["content"][0]["image_url"]["url"].startswith(
        "data:image/jpeg;"
    )
    assert payload["messages"][0]["content"][0]["image_url"]["url"] == url


def encoded_image(mode="RGB", size=(640, 480), *, format="PNG"):
    image = Image.new(mode, size)
    if mode == "RGB":
        image.putdata(
            [
                ((x * 7 + y) % 256, (x + y * 3) % 256, (x * 2 + y * 5) % 256)
                for y in range(size[1])
                for x in range(size[0])
            ]
        )
    buffer = io.BytesIO()
    image.save(buffer, format=format)
    raw = buffer.getvalue()
    return (
        image,
        raw,
        "data:image/"
        + format.lower().replace("jpg", "jpeg")
        + ";base64,"
        + base64.b64encode(raw).decode("ascii"),
    )


def payload(urls):
    return dict(
        model="unchanged/model",
        messages=[
            dict(role="system", content="Unchanged public instructions."),
            dict(
                role="user",
                content=[dict(type="text", text="Three original views, same order.")]
                + [
                    dict(
                        type="image_url",
                        image_url=dict(url=url, detail="high"),
                        camera=f"camera-{index}",
                    )
                    for index, url in enumerate(urls)
                ],
            ),
        ],
        tools=[dict(function=dict(name="robodojo_act", parameters={}))],
        temperature=0,
    )


@pytest.mark.parametrize(
    "setting",
    [
        {},
        {"image_transport": None},
        {"image_transport": "none"},
        {"image_transport": {"format": "none"}},
    ],
)
def test_default_transport_preserves_exact_bytes_and_is_a_deepcopy(setting):
    _, _, url = encoded_image(size=(8, 8))
    original = payload([url])
    before = json.dumps(original, separators=(",", ":")).encode()
    prepared, audit = prepare_image_transport(original, setting)
    assert json.dumps(prepared, separators=(",", ":")).encode() == before
    assert audit["enabled"] is False and audit["lossy"] is False
    prepared["messages"][1]["content"][1]["image_url"]["url"] = "new copy only"
    assert json.dumps(original, separators=(",", ":")).encode() == before


def test_jpeg_preserves_every_view_dimensions_metadata_and_original_source():
    image, raw, url = encoded_image()
    original = payload([url, url, url])
    before = copy.deepcopy(original)
    prepared, audit = prepare_image_transport(original, JPEG)
    assert original == before
    assert len(prepared["messages"][1]["content"]) == 4
    assert prepared["messages"][0] == original["messages"][0]
    assert prepared["tools"] == original["tools"]
    assert (
        prepared["messages"][1]["content"][0] == original["messages"][1]["content"][0]
    )
    assert audit["image_count"] == 3 and audit["lossy"] is True
    assert audit["source_evidence_modified"] is False
    source_pixel_sha = hashlib.sha256(image.tobytes()).hexdigest()
    for index, entry in enumerate(prepared["messages"][1]["content"][1:]):
        assert entry["camera"] == f"camera-{index}"
        assert entry["image_url"]["detail"] == "high"
        transmitted = base64.b64decode(
            entry["image_url"]["url"].split(",", 1)[1], validate=True
        )
        with Image.open(io.BytesIO(transmitted)) as decoded:
            assert decoded.format == "JPEG" and decoded.size == (640, 480)
            decoded_sha = hashlib.sha256(decoded.convert("RGB").tobytes()).hexdigest()
        row = audit["images"][index]
        assert row["source_encoded_sha256"] == hashlib.sha256(raw).hexdigest()
        assert row["source_pixel_sha256"] == source_pixel_sha
        assert (
            row["transmitted_encoded_sha256"] == hashlib.sha256(transmitted).hexdigest()
        )
        assert row["transmitted_decoded_pixel_sha256"] == decoded_sha
        assert row["source_dimensions"] == row["transmitted_dimensions"] == [640, 480]
        assert (
            row["quality"] == 95 and row["subsampling"] == 0 and row["optimize"] is True
        )
        assert row["lossy"] is True and decoded_sha != source_pixel_sha
    assert "data:image" not in json.dumps(audit)
    assert len(json.dumps(audit)) < 12_000
    repeated, repeated_audit = prepare_image_transport(original, JPEG)
    assert repeated == prepared and repeated_audit == audit


def test_string_descriptor_and_grayscale_are_handled_without_resizing():
    _, _, url = encoded_image("L", (17, 11))
    original = dict(messages=[dict(content=[dict(type="image_url", image_url=url)])])
    prepared, audit = prepare_image_transport(original, JPEG)
    assert isinstance(prepared["messages"][0]["content"][0]["image_url"], str)
    assert audit["images"][0]["source_dimensions"] == [17, 11]
    assert audit["images"][0]["transmitted_dimensions"] == [17, 11]


@pytest.mark.parametrize(
    "url",
    [
        "https://example.test/private.png",
        "data:image/png;base64,not-valid@",
        "data:image/png;base64,",
        "data:image/png;utf8,hello",
        "data:text/plain;base64,aGVsbG8=",
        "data:image/png;base64,aGVsbG8=",
        "data:image/png;base64,aGVsbG8=\n",
        None,
    ],
)
def test_invalid_or_remote_images_fail_without_replacing_source(url):
    original = payload([url])
    before = copy.deepcopy(original)
    with pytest.raises(ImageTransportInvalid):
        prepare_image_transport(original, JPEG)
    assert original == before


def test_mime_mismatch_alpha_and_pixel_limit_are_rejected():
    _, _, jpeg = encoded_image(size=(8, 8), format="JPEG")
    _, _, alpha = encoded_image("RGBA", (8, 8))
    _, _, large = encoded_image("L", (1025, 1024))
    for url, reason in [
        (jpeg.replace("image/jpeg", "image/png"), "mime_format"),
        (alpha, "opaque_rgb"),
        (large, "pixel_limit"),
    ]:
        with pytest.raises(ImageTransportInvalid, match=reason):
            prepare_image_transport(payload([url]), JPEG)


def test_too_many_views_are_rejected_rather_than_silently_removed():
    _, _, url = encoded_image(size=(8, 8))
    with pytest.raises(ImageTransportInvalid, match="image_count_limit"):
        prepare_image_transport(payload([url] * 10), JPEG)


@pytest.mark.parametrize(
    "setting",
    [
        {"format": "jpeg"},
        {"format": "jpeg", "quality": 94},
        {"format": "jpeg", "quality": True},
        {"format": "png", "quality": 95},
        {"format": "jpeg", "quality": 95, "resize": [320, 240]},
    ],
)
def test_encoding_settings_are_explicit_and_do_not_allow_hidden_resizing(setting):
    with pytest.raises(ImageTransportInvalid):
        prepare_image_transport(payload([]), {"image_transport": setting})
