"""Explicit image encoding for diagnostics, preserving source evidence in memory.

JPEG is lossy. This pure function never resizes, crops, annotates or removes a
view, and never changes the supplied payload or any file. Call it once on the
original payload at the final transport boundary; do not recompress its result.
"""

from __future__ import annotations

import base64
import binascii
import copy
import hashlib
import io
import re

from PIL import Image

SCHEMA = "agentbench.image-transport.v1"
MAX_IMAGE_PIXELS = 1_048_576
MAX_ENCODED_IMAGE_BYTES = 8 * 1024 * 1024
MAX_IMAGES = 9
_DATA_URL = re.compile(
    r"data:(image/(?:png|jpeg|webp));base64,([A-Za-z0-9+/]*={0,2})\Z"
)
_MIME_FORMAT = {"image/png": "PNG", "image/jpeg": "JPEG", "image/webp": "WEBP"}


class ImageTransportInvalid(ValueError):
    category = "image_transport_invalid"


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _settings(config):
    if not isinstance(config, dict):
        raise ImageTransportInvalid("image_transport_config_must_be_an_object")
    setting = config.get("image_transport")
    if setting is None or setting == "none":
        return None
    if not isinstance(setting, dict):
        raise ImageTransportInvalid("image_transport_setting_invalid")
    if setting == {"format": "none"}:
        return None
    if set(setting) != {"format", "quality"} or (
        setting.get("format") != "jpeg"
        or type(setting.get("quality")) is not int
        or setting["quality"] not in (90, 95)
    ):
        raise ImageTransportInvalid(
            "image_transport_requires_explicit_jpeg_quality_90_or_95"
        )
    return setting


def _decode(url):
    if not isinstance(url, str) or len(url) > (
        4 * ((MAX_ENCODED_IMAGE_BYTES + 2) // 3) + 64
    ):
        raise ImageTransportInvalid("image_data_url_missing_or_too_large")
    match = _DATA_URL.fullmatch(url)
    if match is None:
        raise ImageTransportInvalid("image_requires_supported_strict_base64_data_url")
    mime, encoded = match.groups()
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error):
        raise ImageTransportInvalid("image_base64_invalid") from None
    if not raw or len(raw) > MAX_ENCODED_IMAGE_BYTES:
        raise ImageTransportInvalid("image_encoded_byte_limit")
    # Reject noncanonical padding/unused bits as well as invalid alphabet.
    if base64.b64encode(raw).decode("ascii") != encoded:
        raise ImageTransportInvalid("image_base64_noncanonical")
    try:
        with Image.open(io.BytesIO(raw)) as pixels:
            width, height = pixels.size
            if width <= 0 or height <= 0 or width * height > MAX_IMAGE_PIXELS:
                raise ImageTransportInvalid("image_pixel_limit")
            if pixels.format != _MIME_FORMAT[mime]:
                raise ImageTransportInvalid("image_mime_format_mismatch")
            if getattr(pixels, "n_frames", 1) != 1:
                raise ImageTransportInvalid("animated_images_are_not_supported")
            if pixels.mode not in {"RGB", "L"}:
                raise ImageTransportInvalid("image_requires_opaque_rgb_or_grayscale")
            if pixels.getexif().get(274, 1) != 1:
                raise ImageTransportInvalid("image_orientation_transform_not_allowed")
            pixels.load()
            rgb = pixels.convert("RGB")
    except ImageTransportInvalid:
        raise
    except (OSError, ValueError, Image.DecompressionBombError):
        raise ImageTransportInvalid("image_pixels_invalid") from None
    return mime, raw, rgb


def prepare_image_transport(payload, config):
    """Return ``(deepcopy_payload, small_audit)`` without I/O or network calls.

    The caller owns whether a diagnostic is authorized. No setting means the
    original encoded image URLs remain byte-for-byte identical, without even a
    decode. Explicit JPEG95 validates and encodes every image_url exactly once.
    Audits contain hashes and byte counts, never base64, pixels or prompt text.
    Pixel hashes describe RGB row-major bytes at the recorded width/height.
    """
    if not isinstance(payload, dict):
        raise ImageTransportInvalid("image_transport_payload_must_be_an_object")
    setting = _settings(config)
    audit = dict(
        schema=SCHEMA,
        enabled=setting is not None,
        format="jpeg" if setting else "none",
        quality=setting["quality"] if setting else None,
        lossy=setting is not None,
        resized=False,
        cropped=False,
        annotated=False,
        source_evidence_modified=False,
        pixel_hash_basis="RGB uint8 row-major bytes; dimensions recorded separately",
        image_count=0,
        images=[],
    )
    if setting is None:
        return copy.deepcopy(payload), audit

    def walk(value, path):
        if isinstance(value, list):
            return [walk(item, (*path, index)) for index, item in enumerate(value)]
        if not isinstance(value, dict):
            return copy.deepcopy(value)
        if value.get("type") != "image_url":
            return {key: walk(item, (*path, key)) for key, item in value.items()}
        if len(audit["images"]) >= MAX_IMAGES:
            raise ImageTransportInvalid("image_count_limit")
        descriptor = value.get("image_url")
        url = descriptor.get("url") if isinstance(descriptor, dict) else descriptor
        mime, raw, rgb = _decode(url)
        source_pixels = rgb.tobytes()
        buffer = io.BytesIO()
        rgb.save(
            buffer,
            format="JPEG",
            quality=setting["quality"],
            subsampling=0,
            optimize=True,
        )
        transmitted = buffer.getvalue()
        with Image.open(io.BytesIO(transmitted)) as pixels:
            pixels.load()
            decoded = pixels.convert("RGB")
            transmitted_pixels = decoded.tobytes()
            transmitted_dimensions = list(decoded.size)
        if transmitted_dimensions != list(rgb.size):
            raise ImageTransportInvalid("image_encoder_changed_dimensions")
        encoded_url = "data:image/jpeg;base64," + base64.b64encode(transmitted).decode(
            "ascii"
        )
        row = dict(
            index=len(audit["images"]),
            payload_path=list(path),
            source_mime=mime,
            source_dimensions=list(rgb.size),
            source_encoded_bytes=len(raw),
            source_encoded_sha256=_sha(raw),
            source_data_url_bytes=len(url.encode("ascii")),
            source_data_url_sha256=_sha(url.encode("ascii")),
            source_pixel_sha256=_sha(source_pixels),
            transmitted_mime="image/jpeg",
            transmitted_dimensions=transmitted_dimensions,
            transmitted_encoded_bytes=len(transmitted),
            transmitted_encoded_sha256=_sha(transmitted),
            transmitted_data_url_bytes=len(encoded_url),
            transmitted_data_url_sha256=_sha(encoded_url.encode("ascii")),
            transmitted_decoded_pixel_sha256=_sha(transmitted_pixels),
            quality=setting["quality"],
            subsampling=0,
            optimize=True,
            lossy=True,
        )
        audit["images"].append(row)
        result = copy.deepcopy(value)
        if isinstance(descriptor, dict):
            result["image_url"]["url"] = encoded_url
        else:
            result["image_url"] = encoded_url
        return result

    result = walk(payload, ())
    audit["image_count"] = len(audit["images"])
    audit["source_encoded_bytes"] = sum(
        row["source_encoded_bytes"] for row in audit["images"]
    )
    audit["transmitted_encoded_bytes"] = sum(
        row["transmitted_encoded_bytes"] for row in audit["images"]
    )
    audit["source_data_url_bytes"] = sum(
        row["source_data_url_bytes"] for row in audit["images"]
    )
    audit["transmitted_data_url_bytes"] = sum(
        row["transmitted_data_url_bytes"] for row in audit["images"]
    )
    return result, audit
