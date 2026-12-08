"""Carry oversized official DeepSeek image history by byte-identical Files API references."""

import base64
from collections import Counter
import fcntl
import hashlib
import json
from pathlib import Path
import time
import urllib.error
import urllib.request
import uuid

from .common import file_ref, read, require, write

INLINE_LIMIT = 48 * 1024 * 1024
TARGET_SIZE = 47 * 1024 * 1024
FILES_ENDPOINT = "https://api.deepseek.com/files"
TTL_SECONDS = 86400


def upload_image(opener, headers, data, sha):
    boundary = uuid.uuid4().hex
    fields = {
        "purpose": "user_data",
        "expires_after[anchor]": "created_at",
        "expires_after[seconds]": str(TTL_SECONDS),
    }
    chunks = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
        for name, value in fields.items()
    ]
    chunks += [
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{sha}.png"\r\n'
        'Content-Type: image/png\r\n\r\n'.encode(),
        data,
        f"\r\n--{boundary}--\r\n".encode(),
    ]
    upload_headers = {
        "Content-Type": "multipart/form-data; boundary=" + boundary,
        "Authorization": headers["Authorization"],
    }
    req = urllib.request.Request(FILES_ENDPOINT, b"".join(chunks), upload_headers)
    try:
        with opener.open(req, timeout=75) as response:
            result = json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"Official Files API upload failed with HTTP {error.code}") from error
    require(
        result.get("object") == "file" and result.get("purpose") == "user_data"
        and result.get("bytes") == len(data) and str(result.get("id", "")).startswith("file-api-")
        and result.get("filename") == f"{sha}.png"
        and isinstance(result.get("expires_at"), int) and result["expires_at"] > time.time(),
        "Official Files API returned inconsistent image metadata",
    )
    return result


def file_for_image(cache, opener, headers, url):
    prefix, encoded = url.split(",", 1)
    require(prefix == "data:image/png;base64", "Expected archived PNG")
    data = base64.b64decode(encoded, validate=True)
    sha = hashlib.sha256(data).hexdigest()
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / f"{sha}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for path in sorted(cache.glob(f"{sha}.*.json"), reverse=True):
            record = read(path)
            if record["file"]["expires_at"] > time.time() + 1800:
                require(record["sha256"] == sha and record["file"]["bytes"] == len(data),
                        "Cached upload does not match archived PNG")
                return record["file"]["id"], file_ref(path)
        result = upload_image(opener, headers, data, sha)
        path = cache / f"{sha}.{time.time_ns()}.json"
        write(path, {"sha256": sha, "file": result})
        return result["id"], file_ref(path)


def prepare_request(req, opener, cache, audit_path):
    body = json.loads(req.data)
    positions = {}
    for mi, message in enumerate(body["messages"]):
        content = message.get("content")
        if message["role"] == "user" and isinstance(content, list):
            for pi, part in enumerate(content):
                if part.get("type") == "image_url" and set(part["image_url"]) == {"url"}:
                    positions[mi, pi] = part["image_url"]["url"]
    counts = Counter(positions.values())
    ranked = sorted(counts, key=lambda url: -counts[url] * len(url))
    replacements = {}
    remaining_size = len(req.data)
    for url in ranked:
        if remaining_size <= TARGET_SIZE:
            break
        fid, proof = file_for_image(cache, opener, req.headers, url)
        replacements[url] = ({"type": "file", "file_id": fid}, proof)
        remaining_size -= counts[url] * (len(url) - len(fid))
    bindings = []
    for (mi, pi), url in positions.items():
        if url in replacements:
            part, proof = replacements[url]
            body["messages"][mi]["content"][pi] = part
            bindings.append(dict(message_index=mi, part_index=pi, uploaded_image=proof))
    transmitted = json.dumps(body, ensure_ascii=False).encode()
    require(len(transmitted) <= INLINE_LIMIT and bool(bindings), "Official inline body remains oversized")
    write(audit_path, dict(
        original_body_sha256=hashlib.sha256(req.data).hexdigest(), original_body_bytes=len(req.data),
        transmitted_body_sha256=hashlib.sha256(transmitted).hexdigest(), transmitted_body_bytes=len(transmitted),
        substitutions=bindings, endpoint=req.full_url,
    ))
    return urllib.request.Request(req.full_url, transmitted, req.headers, method=req.get_method())
