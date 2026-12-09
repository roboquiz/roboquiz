"""Immutable evidence files and a hash-linked episode journal."""

from __future__ import annotations

import functools
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def encoded(value) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
        + "\n"
    ).encode()


def fingerprint(value) -> str:
    return hashlib.sha256(encoded(value)).hexdigest()


def portable_fingerprint(value) -> str:
    """``fingerprint`` of ``value`` with this machine's data roots replaced by their names
    (``datapaths.portable``): equal on every machine that holds the same files."""
    from .datapaths import portable

    return fingerprint(portable(value))


def case_digest(case) -> str:
    """The case contract digest (``case_contract_sha256``): a portable fingerprint of the frozen case record.

    The record's ``source_documents`` (the episode's own JSON documents, copied verbatim) are hashed as they are: they
    name the recording host's paths, and rewriting those on a machine whose roots happen to equal them would give that
    machine other digests than everyone else's."""
    from .datapaths import portable

    if isinstance(case, dict) and "source_documents" in case:
        rest = {k: v for k, v in case.items() if k != "source_documents"}
        return fingerprint({"case": portable(rest), "source_documents": case["source_documents"]})
    return portable_fingerprint(case)


def manifest_digest(manifest) -> str:
    """Portable digest of a scene manifest: its cases by ``case_digest``, everything else by its portable form."""
    from .datapaths import portable

    rest = {k: v for k, v in manifest.items() if k != "cases"}
    return fingerprint({"manifest": portable(rest), "cases": [case_digest(c) for c in manifest.get("cases", [])]})


def table_digest(path) -> str:
    """Portable digest of a JSON table built on this machine (its content with the data roots named)."""
    stat = Path(path).stat()
    return _table_digest(str(Path(path).resolve()), stat.st_mtime_ns, stat.st_size, _prefix_key())


def _prefix_key():
    from .datapaths import portable_prefixes

    return portable_prefixes()


@functools.lru_cache(maxsize=32)
def _table_digest(path, _mtime, _size, _prefixes):
    return portable_fingerprint(read_json(path))


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path):
    return json.loads(Path(path).read_text())


def write_new(path: Path, value) -> str:
    """Publish only a completely written file; never overwrite evidence."""
    return write_bytes_new(path, encoded(value))


def write_bytes_new(path: Path, data: bytes) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.pending")
    try:
        with temporary.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)  # Atomic publication, including exclusive creation.
    finally:
        temporary.unlink(missing_ok=True)
    return hashlib.sha256(data).hexdigest()


class Journal:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rows = self.verify(self.path) if self.path.exists() else []

    @staticmethod
    def verify(path: Path) -> list[dict]:
        previous = "0" * 64
        rows = []
        for number, line in enumerate(Path(path).read_text().splitlines()):
            row = json.loads(line)
            body = {key: value for key, value in row.items() if key != "sha256"}
            if (
                row["index"] != number
                or row["previous_sha256"] != previous
                or fingerprint(body) != row["sha256"]
            ):
                raise ValueError("Episode journal integrity mismatch")
            previous = row["sha256"]
            rows.append(row)
        return rows

    def append(self, event: str, **metadata) -> dict:
        body = dict(
            index=len(self.rows),
            utc=utc(),
            event=event,
            previous_sha256=self.rows[-1]["sha256"] if self.rows else "0" * 64,
            metadata=metadata,
        )
        row = dict(body, sha256=fingerprint(body))
        with self.path.open("ab") as stream:
            stream.write(encoded(row))
            stream.flush()
            os.fsync(stream.fileno())
        self.rows.append(row)
        return row


def seal_directory(root: Path, name="EVIDENCE_MANIFEST.json") -> dict:
    rows = []
    for path in sorted(Path(root).rglob("*")):
        if path.is_symlink():
            raise ValueError("Evidence must contain actual files, not symlinks")
        if (
            path.is_file()
            and path != Path(root) / name
            and not path.name.endswith(".pending")
        ):
            rows.append(
                dict(
                    path=str(path.relative_to(root)),
                    sha256=file_sha(path),
                    bytes=path.stat().st_size,
                )
            )
    manifest = dict(schema="agentbench.evidence.v1", sealed_utc=utc(), files=rows)
    write_new(Path(root) / name, manifest)
    return manifest


def verify_directory(root: Path, name="EVIDENCE_MANIFEST.json") -> dict:
    manifest = read_json(Path(root) / name)
    if any(path.is_symlink() for path in Path(root).rglob("*")):
        raise ValueError("Evidence contains a symlink")
    declared = {row["path"] for row in manifest["files"]}
    actual = {
        str(p.relative_to(root))
        for p in Path(root).rglob("*")
        if p.is_file() and p != Path(root) / name
    }
    if declared != actual or len(declared) != len(manifest["files"]):
        raise ValueError("Evidence file inventory changed")
    for row in manifest["files"]:
        path = (Path(root) / row["path"]).resolve(strict=True)
        if (
            not path.is_relative_to(Path(root).resolve())
            or file_sha(path) != row["sha256"]
        ):
            raise ValueError("Evidence checksum mismatch")
    return manifest
