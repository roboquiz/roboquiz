#!/usr/bin/env python3
"""Zero-dependency repository hygiene gate for open-source releases."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys

FORBIDDEN_PATHS = re.compile(
    r"(/mnt/(?:gyc|public_ckp|world_foundational|gyc_ckp)[A-Za-z0-9_./-]*"
    r"|/bh/[A-Za-z0-9_./-]*"
    r"|/media/(?:damoxing|datasets)[A-Za-z0-9_./-]*"
    r"|/datasets/UniEmbodied-Bench[A-Za-z0-9_./-]*"
    r"|/home/(?:agilex|nvidia|gyc|weimin|wjx|zbh|ubuntu)/[A-Za-z0-9_./-]*"
    r"|/Users/[A-Za-z0-9_./-]*)"
)

FORBIDDEN_NET = re.compile(
    r"(?:\bxiaobao\b"
    r"|\b10\.(?:40|135)\.\d{1,3}\.\d{1,3}\b"
    r"|\b10\.11\.111\.\d{1,3}\b"
    r"|\b192\.168\.(?:32\.28|48\.6|41\.2)\b"
    r"|\b172\.17\.137\.68\b)",
    re.I,
)

PUBLIC_CITATION_BYLINE = re.compile(r"(^\s*author\s*=\s*\{(?:[^{}]*? and )?)Xiaobao Wei(?= and\b)")

FORBIDDEN_SECRETS = re.compile(
    r"\b(?:hf_[A-Za-z0-9]{20,}|ms-[0-9a-f]{8}-[0-9a-f-]{12,}|sk-(?:proj-)?[A-Za-z0-9_-]{20,}"
    r"|gh[pousr]_[A-Za-z0-9]{25,}|github_pat_[A-Za-z0-9_]{40,}|AKIA[A-Z0-9]{16})\b"
)
PRIVATE_ENDPOINT = re.compile(
    r"(?:https?|wss?)://(10(?:\.\d{1,3}){3}|172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2}"
    r"|192\.168(?:\.\d{1,3}){2})(?=[:/\s\"']|$)",
    re.I,
)
INTERNAL_ARTIFACT = re.compile(
    r"\bjob-(?=[a-z0-9]*[0-9])[a-z0-9]{10,}\b|原服务器|聊天记录|交接包|recovered_from_local_session"
)
TEST_TOKEN = "sk-generatedSensitiveToken1234"

FORBIDDEN_GPU_LOCK = re.compile(
    r"assert\s+['\"](?:A800|H800|A100|V100)['\"]\s+in\s+torch\.cuda\.get_device_name"
)

FORBIDDEN_PRIVATE_REPOS = re.compile(r"github\.com/CSCSX/", re.I)

MD_LINK = re.compile(r"\]\(([^)#\s]+)(?:#[^)]*)?\)")


def release_files(repo_root: Path) -> list[Path]:
    out = subprocess.check_output([
        "git", "-C", str(repo_root), "ls-files", "--cached", "--others", "--exclude-standard", "-z",
    ])
    return [repo_root / os.fsdecode(name) for name in sorted(set(out.split(b"\0")) - {b""})]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-file-mb",
        type=float,
        default=10.0,
        help="Flag release files larger than this MiB threshold.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    files = release_files(repo_root)
    violations: list[str] = []
    max_bytes = int(args.max_file_mb * 1024 * 1024)

    for path in files:
        rel = path.relative_to(repo_root).as_posix()
        if path.is_symlink():
            if not path.exists() or not path.resolve().is_relative_to(repo_root):
                violations.append(f"[INVALID_RELEASE_SYMLINK] {rel}")
            continue
        if not path.is_file():
            continue
        size = path.stat().st_size
        if size > max_bytes:
            violations.append(f"[SIZE>{args.max_file_mb}MiB] {rel}: {size / (1024 * 1024):.2f} MiB")

        if rel == "scripts/check_repo_hygiene.py":
            continue

        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        for lineno, line in enumerate(text.splitlines(), 1):
            if FORBIDDEN_PATHS.search(line):
                violations.append(f"[INTERNAL_PATH] {rel}:{lineno}")
            # The report byline is distinct from the internal account handle.
            network_text = (
                PUBLIC_CITATION_BYLINE.sub(r"\1", line)
                if rel in {"README.md", "CITATION.bib"}
                else line
            )
            if FORBIDDEN_NET.search(network_text):
                violations.append(f"[INTERNAL_NET] {rel}:{lineno}")
            if any(
                match[1] != "192.168.0.10" or not (path.name.startswith("test_") and "tests" in path.parts)
                for match in PRIVATE_ENDPOINT.finditer(line)
            ):
                violations.append(f"[PRIVATE_ENDPOINT] {rel}:{lineno}")
            if INTERNAL_ARTIFACT.search(line):
                violations.append(f"[INTERNAL_ARTIFACT] {rel}:{lineno}")
            token_text = line.replace(TEST_TOKEN, "") if path.name.startswith("test_") else line
            if FORBIDDEN_SECRETS.search(token_text):
                violations.append(f"[SECRET_TOKEN] {rel}:{lineno}: redacted")
            if FORBIDDEN_GPU_LOCK.search(line):
                violations.append(f"[GPU_LOCK] {rel}:{lineno}: {line.strip()[:120]}")
            if FORBIDDEN_PRIVATE_REPOS.search(line):
                violations.append(f"[PRIVATE_REPO] {rel}:{lineno}")

        if rel.endswith(".md"):
            for m in MD_LINK.finditer(text):
                target = m.group(1)
                if "://" in target or target.startswith(("mailto:", "<", "$")):
                    continue
                resolved = (path.parent / target).resolve()
                if not resolved.exists():
                    violations.append(f"[BROKEN_MD_LINK] {rel}: {target}")

    if violations:
        print(f"REPO_HYGIENE_FAIL ({len(violations)} issues):", file=sys.stderr)
        for v in violations[:80]:
            print(f"  {v}", file=sys.stderr)
        if len(violations) > 80:
            print(f"  ... +{len(violations) - 80} more", file=sys.stderr)
        return 1

    print(f"REPO_HYGIENE_PASS (checked {len(files)} release files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
