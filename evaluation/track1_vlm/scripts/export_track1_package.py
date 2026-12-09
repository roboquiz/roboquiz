#!/usr/bin/env python3
"""(Maintainers) Copy a working Track 1 data root's ``track1/`` into the package that is uploaded to the Hub.

    python scripts/export_track1_package.py <data root>/track1 <output>/track1 [--bank <vqa3 build --output>/bank]

A working package also holds what ``build_roboquiz600.py`` writes for its own machine (``contracts/scenes/`` and the
``*.asset-geometry.v1.json`` tables, which name local paths). Users build those themselves, so they are left out.
``--bank`` adds the VQA bank as ``vqa/bank/``. ``MANIFEST.json`` is rewritten for the exported files.

The export rejects machine-specific absolute paths, remote login addresses and private network
addresses in both text and binary files.
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data_manifest  # noqa: E402

BUILT = ("contracts/scenes/",)
BUILT_NAMES = re.compile(r"^contracts/[^/]+\.asset-geometry\.v1\.json$|(^|/)[^/]*\.unpinned\.json$")
# path-shaped, so compressed image bytes do not match by chance
PRIVATE = re.compile(rb"/(?:mnt|bh|Users|home|root)/[A-Za-z0-9_.-]{2,}/|root\x40[A-Za-z0-9]|10\.40\.\d{1,3}\.\d{1,3}")


def shipped(relative: str) -> bool:
    return (relative != "MANIFEST.json" and not relative.startswith(BUILT) and not BUILT_NAMES.search(relative)
            and "/__pycache__/" not in relative)


def copy_tree(source: Path, destination: Path, prefix: str = "") -> list[str]:
    copied = []
    for path in sorted(source.rglob("*")):
        if not path.is_file():
            continue
        relative = prefix + path.relative_to(source).as_posix()
        if not shipped(relative):
            continue
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        copied.append(relative)
    return copied


def private_hits(root: Path) -> list[str]:
    hits = []
    for path in sorted(root.rglob("*")):
        if path.is_file():
            with open(path, "rb") as handle:
                tail = b""
                for block in iter(lambda: handle.read(1 << 22), b""):
                    if PRIVATE.search(tail + block):
                        hits.append(path.relative_to(root).as_posix())
                        break
                    tail = block[-64:]
    return hits


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="the working data root's track1/ directory")
    parser.add_argument("output", type=Path, help="new directory for the exported track1/")
    parser.add_argument("--bank", type=Path, help="a vqa3 bank directory (e2rua bench vqa3 build --output DIR/bank)")
    args = parser.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"{args.output} exists; export into a new directory")
    files = copy_tree(args.source, args.output)
    if args.bank:
        if any(f.startswith("vqa/bank/") for f in files):
            raise SystemExit(f"{args.source} already has vqa/bank/; pass no --bank or remove it")
        files += copy_tree(args.bank, args.output, "vqa/bank/")
    hits = private_hits(args.output)
    if hits:
        shutil.rmtree(args.output)
        raise SystemExit(f"{len(hits)} files name a host path or address, e.g. {hits[:5]}; nothing exported")
    data_manifest.write(args.output)
    print(f"exported {len(files)} files to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
