"""Write or check MANIFEST.json of an e2RUA data package.

    python scripts/data_manifest.py DATA_ROOT            # (re)write DATA_ROOT/MANIFEST.json
    python scripts/data_manifest.py DATA_ROOT --check    # verify every listed file (size and sha256)

The manifest maps every file under the data root (relative POSIX path) to its sha256 and size. The engine checks its
tables against it, so a package is rebuilt by changing files and rewriting the manifest; no code change is needed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

SCHEMA = "e2rua.data-manifest.v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def files(root: Path):
    for directory, dirs, names in os.walk(root, followlinks=True):
        dirs.sort()
        for name in sorted(names):
            path = Path(directory) / name
            relative = path.relative_to(root).as_posix()
            if relative != "MANIFEST.json":
                yield relative, path


def write(root: Path) -> dict:
    entries = {relative: {"sha256": sha256(path), "bytes": path.stat().st_size} for relative, path in files(root)}
    value = {"schema": SCHEMA, "files": entries}
    (root / "MANIFEST.json").write_text(json.dumps(value, indent=1, sort_keys=True) + "\n")
    return value


def check(root: Path) -> list[str]:
    value = json.loads((root / "MANIFEST.json").read_text())
    bad = []
    for relative, entry in value["files"].items():
        path = root / relative
        if not path.is_file() or path.stat().st_size != entry["bytes"] or sha256(path) != entry["sha256"]:
            bad.append(relative)
    return bad


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    root = args.root.expanduser().resolve()
    if args.check:
        bad = check(root)
        print(f"{len(bad)} files missing or changed" + (f"; first: {bad[0]}" if bad else ""))
        return 1 if bad else 0
    value = write(root)
    print(f"wrote {root / 'MANIFEST.json'} ({len(value['files'])} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
