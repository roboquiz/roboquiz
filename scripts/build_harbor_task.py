#!/usr/bin/env python3
"""Build a standalone Harbor policy-contract task from a fixed public file list."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "sandbox/harbor/policy-contract"
TASK_FILES = (
    "task.toml",
    "instruction.md",
    "environment/Dockerfile",
    "environment/requirements.txt",
    "tests/test.sh",
    "tests/grade.py",
    "solution/solve.sh",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/harbor/roboquiz-policy-contract")
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    files = [(TEMPLATE / name, name) for name in TASK_FILES] + [
        (ROOT / "evaluation/track4_real/verify_server_contract.py", "tests/verify_server_contract.py"),
        (ROOT / "LICENSE", "LICENSE"),
    ]
    for source, _ in files:
        if source.is_symlink() or not source.is_file():
            parser.error(f"Expected a regular source file: {source.relative_to(ROOT)}")
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"Output already exists: {output}. Choose a new --output directory.")
    for source, name in files:
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    print(output)


if __name__ == "__main__":
    main()
