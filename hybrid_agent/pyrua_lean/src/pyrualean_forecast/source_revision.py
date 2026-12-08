"""Read commit provenance from a source archive or a Git checkout."""

from pathlib import Path
import re
import subprocess


def source_revision(source=None):
    package = Path(__file__).resolve().parent
    root = Path(source) if source is not None else package.parents[1]
    stamp = (root / "src" / package.name / "SOURCE_REVISION") if source is not None else package / "SOURCE_REVISION"
    if stamp.is_file():
        revision = stamp.read_text(encoding="ascii").strip()
        if re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", revision):
            return revision
    return subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True,
    ).strip()
