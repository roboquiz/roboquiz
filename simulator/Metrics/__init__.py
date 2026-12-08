"""Compatibility package forwarding `Metrics.*` imports to `evaluation/track3_policy`."""

from pathlib import Path

_TARGET = Path(__file__).resolve().parents[2] / "evaluation" / "track3_policy"
if _TARGET.is_dir():
    __path__.append(str(_TARGET))
