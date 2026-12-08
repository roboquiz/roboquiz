"""Compatibility package exposing hybrid_agent/decision_replay as pyrualean_full.decision_replay."""
from pathlib import Path

_TARGET = Path(__file__).resolve().parents[3] / "decision_replay"
if _TARGET.is_dir():
    __path__ = [str(_TARGET)]
