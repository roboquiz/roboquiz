"""The data package as seen by the tests (see agentbench.datapaths)."""
from agentbench import datapaths
from agentbench.storage import read_json

HAVE_DATA = datapaths.contract("scenes/unibench-id24-v1.json").is_file()
# The e2RUA paper release's package (per-case runtime locks and source capsules, the eval24 v3 rewording tables).
# The RoboQuiz Track 1 package runs every case on RoboQuiz's simulator instead and has none of them.
LEGACY_DATA = HAVE_DATA and datapaths.contract("id24.execution-locks.v1.json").is_file()


def scene_cases(release="unibench-id24-v1"):
    """Cases of a scene manifest of the data package; [] without one (tests that need them are skipped)."""
    path = datapaths.contract(f"scenes/{release}.json")
    return read_json(path)["cases"] if path.is_file() else []


def case_inputs_present():
    """True when the case inputs the scene manifest names are installed (the readiness check can pass)."""
    from pathlib import Path

    cases = scene_cases()
    return bool(cases) and Path(cases[0]["payload_directory"]).is_dir()


def write_manifest(root):
    """Create a test data root for readers of the paper package."""
    import hashlib
    import json
    from pathlib import Path

    root = Path(root)
    files = {p.relative_to(root).as_posix(): {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                                              "bytes": p.stat().st_size}
             for p in sorted(root.rglob("*")) if p.is_file() and p.name != "MANIFEST.json"}
    (root / "MANIFEST.json").write_text(json.dumps({"schema": "e2rua.data-manifest.v1", "files": files}))
