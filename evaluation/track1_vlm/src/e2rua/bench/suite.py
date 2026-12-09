"""The evaluation suite: the 600 cases every model runs (configs/suite/roboquiz600.json).

The cases are the shared RoboQuiz evaluation episodes, the same scenes as Tracks 2-4
(``$ROBOQUIZ_DATA_ROOT/simulation/dataset/evaluation24_sdk_ee20_25hz_episode_mp4_instruction_20261029_v3``):

  ID   24 tasks x 5 (ID1-ID5,   layouts 0-4)     120
  V    24 tasks x 5 (V1-V5,     layouts 10-14)   120
  S    24 tasks x 5 (S1-S5,     layouts 20-24)   120
  B    24 tasks x 5 (B1-B5,     layouts 30-34)   120
  REC  24 tasks x 5 (REC1-REC5, layouts 40-44)   120

Every row names its scene release and case_id in the scene manifests (contracts/scenes of the data root). The
instruction of each case is the evaluation set's revised instruction. Cases that cannot run are listed in the
suite's ``exclusions`` with their reason and are neither scored nor counted as missing.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path

from .paths import SCENES, SUITE_DIR, read_json, write_json

NAME = "roboquiz600"
SETTINGS = ("ID", "V", "S", "B", "REC")
RELEASE = {"ID": "unibench-id24-v1", "V": "unibench-ood24-v1", "S": "unibench-ood24-v1", "B": "unibench-ood24-v1",
           "REC": "unibench-rec24-v1"}
OOD_FAMILY = {"V": "visual", "S": "semantic", "B": "behavior"}
PHASE = {"ID": "id", "V": "ood", "S": "ood", "B": "ood", "REC": "rec"}
LAYOUT_BASE = {"ID": 0, "V": 10, "S": 20, "B": 30, "REC": 40}
EXPECTED = {"ID": 120, "V": 120, "S": 120, "B": 120, "REC": 120}


def path(name=NAME) -> Path:
    return SUITE_DIR / f"{name}.json"


def sha256(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def slot_of(setting, layout_id, case_id=None) -> str:
    if setting == "REC" and case_id:
        return case_id.rsplit("/", 1)[1]
    return f"{setting}{int(layout_id) - LAYOUT_BASE[setting] + 1}"


def setting_of(case) -> str:
    """ID / V / S / B / REC of a scene-manifest case."""
    release = case["case_id"].split("/", 1)[0]
    if release == RELEASE["ID"]:
        return "ID"
    if release == RELEASE["REC"]:
        return "REC"
    return {family: setting for setting, family in OOD_FAMILY.items()}[case["ood24"]["family"]]


def _manifest_cases(release):
    return {c["case_id"]: c for c in read_json(SCENES[release])["cases"]}


def build(manifests=None, name=NAME, exclusions=None) -> dict:
    """Suite of every case of the three scene manifests (``{release: manifest}``; default: the data root's)."""
    manifests = manifests or {r: read_json(SCENES[r]) for r in sorted(set(RELEASE.values()))}
    bundles = {(m.get("evaluation_bundle"), m.get("evaluation_index_sha256")) for m in manifests.values()}
    if len(bundles) != 1:
        raise ValueError(f"scene manifests come from different evaluation sets: {sorted(map(str, bundles))}")
    bundle, index_sha = bundles.pop()
    rows = []
    for release, manifest in sorted(manifests.items()):
        for case in manifest["cases"]:
            setting = setting_of(case)
            if RELEASE[setting] != release:
                raise ValueError(f"case in the wrong scene release: {case['case_id']}")
            rows.append(dict(setting=setting, task=case["task_name"],
                             slot=slot_of(setting, case["layout_id"], case["case_id"]),
                             layout_id=case["layout_id"], case_id=case["case_id"], release=release,
                             fallback_layouts=[]))
    counts = Counter(r["setting"] for r in rows)
    if dict(counts) != EXPECTED:
        raise ValueError(f"suite counts {dict(counts)} != {EXPECTED}")
    excluded = sorted((exclusions or {}).items())
    unknown = [case_id for case_id, _ in excluded if case_id not in {r["case_id"] for r in rows}]
    if unknown:
        raise ValueError(f"exclusions outside the suite: {unknown}")
    return dict(schema="unibench.suite.v1", name=name, total=len(rows), counts={s: counts[s] for s in SETTINGS},
                evaluation_bundle=bundle, evaluation_index_sha256=index_sha,
                scenes={r: f"contracts/scenes/{r}.json" for r in sorted(set(RELEASE.values()))},
                budgets=dict(max_model_turns=200, max_wall_seconds=14400),
                note="Per-case budgets: 200 model requests, 4 h wall time (quota waits excluded), native control "
                     "limits of each task.",
                exclusions=[dict(case_id=case_id, reason=reason) for case_id, reason in excluded],
                cases=sorted(rows, key=lambda r: (SETTINGS.index(r["setting"]), r["task"], r["layout_id"])))


def load(name=NAME, verify=False) -> dict:
    """The suite (case list and budgets; no data package needed). ``verify`` also checks its scene manifests."""
    suite = read_json(path(name))
    if suite is None:
        raise FileNotFoundError(path(name))
    if verify:
        verify_scenes(suite)
    # excluded cases (reason in ``exclusions``) are neither run, scored nor counted as missing
    excluded = {row["case_id"] for row in suite.get("exclusions") or []}
    if excluded:
        suite = dict(suite, cases=[c for c in suite["cases"] if c["case_id"] not in excluded])
    return suite


def verify_scenes(suite) -> None:
    """Every scene manifest of the suite is in the data package and matches its MANIFEST.json."""
    from agentbench.datapaths import pinned_file, require, resolve

    for release, relative in suite["scenes"].items():
        manifest = require(resolve(relative))
        if manifest != SCENES[release] or not pinned_file(manifest):
            raise ValueError(f"scene manifest differs from the data package's MANIFEST.json: {manifest}")


def save(suite, name=NAME):
    write_json(path(name), suite)
