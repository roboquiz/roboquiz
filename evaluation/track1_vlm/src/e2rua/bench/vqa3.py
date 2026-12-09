"""Initial VQA v3 (``e2rua-vqa-v3``, grader ``agentbench.closed-answer.v2``) as one shared bank for every model.

Initial VQA asks about the starting scene only, so every model answers the same frozen questions on the same
images: one canonical, intact attempt per suite case (ID/V/S/B) -- a model run, or for the RoboQuiz scenes the case's
zero-model qualification capture (``e2rua bench vqa3 build --from-qualification``) -- is built once with the e²RUA v3 builder
(``agentbench.e2rua.vqa.build_case``); its three public views are copied into the bank (sha256-checked), so the
bank never depends on episode evidence again.

    STORE/vqa/e2rua-vqa-v3/bank/<setting>/<task>/<slot>/{questions.json, images/, private/references.json}
    STORE/vqa/e2rua-vqa-v3/answers/<model>/<setting>/<task>/<slot>/<fingerprint>.json   first answers only
    STORE/vqa/e2rua-vqa-v3/scores/<model>.jsonl                                          one grade per instance

Asking follows the v1/v2 rule: only the first model answer counts and is never re-asked; a transport failure is
kept under ``infrastructure/`` and leaves the question pending; the first outage stops the run.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from . import catalog, store, suite as suite_mod
from .paths import STORE, read_json, write_json

ROOT = STORE / "vqa" / "e2rua-vqa-v3"


def bank_dir(root=ROOT) -> Path:
    """The frozen question bank: ``vqa/bank`` of the data package; another ``root`` holds a locally built bank."""
    if Path(root) == ROOT:
        from agentbench.datapaths import resolve

        return resolve("vqa/bank")
    return Path(root) / "bank"
ACTIONABLE = "unibench.vqa3-actionable.v1"
# Binary "the answer is usable for the grasp" thresholds (user 2026-11-09: a correct answer must let the robot
# complete the grasp). Calibrated on 973 real grasp attempts of the four models (scripts/grasp_calibration*.py,
# STORE/vqa/e2rua-vqa-v3/calibration): the object is lifted in 61% of grasps with the TCP inside its box, 19-20% at
# 0-1 cm outside and <=14% beyond (3% beyond 2 cm); by distance to the box center 63% at <=1 cm, 41% at 1-2 cm,
# 25% at 2-3 cm, <=15% beyond. So grasp/release points must lie inside the region and a 3D center within 2 cm.
# Head camera fx = 288 px at ~0.63 m to the table: 2 cm ~ 8 px. Gripper opening 8.8 cm: a 20x4 cm handle still
# fits at 10 deg yaw error, not at 15 deg.
THRESHOLDS = dict(mask_px=0.0, point_px=8.0, center_cm=2.0, region_cm=0.0, yaw_deg=10.0, size_abs_cm=1.0, size_rel=0.10)


def actionable(item, grade):
    """1/0 under THRESHOLDS from the error the e2rua grader recorded; None when not scored."""
    if grade.get("status") != "scored":
        return None
    if grade.get("format_compliant") is False:
        return 0.0
    target, T = item["reference"]["target"], THRESHOLDS
    if target == "masks":
        return float(grade["pixel_error"] <= T["mask_px"])
    if target == "pixel":
        return float(grade["pixel_error"] <= T["point_px"])
    if target == "points":
        return float(grade["error_cm"] <= T["center_cm"])
    if target in ("boxes", "box_above", "disk"):
        return float(grade["error_cm"] <= T["region_cm"] + 1e-6)
    if target == "angle":
        return float(grade["error_deg"] <= T["yaw_deg"])
    if target == "number":
        value = item["reference"]["value"]
        return float(grade["relative_error"] * value <= max(T["size_abs_cm"], T["size_rel"] * value))
    raise KeyError(target)
SETTINGS = ("ID", "V", "S", "B")
CANONICAL_ORDER = ("gpt-6-luna-xhigh", "deepseek-v4.1-flash-high", "glm-5.3-flash-high", "gpt-6.1-sol-xhigh")


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _dump(path, value, private=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700 if private else 0o755)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1, allow_nan=False) + "\n")
    os.replace(tmp, path)
    if private:
        path.chmod(0o600)


def case_dir(root, case) -> Path:
    return bank_dir(root) / case["setting"] / case["task"] / case["slot"]


def _canonical(index, case):
    """The first intact selected attempt of this case, in CANONICAL_ORDER (Luna's evidence is complete)."""
    rows = {r["model"]: r for r in index if r["case_id"] == case["case_id"] and r.get("attempt")}
    for slug in CANONICAL_ORDER:
        r = rows.get(slug)
        if r and r.get("used_layout", case["layout_id"]) == case["layout_id"] and (Path(r["attempt"]) / "public").is_dir():
            return slug, r["attempt"]
    return None, None


QUALIFICATION = "zero-model-qualification"


def qualification_attempts(roots):
    """case_id -> capture of the latest successful zero-model qualification attempt in the
    ``agentbench id24 qualification-batch`` outputs under ``roots`` (each output directory has a campaign.json)."""
    found = {}
    for root in roots:
        for campaign in sorted(Path(root).glob("**/campaign.json")):
            for row in read_json(campaign)["cases"]:
                if row["status"] in ("completed", "pending_vqa") and row.get("capture"):
                    found[row["case_id"]] = row["capture"]
    return found


def _attempt_label(attempt):
    """Where the scene came from, without the machine path: ``<task>/<slot or layout>/<attempt>``."""
    return "/".join(Path(attempt).parts[-3:])


def calibrated_items(case_id, attempt, oracles):
    """A qualification capture's initial items, recompiled by the automatic oracle with the data package's case
    calibration (the capture's own grading manifest predates those tables). ``oracles`` caches one per release."""
    from agentbench.datapaths import contract, contracts_dir
    from agentbench.id24.oracle import ID24SnapshotOracle
    from agentbench.id24.qualification import recompile_initial_items

    release = case_id.split("/", 1)[0]
    if release not in oracles:
        manifest = read_json(contracts_dir() / "scenes" / f"{release}.json")
        oracles[release] = (ID24SnapshotOracle(manifest, contract("id24.asset-geometry.v1.json"), automatic=True),
                            {c["case_id"]: c for c in manifest["cases"]})
    oracle, cases = oracles[release]
    _, items = recompile_initial_items(attempt, cases[case_id], oracle)
    if oracle.last_report["dispatch_ready"] is not True:
        raise ValueError("initial questions are not dispatch-ready with the package's case calibration")
    return items


def build(root=ROOT, index=None, attempts=None, items=calibrated_items):
    """Build every missing case of the bank. ``attempts`` (case_id -> attempt directory, e.g. from
    ``qualification_attempts``) takes each case's scene from that attempt instead of the canonical model run, with
    its initial items from ``items(case_id, attempt, cache)``."""
    from agentbench.e2rua import vqa

    suite = suite_mod.load()
    if attempts is None:
        index = index if index is not None else store.load_index()
    counts, failures, built_cases, oracles = defaultdict(Counter), [], 0, {}
    for case in suite["cases"]:
        if case["setting"] not in SETTINGS:
            continue
        d = case_dir(root, case)
        if (d / "questions.json").is_file():
            built_cases += 1
            continue           # frozen: never rebuilt silently
        if attempts is not None:
            attempt = attempts.get(case["case_id"])
            slug = QUALIFICATION if attempt else None
        else:
            slug, attempt = _canonical(index, case)
        if attempt is None:
            failures.append(dict(case_id=case["case_id"], error="no intact " + (
                "qualification" if attempts is not None else "canonical") + " attempt"))
            continue
        try:
            initial = items(case["case_id"], attempt, oracles) if attempts is not None else None
            built = vqa.build_case({"case_id": case["case_id"], "task_name": case["task"],
                                    "layout_id": case["layout_id"]}, attempt, initial)
        except Exception as error:      # listed, never dropped silently
            failures.append(dict(case_id=case["case_id"], source=slug, error=f"{type(error).__name__}: {error}"))
            continue
        d.mkdir(parents=True, exist_ok=True)
        images = {}
        for public, _ in built:
            for im in public["images"]:
                images[im["path"]] = im["sha256"]
        for rel, sha in images.items():
            src = Path(attempt) / "public" / rel
            dst = d / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            if _sha(dst) != sha:
                raise SystemExit(f"{src}: image does not match the question's sha256")
        record = {"bank_version": vqa.BANK_VERSION, "case_id": case["case_id"], "setting": case["setting"],
                  "canonical_model": slug, "attempt": _attempt_label(attempt), "questions": [p for p, _ in built]}
        _dump(d / "private/references.json", {"bank_version": vqa.BANK_VERSION, "case_id": case["case_id"],
                                              "items": [i for _, i in built]}, private=True)
        _dump(d / "questions.json", record)
        built_cases += 1
    # Include frozen cases when resuming a partial build.
    for _, record, _, item in instances(root):
        counts[f"{record['setting']}|{item['group']}"][item["eligibility"]["status"]] += 1
    summary = dict(bank_version="e2rua-vqa-v3", grader="agentbench.closed-answer.v2", cases=built_cases,
                   counts={k: dict(v) for k, v in sorted(counts.items())}, unbuildable=failures,
                   built_utc=datetime.now(timezone.utc).isoformat())
    _dump(bank_dir(root) / "build-summary.json", summary)
    return summary


def instances(root=ROOT):
    """(case directory, record, public question, private item) for every bank question."""
    for q in sorted((bank_dir(root)).glob("*/*/*/questions.json")):
        record = read_json(q)
        private = {i["instance_id"]: i for i in read_json(q.parent / "private/references.json")["items"]}
        for public in record["questions"]:
            yield q.parent, record, public, private[public["instance_id"]]


def _fp(public):
    from agentbench.storage import fingerprint
    return fingerprint(public["instance_id"])


def _answer_path(root, slug, directory, public):
    rel = directory.relative_to(bank_dir(root))
    return Path(root) / "answers" / slug / rel / f"{_fp(public)}.json"


def _client_factory(slug):
    from agentbench.config import api_key_for, load_model_profile
    from agentbench.models.client import make_client

    model = catalog.load(slug)
    profile_path = Path(tempfile.mkdtemp()) / "model.json"
    profile_path.write_text(json.dumps(catalog.engine_profile(model)))
    profile = load_model_profile(profile_path)
    key = api_key_for(profile, env=catalog.secret_env(model)) if profile.provider != "codex-app-server" else None
    return profile, (lambda: make_client(profile, key))


def ask(slug, workers=4, max_calls=None, root=ROOT, settings=SETTINGS):
    from agentbench.e2rua import vqa
    from agentbench.models import ModelUnavailable
    from agentbench.storage import fingerprint
    from agentbench.vqa.ask import parse_answer

    profile, make = _client_factory(slug)
    todo = []
    for directory, record, public, item in instances(root):
        if record["setting"] not in settings or item["eligibility"]["status"] != "eligible":
            continue
        path = _answer_path(root, slug, directory, public)
        if not path.exists():
            todo.append((directory, public, path))
    if max_calls is not None:
        todo = todo[:max_calls]
    local, lock, outage, done = threading.local(), threading.Lock(), threading.Event(), Counter()

    def one(job):
        directory, public, path = job
        if outage.is_set():
            return "not_asked"
        if not hasattr(local, "client"):
            local.client = make()
        started = datetime.now(timezone.utc).isoformat()
        try:
            row = parse_answer(local.client.complete(vqa.messages(public, directory)))
        except ModelUnavailable as error:
            outage.set()
            row = {"status": "infrastructure_missing", "reason": error.category, "attempts": error.attempts}
        row.update(instance_id=public["instance_id"], question_id=public["question_id"], model_profile=profile.name,
                   public_input_sha256=fingerprint(public), started_utc=started, bank_version=vqa.BANK_VERSION)
        target = path
        if row["status"] == "infrastructure_missing":
            archive = path.parent / "infrastructure"
            archive.mkdir(parents=True, exist_ok=True)
            target = archive / f"{path.stem}.{len(list(archive.glob(path.stem + '.*.json')))}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "x") as stream:
            json.dump(row, stream, ensure_ascii=False, indent=1, default=str)
        with lock:
            done[row["status"]] += 1
        return row["status"]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, todo))
    return dict(model=slug, asked=len(todo), results=dict(done), outage=outage.is_set())


def score(slug, root=ROOT):
    from agentbench.e2rua import vqa
    from agentbench.storage import fingerprint

    rows, summary = [], defaultdict(Counter)
    for directory, record, public, item in instances(root):
        path = _answer_path(root, slug, directory, public)
        answer = read_json(path) if path.exists() else None
        if answer is not None and answer.get("public_input_sha256") != fingerprint(public):
            raise SystemExit(f"{path} answered a different question version")
        g = vqa.grade(public, item, answer)
        g["score_actionable"] = actionable(item, g)
        g.update(model=slug, setting=record["setting"], case_id=record["case_id"], task=public["task_name"],
                 group=item["group"], dimension=item["dimension"], template=item["template"])
        rows.append(g)
        summary[f"{record['setting']}|{item['group']}"][g["status"]] += 1
    out = Path(root) / "scores" / f"{slug}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in rows))
    return {k: dict(v) for k, v in sorted(summary.items())}
