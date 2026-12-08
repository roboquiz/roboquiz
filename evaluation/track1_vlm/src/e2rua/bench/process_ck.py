"""C2/C3 of the ten own tasks at the subtask-completion checkpoint (``e2rua.process-vqa.checkpoint-v1``).

The e²RUA protocol (``e2rua.process-vqa.v1``) branches the model's byte-exact retained conversation at the first
request after a milestone. The 2026-11-08 deletion removed those archives for most DeepSeek/GLM/GPT-Sol episodes,
so (user decision 2026-11-09) every model is asked at the same checkpoint with a rebuilt context instead:

* the checkpoint is unchanged: the first request after the milestone, i.e. the end of the action chunk that
  completed the subtask (``cutoff_tick``); milestones, options and the legal C3 sets are the frozen e²RUA ones;
* context = the task instruction + every robot command the model itself issued before that request (its own tool
  calls, from the episode's retained model responses) + the three camera views at the cutoff, cut from the
  episode's sensor video (frame index = native step);
* read-only, no tools, first answer only; unreached milestones score 0 as before.

Episodes recorded from now on keep their archives and use the full-context protocol.
    STORE/process/checkpoint-v1/<model>/<setting>/<task>/<slot>/{episode.json, questions.json, images/, private/}
"""

from __future__ import annotations

import glob
import json
import os
import subprocess
import tempfile
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from . import catalog, store
from .paths import STORE, paper_input, read_json

ROOT = STORE / "process" / "checkpoint-v1"
# frozen checkpoint builds of the paper episodes (paper models only); new episodes are built from their own records
SOURCE_BUILD = paper_input("process_build_root")
SETTINGS = ("ID",)
VERSION = "e2rua.process-vqa.checkpoint-v1"
VIEWS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
SYSTEM = ("You are the controller of a dual-arm robot in a past episode of this task. You will see the task "
          "instruction, every robot command you issued in that episode up to a checkpoint, and the three camera "
          "views captured at the checkpoint (right after your last action chunk finished). Answer one read-only "
          "question about the episode. Do not call tools. Return only one JSON object following the answer schema.")
C2_TEXT = ("Using your commands so far and the current camera views at this checkpoint, which of these subtasks have "
           "been completed so far in this episode? Select every completed one by id, or answer [] if none is completed.")
C3_TEXT = ("Using your commands so far and the current camera views at this checkpoint, choose one high-level action "
           "that is valid to do next. Several may be valid; return exactly one action id.")


def _dump(path, value, private=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700 if private else 0o755)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1) + "\n")
    os.replace(tmp, path)
    if private:
        path.chmod(0o600)


def _source_index():
    """realpath(attempt) -> frozen 11-02 episode directory."""
    out = {}
    for e in (SOURCE_BUILD.glob("*/*/*/episode.json") if SOURCE_BUILD else []):
        out[os.path.realpath(read_json(e)["attempt"])] = e.parent
    return out


def own_commands(attempt, before_call):
    """The model's own tool calls (name + arguments) in model calls < before_call, from retained responses."""
    rows = []
    for f in sorted(glob.glob(f"{attempt}/controller/minimax_workspace/model_*_response.json")):
        index = int(Path(f).name.split("_")[1])
        if index >= before_call:
            continue
        msg = (((read_json(f) or {}).get("response") or {}).get("choices") or [{}])[0].get("message") or {}
        for call in msg.get("tool_calls") or []:
            fn = call.get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except ValueError:
                args = {"unparsed": (fn.get("arguments") or "")[:400]}
            if isinstance(args, dict):
                args.pop("observation_path", None)
                args.pop("request_id", None)
                if isinstance(args.get("response"), dict):
                    args["response"].pop("request_id", None)
            rows.append(dict(call=index, tool=fn.get("name"), arguments=args))
    return rows


def frame_views(video, tick, out_dir):
    """Split frame ``tick`` of the 1920x360 sensor video into the three 640x360 views (JPEG q90)."""
    from PIL import Image
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        png = Path(tmp) / "f.png"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-vf", f"select=eq(n\\,{int(tick)})",
                        "-vframes", "1", str(png)], check=True)
        img = Image.open(png).convert("RGB")
    w, h = img.size
    paths = []
    for i, view in enumerate(VIEWS):
        p = out_dir / f"{view}.jpg"
        img.crop((i * w // 3, 0, (i + 1) * w // 3, h)).save(p, quality=90)
        paths.append(p)
    return paths


def build(models, settings=SETTINGS):
    from agentbench.e2rua import process, progress
    source = _source_index()
    summary = Counter()
    failures = []
    for slug in models:
        rows = [r for r in store.load_index() if r["model"] == slug and r["setting"] in settings
                and r["task"] in progress.TASKS and r.get("attempt")]
        for r in rows:
            d = ROOT / slug / r["setting"] / r["task"] / r["slot"]
            if (d / "questions.json").is_file():
                summary["kept"] += 1
                continue
            attempt = os.path.realpath(r["attempt"])
            try:
                if attempt in source:
                    episode = read_json(source[attempt] / "episode.json")
                    private = read_json(source[attempt] / "private/references.json")["items"]
                    origin = str(source[attempt])
                else:
                    episode, private = process.build_episode(r["case_id"], r["task"], attempt)
                    origin = "built"
                instruction = (read_json(Path(attempt) / "result.json") or {}).get("instruction", {}).get("model_facing")
                video = Path(attempt) / "sim/sensors.mp4"
                questions = []
                for q in episode["questions"]:
                    sid, tick = q["snapshot_id"], q["cutoff_tick"]
                    img_dir = d / "images" / sid
                    if not (img_dir / "cam_head.jpg").is_file():
                        if not video.is_file():
                            raise FileNotFoundError("sensor video missing")
                        frame_views(video, tick, img_dir)
                    questions.append(dict(q, question=C2_TEXT if q["type"] == "C2" else C3_TEXT, protocol=VERSION,
                                          instruction=instruction, commands=own_commands(attempt, int(sid)),
                                          images=[f"images/{sid}/{v}.jpg" for v in VIEWS]))
            except Exception as error:
                failures.append(dict(model=slug, case_id=r["case_id"], error=f"{type(error).__name__}: {error}"))
                continue
            _dump(d / "episode.json", dict(episode, protocol=VERSION, source=origin, attempt=attempt, setting=r["setting"]))
            _dump(d / "private/references.json", {"version": VERSION, "items": private}, private=True)
            _dump(d / "questions.json", {"protocol": VERSION, "case_id": r["case_id"], "questions": questions})
            summary["built"] += 1
            summary["questions"] += len(questions)
    _dump(ROOT / "build-summary.json", dict(summary, failures=failures, utc=datetime.now(timezone.utc).isoformat()))
    return dict(summary, failures=failures)


def messages(q, directory):
    import base64
    text = (f"Task instruction: {q['instruction']}\n\nYour robot commands in this episode before the checkpoint "
            f"(in order, {len(q['commands'])} tool calls):\n"
            + "\n".join(json.dumps(c, ensure_ascii=False, separators=(",", ":")) for c in q["commands"])
            + f"\n\nCamera views at the checkpoint (native step {q['cutoff_tick']}):")
    content = [{"type": "text", "text": text}]
    for rel, view in zip(q["images"], VIEWS):
        data = (Path(directory) / rel).read_bytes()
        content += [{"type": "text", "text": "View: " + view},
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(data).decode()}}]
    from agentbench.e2rua.process import PREAMBLE
    question = {k: q[k] for k in ("question_id", "type", "question", "options", "answer_schema")}
    content.append({"type": "text", "text": PREAMBLE + json.dumps(question, ensure_ascii=False, sort_keys=True,
                                                                  separators=(",", ":"))})
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]


def _questions(slug):
    for f in sorted((ROOT / slug).glob("*/*/*/questions.json")):
        for q in read_json(f)["questions"]:
            yield f.parent, q


def ask(slug, workers=3):
    from agentbench.models import ModelUnavailable
    from agentbench.vqa.ask import parse_answer
    from .vqa3 import _client_factory
    profile, make = _client_factory(slug)
    todo = [(d, q) for d, q in _questions(slug) if not (d / "answers" / f"{q['snapshot_id']}-{q['type']}.json").exists()]
    local, lock, outage, done = threading.local(), threading.Lock(), threading.Event(), Counter()

    def one(job):
        d, q = job
        if outage.is_set():
            return
        if not hasattr(local, "client"):
            local.client = make()
        started = datetime.now(timezone.utc).isoformat()
        try:
            row = parse_answer(local.client.complete(messages(q, d)))
        except ModelUnavailable as error:
            outage.set()
            row = {"status": "infrastructure_missing", "reason": error.category}
        row.update(question_id=q["question_id"], model_profile=profile.name, started_utc=started, protocol=VERSION)
        path = d / "answers" / f"{q['snapshot_id']}-{q['type']}.json"
        if row["status"] == "infrastructure_missing":
            path = d / "answers" / "infrastructure" / f"{q['snapshot_id']}-{q['type']}.{datetime.now().timestamp():.0f}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(row, ensure_ascii=False, indent=1, default=str))
        with lock:
            done[row["status"]] += 1

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, todo))
    return dict(model=slug, asked=len(todo), results=dict(done), outage=outage.is_set())


def score(slug):
    """Per case: C2/C3 over its milestone slots (unreached = 0). Returns {(setting, task): {C2, C3}} and pending."""
    from agentbench.e2rua import process
    per_case, pending = {}, 0
    for ep in sorted((ROOT / slug).glob("*/*/*/episode.json")):
        d = ep.parent
        episode = read_json(ep)
        private = {i["question_id"]: i for i in read_json(d / "private/references.json")["items"]}
        public = {q["question_id"]: q for q in read_json(d / "questions.json")["questions"]}
        grades = []
        for qid, q in public.items():
            a = d / "answers" / f"{q['snapshot_id']}-{q['type']}.json"
            text = read_json(a).get("answer_text") if a.exists() else None
            if text is None and private[qid]["eligibility"]["status"] == "eligible":
                pending += 1
            g = process.grade(q, private[qid], text)
            grades.append(dict(g, slots=private[qid]["slots"]))
        per_case[(episode["setting"], episode["task"], d.name)] = process.episode_scores(episode["slots"], grades)
    cells = defaultdict(lambda: {"C2": [], "C3": []})
    for (setting, task, _), s in per_case.items():
        for k in ("C2", "C3"):
            if s[k] is not None:
                cells[(setting, task)][k].append(s[k])
    table = {k: {m: (sum(v) / len(v) if v else None) for m, v in d.items()} for k, d in cells.items()}
    out = ROOT / "scores" / f"{slug}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"|".join(k): v for k, v in table.items()} | {"_pending": pending}, indent=1))
    return table, pending
