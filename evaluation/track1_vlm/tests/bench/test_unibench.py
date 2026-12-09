"""The unibench layer: suite, catalog, results store, runner configs, board formulas."""
import json
import os
from collections import Counter

import pytest

from e2rua.bench import catalog, records, runner, store, suite


def test_suite_is_the_600_case_roboquiz_set():
    s = suite.load()
    excluded = {"unibench-ood24-v1/hold_water_mug/B4", "unibench-ood24-v1/hold_water_mug/B5"}
    assert {e["case_id"] for e in json.loads(suite.path().read_text())["exclusions"]} == excluded
    assert s["total"] == 600 and len(s["cases"]) == 598
    assert Counter(c["setting"] for c in s["cases"]) == Counter(suite.EXPECTED) - Counter(B=2)
    assert s["evaluation_bundle"].endswith("evaluation24_sdk_ee20_25hz_episode_mp4_instruction_20261029_v3")
    tasks = Counter(c["task"] for c in s["cases"])
    assert len(tasks) == 24 and set(tasks.values()) == {25, 23} and tasks["hold_water_mug"] == 23
    for c in s["cases"]:
        assert c["fallback_layouts"] == []
        assert c["slot"] == suite.slot_of(c["setting"], c["layout_id"], c["case_id"])
        assert c["case_id"] == f"{c['release']}/{c['task']}/{c['slot']}"


def test_suite_exclusions_are_neither_run_nor_missing(tmp_path, monkeypatch):
    value = json.loads(suite.path().read_text())
    value["exclusions"] = [dict(case_id=value["cases"][0]["case_id"], reason="cannot run: test")]
    monkeypatch.setattr(suite, "SUITE_DIR", tmp_path)
    (tmp_path / f"{suite.NAME}.json").write_text(json.dumps(value))
    loaded = suite.load()
    assert loaded["total"] == 600 and len(loaded["cases"]) == 599  # this one only
    assert value["cases"][0]["case_id"] not in {c["case_id"] for c in loaded["cases"]}


def test_catalog_has_the_paper_models_and_no_keys():
    models = {m["slug"]: m for m in catalog.load_all()}
    paper = {"gpt-6.1-sol-xhigh", "gpt-6-luna-xhigh", "deepseek-v4.1-flash-high", "glm-5.3-flash-high",
             "minimax-m3.1-flash-high"}
    assert paper <= set(models)
    for m in models.values():
        text = json.dumps(m["profile"])
        assert "sk-" not in text and "Bearer" not in text
        assert m["profile"].get("key_env") or m["profile"].get("provider") in ("codex-app-server", "python", "scripted")
        problems = [p for p in catalog.check_secrets(m) if "invalid profile" in p]
        assert not problems, problems
    local = models["example-vllm-local"]
    urls = {catalog.engine_profile(local, lane)["base_url"] for lane in range(4)}
    assert len(urls) == 2

def _attempt(profile, task, layout, status="failure", t="2026-11-01T00:00:00", release="unibench-ood24-v1", n=1):
    return dict(run=f"/runs/{profile}", run_name=profile, release=release, profile=profile, task=task,
                layout_id=layout, attempt=f"/runs/{profile}/{release}/{task}/{layout}/attempt_{n:02d}", sealed=True,
                status=status, finished_utc=t)


def test_selection_rules():
    model = dict(slug="m", history=dict(profiles=["p"], s24_profiles=["p24"], reuse=None))
    cases = [dict(setting="V", task="t", slot="V1", layout_id=10, case_id="ood/t/V1", release="unibench-ood24-v1",
                  fallback_layouts=[11, 13]),
             dict(setting="V", task="t", slot="V3", layout_id=12, case_id="ood/t/V3", release="unibench-ood24-v1",
                  fallback_layouts=[11, 13]),
             dict(setting="S", task="t", slot="S1", layout_id=20, case_id="ood/t/S1", release="unibench-ood24-v1",
                  fallback_layouts=[21, 23])]
    attempts = [_attempt("p", "t", 10, "infra_error", "2026-10-01"),          # infra never counts
                _attempt("p", "t", 10, "failure", "2026-10-03", n=2),
                _attempt("p", "t", 10, "success", "2026-10-02", n=3),         # earliest finished wins
                _attempt("other", "t", 12, "success"),                         # another model's profile
                _attempt("p", "t", 11, "failure", "2026-10-05"),              # fallback for V3
                _attempt("p24", "t", 20, "failure", release="unibench-s24-v1")]
    rows = {r["slot"]: r for r in store.select(model, dict(cases=cases), attempts)}
    assert rows["V1"]["source"] == "own" and rows["V1"]["status"] == "success"
    assert rows["V3"]["source"] == "fallback_layout" and rows["V3"]["used_layout"] == 11
    assert rows["S1"]["source"] == "s24"
    assert len(rows["V1"]["other_attempts"]) == 2


def test_sync_links_selected_attempts(tmp_path, monkeypatch):
    legacy, root = tmp_path / "legacy", tmp_path / "store"
    run = legacy / "ood24-x"
    att = run / "episodes/arrange_largest_number/10/attempt_01"
    att.mkdir(parents=True)
    (run / "run.json").write_text(json.dumps(dict(config=dict(
        scenes=dict(name="unibench-ood24-v1"), model=dict(name="deepseek-official-flash-high")), source={})))
    (att / "result.json").write_text(json.dumps(dict(status="failure", finished_utc="2026-11-01T00:00:00")))
    (att / "manifest.json").write_text("{}")
    rows = store.sync(store=root, legacy=legacy, slugs=["deepseek-v4.1-flash-high"])["deepseek-v4.1-flash-high"]
    chosen = [r for r in rows if r["source"] == "own"]
    assert len(chosen) == 1 and chosen[0]["slot"] == "V1"
    assert not [r for r in rows if r["source"] == "reused_robodojo17"]   # no historical runs are bundled
    link = root / "models/deepseek-v4.1-flash-high/cases/V/arrange_largest_number/V1/attempt"
    assert link.is_symlink() and os.readlink(link) == str(att)
    assert len(store.missing_cases("deepseek-v4.1-flash-high", store=root)) == 598 - 1  # 2 suite exclusions
    coverage = (root / "coverage.md").read_text()
    assert "**1/598**" in coverage and "391 cases" not in coverage
    assert "391 cases" not in (root / "README.md").read_text()


@pytest.mark.needs_data
def test_lane_config_is_a_valid_engine_config(tmp_path, monkeypatch):
    from agentbench.config import load_run_config
    from e2rua.bench import paths

    monkeypatch.setattr(runner, "STORE", tmp_path)
    monkeypatch.setattr(runner, "machine", lambda: dict(native_root=str(tmp_path / "rd"), sim_python=str(tmp_path / "py"),
                                                        urdf_version="2.4.30"))
    model = catalog.load("glm-5.3-flash-high")
    for phase in ("id", "ood", "rec"):
        path = runner.lane_files(model, 3, 4, phase, dict(port_base=56000))
        config = json.loads(path.read_text())
        assert config["name"] == f"glm-5.3-flash-high-{phase}-L03" and config["gpu"] == 4
        assert json.loads(open(config["machine"]).read())["sim_port"] == 56060
        loaded = load_run_config(path)
        assert loaded is not None


def test_board_formulas():
    tasks = {"a": dict(Subtask=0.2, Success=0.0, VQA=0.6, A=.5, B=.6, C1=.7, C2=None, C3=None,
                       process_applicable=False, cases=3),
             "b": dict(Subtask=0.4, Success=1 / 3, VQA=0.8, A=.7, B=.8, C1=.9, C2=None, C3=None,
                       process_applicable=False, cases=3)}
    m = records.split_metrics(tasks)
    assert m["Subtask"] == pytest.approx(0.3) and m["VQA"] == pytest.approx(0.7)
    assert m["Score"] == pytest.approx(0.7 * 0.3 + 0.3 * 0.7) and m["cases"] == 6
    rec = records.split_metrics({"a": dict(Subtask=0.5, Success=0.0, score_gain=0.1, cases=3)}, rec=True)
    assert rec["Score"] == 0.5 and rec["VQA"] is None


def test_attempts_on_other_scene_manifests_are_not_selected(monkeypatch):
    model = dict(slug="m", history=dict(profiles=["p"], s24_profiles=[], reuse=None))
    case = dict(setting="V", task="t", slot="V1", layout_id=10, case_id="ood/t/V1", release="unibench-ood24-v1",
                fallback_layouts=[])
    monkeypatch.setattr(store, "current_scenes", lambda: {"unibench-ood24-v1": "new"})
    old = dict(_attempt("p", "t", 10, "success", "2026-10-01"), scenes_sha256="old")
    assert store.select(model, dict(cases=[case]), [old])[0]["source"] == "missing"
    new = dict(_attempt("p", "t", 10, "failure", "2026-12-09", n=2), scenes_sha256="new")
    row = store.select(model, dict(cases=[case]), [old, new])[0]
    assert row["source"] == "own" and row["attempt"].endswith("attempt_02")


def test_rec_without_takeover_does_not_count():
    model = dict(slug="m", history=dict(profiles=["p"], s24_profiles=[], reuse=None))
    cases = [dict(setting="REC", task="t", slot="REC1", layout_id=40, case_id="rec/t/REC1",
                  release="unibench-rec24-v1", fallback_layouts=[41])]
    bad = dict(_attempt("p", "t", 40, release="unibench-rec24-v1"), rec_ok=False)
    good = dict(_attempt("p", "t", 41, release="unibench-rec24-v1", n=2), rec_ok=True)
    rows = store.select(model, dict(cases=cases), [bad, good])
    assert rows[0]["source"] == "fallback_layout" and rows[0]["used_layout"] == 41


def test_rerun_replaces_the_selected_attempt_once_finished(monkeypatch):
    model = dict(slug="m", history=dict(profiles=["p"], s24_profiles=[], reuse=None))
    case = dict(setting="V", task="t", slot="V1", layout_id=10, case_id="ood/t/V1", release="unibench-ood24-v1",
                fallback_layouts=[])
    rule = {("m", "ood/t/V1"): dict(after_utc="2026-11-08T00:00:00", reason="wall", file="x.json")}
    monkeypatch.setattr(store, "reruns", lambda: rule)
    old = [_attempt("p", "t", 10, "failure", "2026-10-03")]
    row = store.select(model, dict(cases=[case]), old)[0]
    assert row["source"] == "own" and row["rerun_pending"] is True      # queued again, old result kept meanwhile
    new = old + [_attempt("p", "t", 10, "failure", "2026-11-08T05:00:00", n=2)]
    row = store.select(model, dict(cases=[case]), new)[0]
    assert row["source"] == "rerun" and row["attempt"].endswith("attempt_02") and row["rerun_pending"] is False


def test_vqa3_bank_is_shared_and_images_are_frozen(tmp_path, monkeypatch):
    from e2rua.bench import vqa3
    attempt = tmp_path / "a"
    (attempt / "public/images").mkdir(parents=True)
    png = b"\x89PNG fake"
    (attempt / "public/images/cam_head.png").write_bytes(png)
    import hashlib
    sha = hashlib.sha256(png).hexdigest()
    case = dict(setting="ID", task="t", slot="ID1", layout_id=0, case_id="id/t/ID1", release="unibench-id24-v1")
    monkeypatch.setattr(vqa3.suite_mod, "load", lambda *a, **k: dict(cases=[case]))
    import agentbench.e2rua.vqa as v
    public = dict(instance_id="id/t/ID1/t.v3.center", question_id="t.v3.center", task_name="t",
                  images=[dict(path="images/cam_head.png", sha256=sha, view="cam_head")])
    private = dict(instance_id=public["instance_id"], question_id="t.v3.center", group="A5", dimension="A",
                   template="center", eligibility=dict(status="eligible", reason=None))
    monkeypatch.setattr(v, "build_case", lambda c, a, items=None: [(public, private)])
    index = [dict(model="gpt-6-luna-xhigh", case_id="id/t/ID1", attempt=str(attempt), used_layout=0)]
    summary = vqa3.build(tmp_path / "bank-root", index)
    assert summary["cases"] == 1 and summary["unbuildable"] == []
    d = tmp_path / "bank-root/bank/ID/t/ID1"
    assert (d / "images/cam_head.png").read_bytes() == png
    assert json.loads((d / "questions.json").read_text())["canonical_model"] == "gpt-6-luna-xhigh"
    (attempt / "public/images/cam_head.png").unlink()          # the bank no longer needs the episode
    assert [p["instance_id"] for _, _, p, _ in vqa3.instances(tmp_path / "bank-root")] == [public["instance_id"]]


def test_vqa3_bank_from_qualification_captures_keeps_no_machine_path(tmp_path, monkeypatch):
    """The RoboQuiz bank is built from each case's zero-model qualification capture; the record names the attempt
    by task/slot/attempt only."""
    import hashlib

    from e2rua.bench import vqa3
    import agentbench.e2rua.vqa as v

    output = tmp_path / "qual/unibench-id24-v1.0"
    capture = output / "captures/t/ID1/attempt-0002"
    (capture / "public/images").mkdir(parents=True)
    png = b"\x89PNG fake"
    (capture / "public/images/cam_head.png").write_bytes(png)
    rows = [dict(case_id="id/t/ID1", status="pending_vqa", attempt=2, capture=str(capture)),
            dict(case_id="id/t/ID2", status="failed", attempt=1, capture=str(output / "captures/t/ID2/attempt-0001"))]
    (output / "campaign.json").write_text(json.dumps(dict(cases=rows)))
    attempts = vqa3.qualification_attempts([tmp_path / "qual"])
    assert attempts == {"id/t/ID1": str(capture)}
    cases = [dict(setting="ID", task="t", slot=f"ID{i}", layout_id=i - 1, case_id=f"id/t/ID{i}") for i in (1, 2)]
    monkeypatch.setattr(vqa3.suite_mod, "load", lambda *a, **k: dict(cases=cases))
    public = dict(instance_id="id/t/ID1/t.v3.center", question_id="t.v3.center", task_name="t",
                  images=[dict(path="images/cam_head.png", sha256=hashlib.sha256(png).hexdigest(), view="cam_head")])
    private = dict(instance_id=public["instance_id"], question_id="t.v3.center", group="A5", dimension="A",
                   template="center", eligibility=dict(status="eligible", reason=None))
    seen = []
    monkeypatch.setattr(v, "build_case", lambda c, a, items: seen.append(items) or [(public, private)])
    recompiled = [dict(question_id="t.revised.x", eligibility=dict(status="eligible"))]
    summary = vqa3.build(tmp_path / "bank-root", attempts=attempts, items=lambda c, a, cache: recompiled)
    assert seen == [recompiled]         # the capture's initial items as recompiled, not its own grading manifest
    assert summary["cases"] == 1 and summary["unbuildable"] == [dict(case_id="id/t/ID2", error="no intact qualification attempt")]
    record = json.loads((tmp_path / "bank-root/bank/ID/t/ID1/questions.json").read_text())
    assert record["canonical_model"] == vqa3.QUALIFICATION and record["attempt"] == "t/ID1/attempt-0002"


def test_vqa3_actionable_thresholds_are_binary():
    from e2rua.bench import vqa3
    item = lambda target, **ref: dict(reference=dict(target=target, **ref))
    ok = lambda **kw: dict(status="scored", format_compliant=True, **kw)
    assert vqa3.actionable(item("masks"), ok(pixel_error=0.0)) == 1.0
    assert vqa3.actionable(item("masks"), ok(pixel_error=3.0)) == 0.0
    assert vqa3.actionable(item("points"), ok(error_cm=1.9)) == 1.0
    assert vqa3.actionable(item("points"), ok(error_cm=2.5)) == 0.0
    assert vqa3.actionable(item("boxes"), ok(error_cm=0.0)) == 1.0      # inside the object's box
    assert vqa3.actionable(item("boxes"), ok(error_cm=0.4)) == 0.0
    assert vqa3.actionable(item("angle"), ok(error_deg=9.0)) == 1.0
    assert vqa3.actionable(item("number", value=30.0), ok(relative_error=0.09)) == 1.0
    assert vqa3.actionable(item("number", value=5.0), ok(relative_error=0.3)) == 0.0   # 1.5 cm > max(1 cm, 0.5 cm)
    assert vqa3.actionable(item("points"), dict(status="scored", format_compliant=False, score=0.0)) == 0.0
    assert vqa3.actionable(item("points"), dict(status="pending")) is None


def test_process_checkpoint_messages_carry_instruction_commands_and_views(tmp_path):
    from e2rua.bench import process_ck
    for v in process_ck.VIEWS:
        (tmp_path / "images/000003").mkdir(parents=True, exist_ok=True)
        (tmp_path / f"images/000003/{v}.jpg").write_bytes(b"jpg")
    q = dict(question_id="c/000003/C2", type="C2", question=process_ck.C2_TEXT, options=[{"id": "S1", "text": "x"}],
             answer_schema={}, instruction="Do it.", cutoff_tick=12, snapshot_id="000003",
             commands=[dict(call=0, tool="robodojo_act", arguments={"response": {"mode": "reach"}})],
             images=[f"images/000003/{v}.jpg" for v in process_ck.VIEWS])
    msgs = process_ck.messages(q, tmp_path)
    text = " ".join(c.get("text", "") for c in msgs[1]["content"] if c["type"] == "text")
    assert "Do it." in text and "robodojo_act" in text and "native step 12" in text
    assert sum(c["type"] == "image_url" for c in msgs[1]["content"]) == 3
    assert "retained controller conversation" not in text


def test_relative_secrets_file_resolves_from_the_track_directory(tmp_path, monkeypatch):
    config = tmp_path / "m.json"
    config.write_text(json.dumps({"schema": "e2rua.model.v1", "slug": "m", "display": "M", "max_lanes": 1,
                                  "secrets_env": "secrets/m.env",
                                  "profile": {"name": "m", "provider": "openai-compatible", "model": "m",
                                              "base_url": "http://x.invalid/v1", "key_env": "M_KEY"}}))
    monkeypatch.chdir(tmp_path)
    model = catalog.load(config)
    assert model["secrets_env"] == str(catalog.MODELS_DIR.parents[1] / "secrets/m.env")


def test_plan_only_accepts_tasks_slots_and_case_ids(monkeypatch):
    rows = [dict(setting=s, task=t, slot=f"{s}1", layout_id=0, case_id=f"r/{t}/{s}1")
            for s, t in (("ID", "build_tower"), ("B", "imitate_sorting_sequence"), ("REC", "insert_key"), ("V", "push_T"))]
    monkeypatch.setattr(runner.catalog, "load", lambda slug: dict(slug=slug))
    monkeypatch.setattr(runner.store, "sync", lambda slugs: None)
    monkeypatch.setattr(runner.store, "missing_cases", lambda slug, include_fallback=False: list(rows))
    picked = runner.plan("m", only=["build_tower", "imitate_sorting_sequence/B1", "r/insert_key/REC1"])["cases"]
    assert {r["task"] for r in picked} == {"build_tower", "imitate_sorting_sequence", "insert_key"}
