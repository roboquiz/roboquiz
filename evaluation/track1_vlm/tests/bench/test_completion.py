"""One-command completion is stricter than a partial debugging board."""
import json

import pytest

from e2rua.bench import board, process_ck, suite, vqa3
from e2rua.bench.paths import write_json


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(board, "STORE", tmp_path)
    monkeypatch.setattr(process_ck, "ROOT", tmp_path / "checkpoints")
    monkeypatch.setattr(vqa3, "ROOT", tmp_path / "vqa")
    monkeypatch.setattr(vqa3, "bank_dir", lambda root: tmp_path / "bank")
    out = tmp_path / "boards" / "new"
    notes = dict(progress_missing=[], v3_pending={}, c2c3_checkpoint_pending=0)
    write_json(out / "board.json", {"notes": {"new": notes}})
    episodes = [
        dict(model="new", setting="ID", case_id="tower", task="build_tower", slot="ID1", initial=[dict(eligible=True, score=0)],
             process=[dict(slot_id="base", status="not_reached", C2=0, C3=0)]),
        dict(model="new", setting="ID", case_id="mug", task="hold_water_mug", slot="ID1", attempt="/selected", initial=[]),
        dict(model="new", setting="REC", case_id="rec", task="build_tower", slot="REC1"),
    ]
    monkeypatch.setattr(suite, "load", lambda: {"cases": episodes, "total": 4})
    (out / "episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in episodes))
    write_json(process_ck.ROOT / "new/ID/hold_water_mug/ID1/episode.json", {"attempt": "/selected"})
    eligible = {"instance_id": "q", "eligibility": {"status": "eligible"}}
    write_json(tmp_path / "bank/ID/build_tower/ID1/private/references.json", {"items": [eligible]})
    write_json(tmp_path / "bank/ID/hold_water_mug/ID1/private/references.json", {"items": []})
    (vqa3.ROOT / "scores").mkdir(parents=True)
    (vqa3.ROOT / "scores/new.jsonl").write_text(json.dumps(dict(instance_id="q", status="scored", score_actionable=0)))
    return out


def test_complete_with_zero_scores_and_exclusions(run):
    board.require_complete("new")


def test_missing_scenes_and_probes_keep_the_board(run):
    path = run / "episodes.jsonl"
    tower, mug, _ = path.read_text().splitlines()
    path.write_text(json.dumps(dict(json.loads(tower), process=[], initial=[dict(eligible=True, score=None)])) + "\n" + mug + "\n")
    write_json(process_ck.ROOT / "new/ID/hold_water_mug/ID1/episode.json", {"attempt": "/other"})
    (vqa3.ROOT / "scores/new.jsonl").write_text("")
    data = json.loads((run / "board.json").read_text())
    data["notes"]["new"].update(progress_missing=["mug"], c2c3_checkpoint_pending=1)
    write_json(run / "board.json", data)
    with pytest.raises(SystemExit) as exc:
        board.require_complete("new")
    for label in ("rec", "VQA v3", "initial answers", "process14", "tower", "checkpoint", "mug", "progress"):
        assert label in str(exc.value)
    assert (run / "board.json").exists()
