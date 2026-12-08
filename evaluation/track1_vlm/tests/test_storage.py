import pytest
from agentbench.storage import (
    Journal,
    read_json,
    seal_directory,
    verify_directory,
    write_new,
)


def test_existing_answer_cannot_be_overwritten(tmp_path):
    path = tmp_path / "answer.json"
    write_new(path, {"answer": "first"})
    with pytest.raises(FileExistsError):
        write_new(path, {"answer": "better"})
    assert read_json(path) == {"answer": "first"}


def test_journal_detects_edited_event(tmp_path):
    path = tmp_path / "events.jsonl"
    journal = Journal(path)
    journal.append("truth_sealed", episode_id="a")
    journal.append("vqa_complete", questions=2)
    assert len(Journal.verify(path)) == 2
    path.write_text(path.read_text().replace('"questions":2', '"questions":3'))
    with pytest.raises(ValueError):
        Journal.verify(path)


def test_evidence_detects_replaced_truth_and_extra_file(tmp_path):
    write_new(tmp_path / "truth.json", {"count": 4})
    seal_directory(tmp_path)
    verify_directory(tmp_path)
    (tmp_path / "truth.json").write_text('{"count":5}')
    with pytest.raises(ValueError):
        verify_directory(tmp_path)


def test_evidence_rejects_symlink(tmp_path):
    (tmp_path / "outside").write_text("data")
    (tmp_path / "inside").symlink_to(tmp_path / "outside")
    with pytest.raises(ValueError):
        seal_directory(tmp_path)
