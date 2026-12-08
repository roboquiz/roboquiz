import pytest
from agentbench.catalog import load_cases
from agentbench.storage import file_sha, write_new


def files(tmp_path):
    root = tmp_path / "data"
    episode = root / "task/indomain/episode_104"
    write_new(episode / "layout.json", dict(Rigid={}))
    manifest = dict(
        episode_id="id104",
        task_name="task",
        layout_sha256=file_sha(episode / "layout.json"),
    )
    write_new(episode / "episode_manifest.json", manifest)
    row = dict(
        episode_id="id104",
        task_name="task",
        episode_index=104,
        scene_seed=1190022,
        dataset_split="indomain",
        manifest="task/indomain/episode_104/episode_manifest.json",
        manifest_sha256=file_sha(episode / "episode_manifest.json"),
    )
    selection = tmp_path / "selection.json"
    write_new(selection, dict(episodes=[row], episode_count=1))
    write_new(
        root / "catalog.indomain.json", dict(dataset_split="indomain", episodes=[row])
    )
    return root, selection, episode, row


def test_permanent_selection_does_not_expand_when_catalog_grows(tmp_path):
    root, selection, episode, row = files(tmp_path)
    new = dict(row, episode_id="newer", episode_index=120)
    (root / "catalog.indomain.json").write_text(
        __import__("json").dumps(dict(dataset_split="indomain", episodes=[new, row]))
    )
    cases = load_cases(root, selection)
    assert len(cases) == 1
    assert cases[0].layout_id == 104 and cases[0].scene_seed == 1190022


def test_changed_source_layout_fails(tmp_path):
    root, selection, episode, row = files(tmp_path)
    (episode / "layout.json").write_text('{"Rigid":{"changed":[]}}')
    with pytest.raises(ValueError, match="Layout checksum"):
        load_cases(root, selection)


def test_duplicate_selected_case_fails(tmp_path):
    root, selection, episode, row = files(tmp_path)
    selection.write_text(
        __import__("json").dumps(dict(episodes=[row, row], episode_count=2))
    )
    with pytest.raises(ValueError, match="Duplicate selected"):
        load_cases(root, selection)
