import json
from pathlib import Path

import pytest

from agentbench.config import ConfigError, load_run_config
from agentbench.contracts import Case
from agentbench.runner import resolve_cases
from agentbench.scenes import (
    SceneSetError,
    check_cases,
    check_membership,
    load_scene_set,
)
from test_config import project, write


def row(layout, manifest="m", layout_hash="l"):
    return dict(layout_id=layout, manifest_sha256=manifest * 64, layout_sha256=layout_hash * 64)


def scene_file(tmp_path, tasks=None, **extra):
    value = dict(
        schema="agentbench.frozen-scenes.v1",
        name="test-scenes",
        tasks=tasks or {"stack_bowls": [row(121), row(123), row(124)]},
        **extra,
    )
    return write(tmp_path / "configs/scenes/s.json", value)


def case(layout, manifest="m", layout_hash="l"):
    return Case(
        "stack_bowls",
        layout,
        f"src-{layout}",
        layout,
        Path(f"/data/{layout}"),
        manifest * 64,
        layout_hash * 64,
    )


def test_scene_set_is_validated(tmp_path):
    scenes = load_scene_set(scene_file(tmp_path))
    assert scenes["sha256"] and scenes["name"] == "test-scenes"
    bad = [
        dict(schema="other", tasks={"stack_bowls": [row(121)]}),
        dict(schema="agentbench.frozen-scenes.v1", tasks={"stack_bowls": [row(121), row(121)]}),
        dict(
            schema="agentbench.frozen-scenes.v1",
            tasks={"stack_bowls": [dict(layout_id=121, manifest_sha256="x")]},
        ),
    ]
    for i, value in enumerate(bad):
        with pytest.raises(SceneSetError):
            load_scene_set(write(tmp_path / f"bad{i}.json", value))


def test_runs_may_use_only_frozen_layouts_with_unchanged_files(tmp_path):
    scenes = load_scene_set(scene_file(tmp_path))
    check_membership(scenes, [("stack_bowls", 121), ("stack_bowls", 124)])
    with pytest.raises(SceneSetError, match="stack_bowls/122"):
        check_membership(scenes, [("stack_bowls", 122)])
    check_cases(scenes, [case(121), case(123)])
    with pytest.raises(SceneSetError, match="121 \\(files changed\\)"):
        check_cases(scenes, [case(121, layout_hash="x")])


def test_run_config_with_scenes_rejects_unfrozen_layouts_and_records_the_set(tmp_path):
    scene_file(tmp_path)
    config = load_run_config(
        project(tmp_path, run=dict(scenes="configs/scenes/s.json")), root=tmp_path
    )
    assert config.public()["scenes"]["path"] == "configs/scenes/s.json"
    assert len(config.public()["scenes"]["sha256"]) == 64
    outside = write(
        tmp_path / "configs/runs/outside.json",
        dict(
            name="outside",
            model="configs/models/m.json",
            machine="configs/machine/m.json",
            tasks={"stack_bowls": [122]},
            gpu=0,
            scenes="configs/scenes/s.json",
        ),
    )
    with pytest.raises(ConfigError, match="outside the frozen scene set"):
        load_run_config(outside, root=tmp_path)
    plain = load_run_config(project(tmp_path), root=tmp_path)
    assert "scenes" not in plain.public()


def test_runner_refuses_frozen_layouts_whose_files_changed(tmp_path):
    scene_file(tmp_path)
    config = load_run_config(
        project(tmp_path, run=dict(scenes="configs/scenes/s.json")), root=tmp_path
    )
    same = resolve_cases(config, lambda *_: [case(n) for n in (121, 123, 124)])
    assert [c.layout_id for c in same] == [121, 123, 124]
    with pytest.raises(ConfigError, match="files changed"):
        resolve_cases(
            config,
            lambda *_: [case(121), case(123, manifest="x"), case(124)],
        )


def test_shipped_scene_sets_are_valid():
    root = Path(__file__).resolve().parents[1] / "configs/scenes"
    for path in root.glob("*.json"):
        value = json.loads(path.read_text())
        if value.get("schema") == "agentbench.frozen-scenes.v1":
            load_scene_set(path)
