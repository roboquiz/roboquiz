import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentbench.catalog import (
    is_robodojo_eval_id,
    robodojo_eval_case,
    robodojo_eval_id,
)
from agentbench.config import ConfigError
from agentbench.contracts import ROBODOJO_EVAL, Case
from agentbench.oracle import SnapshotOracle
from agentbench.runner import resolve_cases
from agentbench.runtime.task_dependencies import (
    TaskDependencyError,
    install_task_dependencies,
    resolve_task_dependencies,
)
from agentbench.storage import file_sha


def eval_root(tmp_path, task="pack_objects_into_box", index=3, seed=0):
    directory = tmp_path / f"Assets/Eval_Layout/RoboDojo/arx_x5/{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{task}_{index}.json"
    path.write_text(json.dumps({"Rigid": {}, "Background": {}}))
    return tmp_path, path


def test_eval_ids_are_namespaced_away_from_our_layouts():
    assert robodojo_eval_id(0, 3) == 100003 and robodojo_eval_id(2, 54) == 102054
    assert is_robodojo_eval_id(100003) and not is_robodojo_eval_id(140)
    with pytest.raises(ValueError):
        robodojo_eval_id(0, 1000)


def test_eval_case_points_at_the_official_layout_and_resets_with_its_index(tmp_path):
    root, path = eval_root(tmp_path)
    case = robodojo_eval_case(root, "pack_objects_into_box", 100003)
    assert case.source == ROBODOJO_EVAL and case.layout_path == path
    assert (case.reset_seed, case.eval_seed, case.scene_seed) == (3, 0, 3)
    assert case.layout_sha256 == case.manifest_sha256 == file_sha(path)
    assert case.source_episode_id == "robodojo-eval:arx_x5:0:pack_objects_into_box_3"
    with pytest.raises(ValueError, match="missing"):
        robodojo_eval_case(root, "pack_objects_into_box", 100004)
    curated = Case("stack_bowls", 124, "src", 7, tmp_path, "m" * 64, "l" * 64)
    assert curated.layout_path == tmp_path / "layout.json" and curated.reset_seed == 124


def test_runner_resolves_eval_scenes_without_the_curated_catalog(tmp_path):
    root, _ = eval_root(tmp_path)
    config = SimpleNamespace(
        cases=(("pack_objects_into_box", 100003),),
        machine=SimpleNamespace(native_root=root, dataset_root=None, selection=None),
        scene_set=None,
    )

    def no_catalog(*_):
        raise AssertionError("curated catalog must not be read for eval scenes")

    [case] = resolve_cases(config, loader=no_catalog)
    assert case.native_seed == 3
    config.cases = (("pack_objects_into_box", 100009),)
    with pytest.raises(ConfigError, match="missing"):
        resolve_cases(config, loader=no_catalog)


def test_imitate_eval_scene_uses_the_native_demonstration(tmp_path):
    root, _ = eval_root(tmp_path, task="imitate_sorting_sequence", index=4)
    case = robodojo_eval_case(root, "imitate_sorting_sequence", 100004)
    with pytest.raises(TaskDependencyError, match="demonstration"):
        resolve_task_dependencies(case)
    traj = root / "Assets/Traj/RoboDojo/imitate_sorting_sequence/0/4.pkl"
    traj.parent.mkdir(parents=True)
    traj.write_bytes(b"demo")
    receipt = resolve_task_dependencies(case)
    assert receipt["selection_method"] == "native_official_eval_trajectory"
    assert receipt["trajectory_sha256"] == file_sha(traj)
    module = SimpleNamespace(load_pkl=lambda path: path)
    assert install_task_dependencies(module, case)["installed"] is False
    assert module.load_pkl("x") == "x"
    other = robodojo_eval_case(*eval_root(tmp_path)[:1], "pack_objects_into_box", 100003)
    assert resolve_task_dependencies(other)["installed"] is False


def test_eval_scene_questions_come_from_the_task_template():
    oracle = object.__new__(SnapshotOracle)
    contract = dict(
        task_name="hang_mugs",
        question_id="hang_mugs.revised.mug_count",
        dimension="A",
        scoring_type="scalar_exact",
        question_en="How many mugs?",
    )
    oracle.manifest = dict(
        items=[
            dict(contract, instance_id=f"hang_mugs/{n}/hang_mugs.revised.mug_count", layout_id=n,
                 reference={"value": 3}, annotation_evidence={"layout_sha256": "x"})
            for n in (101, 100)
        ]
    )
    oracle.public = {
        f"hang_mugs/{n}/hang_mugs.revised.mug_count": dict(
            contract, instance_id=f"hang_mugs/{n}/hang_mugs.revised.mug_count",
            layout_id=n, images=["old.png"]
        )
        for n in (100, 101)
    }
    snapshot = SimpleNamespace(task_name="hang_mugs", layout_id=100007)
    [row] = oracle._base(snapshot)
    assert row["instance_id"] == "hang_mugs/100007/hang_mugs.revised.mug_count"
    assert row["layout_id"] == 100007 and row["question_en"] == "How many mugs?"
    assert "reference" not in row and "annotation_evidence" not in row
    public = oracle.public[row["instance_id"]]
    assert public["layout_id"] == 100007 and "images" not in public
    assert oracle._base(SimpleNamespace(task_name="hang_mugs", layout_id=140)) == []


@pytest.mark.legacy_data
@pytest.mark.needs_data
def test_asset_geometry_merges_the_official_metadata_supplement(tmp_path):
    from agentbench.geometry import SUPPLEMENT, center, load_asset_geometry

    base = tmp_path / "asset_geometry.json"
    base.write_text(json.dumps({"assets": [dict(
        kind="Rigid", category="mug", category_idx=6,
        status="verified_composed_mesh_bounds",
        local_bbox_min=[-0.1, -0.1, -0.1], local_bbox_max=[0.1, 0.1, 0.1],
    )]}))
    assets = load_asset_geometry(base)
    keys = {(a["kind"], a["category"], a["category_idx"]) for a in assets}
    assert ("Rigid", "mug", 6) in keys and ("Rigid", "mug", 8) in keys
    supplement = json.loads(SUPPLEMENT.read_text())["assets"]
    assert all(a["status"] == "official_metadata_aligned_bbox" for a in supplement)
    mug8 = next(a for a in assets if (a["category"], a["category_idx"]) == ("mug", 8))
    assert len(center(mug8, [1, 1, 1], [0, 0, 0, 1, 0, 0, 0])) == 3


def test_eval_scenes_use_the_curated_simulator_settings_of_each_task():
    from agentbench.catalog import robodojo_eval_sim

    tasks = json.loads(
        (Path(__file__).resolve().parents[1] / "src/agentbench/data/task_instructions.v2.json").read_text()
    )["tasks"]
    assert len(tasks) == 17
    for task in tasks:
        sim = robodojo_eval_sim(task)
        assert sim["render_interval"] == 5 and sim["device"] in ("cpu", "cuda:0"), task
    # Fluid tasks stay on the CPU (RoboDojo disables fluids on CUDA); cloth needs CUDA.
    assert robodojo_eval_sim("pour_by_language")["device"] == "cpu"
    assert robodojo_eval_sim("fold_clothes")["device"] == "cuda:0"
    # The frozen file covers the 17 benchmark tasks only; further tasks come from the RSI-only file.
    with pytest.raises(ValueError, match="make_toast"):
        robodojo_eval_sim("make_toast", rsi_fallback=False)
    assert robodojo_eval_sim("make_toast")["render_interval"] == 5
