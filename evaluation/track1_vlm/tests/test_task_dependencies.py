"""The native teacher asset is a task dependency, never a student action source."""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from agentbench.contracts import Case
from agentbench.runtime.task_dependencies import (
    TaskDependencyError,
    install_task_dependencies,
    resolve_task_dependencies,
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value))
    return sha(path)


@pytest.fixture
def dependency(tmp_path):
    # Catalog may point to any split/path. The resolver never guesses 'clean'.
    directory = tmp_path / "catalog_selected_episode"
    directory.mkdir()
    assets = tmp_path / "native_assets"
    assets.mkdir()
    auxiliary = tmp_path / "scene_authored_auxiliary.pkl"
    auxiliary.write_bytes(b"fixture-native-NPC-only")
    layout_sha = write(directory / "layout.json", {"unchanged_layout": True})
    scene = {
        "task_name": "imitate_sorting_sequence",
        "layout_sha256": layout_sha,
        "scene_seed": 0,
        "official_layout": {"index": 0},
        "variation": {"demonstration_objects_unchanged": True},
        "auxiliary_demonstration": {
            "path": str(auxiliary),
            "sha256": sha(auxiliary),
            "eval_seed_directory": 0,
            "eval_layout_id": 0,
        },
    }
    scene_sha = write(directory / "scene_manifest.json", scene)
    episode = {
        "episode_id": "episode:fixture",
        "task_name": "imitate_sorting_sequence",
        "layout_sha256": layout_sha,
        "scene_seed": 0,
        "artifacts": {
            "scene_manifest": {
                "sha256": scene_sha,
                "path": "historical-source-path-not-runtime",
            }
        },
    }
    manifest_sha = write(directory / "episode_manifest.json", episode)
    case = Case(
        "imitate_sorting_sequence",
        111,
        "episode:fixture",
        0,
        directory,
        manifest_sha,
        layout_sha,
    )
    calls = []

    def loader(path, *args, **kwargs):
        calls.append((path, args, kwargs))
        return {"native_parse_unchanged": True}

    module = SimpleNamespace(
        __name__="task.RoboDojo.tasks.imitate_sorting_sequence",
        BENCHMARK="RoboDojo",
        ASSETS_PATH=str(assets),
        load_pkl=loader,
    )
    return case, module, calls, auxiliary, scene, episode


def rewrite_case(case, scene=None, episode=None):
    directory = case.directory
    if scene is not None:
        scene_sha = write(directory / "scene_manifest.json", scene)
        if episode is None:
            episode = json.loads((directory / "episode_manifest.json").read_text())
        episode["artifacts"]["scene_manifest"]["sha256"] = scene_sha
    if episode is not None:
        manifest_sha = write(directory / "episode_manifest.json", episode)
    else:
        manifest_sha = case.manifest_sha256
    return Case(
        case.task_name,
        case.layout_id,
        case.source_episode_id,
        case.scene_seed,
        directory,
        manifest_sha,
        case.layout_sha256,
    )


def test_exact_scene_bound_redirect_preserves_catalog_identity_and_native_parser(
    dependency,
):
    case, module, calls, auxiliary, _, _ = dependency
    before = asdict(case)
    original = module.load_pkl
    receipt = install_task_dependencies(module, case)
    assert asdict(case) == before
    assert receipt["catalog_layout_id"] == 111
    assert receipt["native_auxiliary_eval_layout_id"] == 0
    assert receipt["runtime_scene_seed"] == 0
    assert not receipt["student_actions_read"] and not receipt["episode_hdf5_read"]
    requested = (
        Path(module.ASSETS_PATH) / "Traj/RoboDojo/imitate_sorting_sequence/0/111.pkl"
    )
    assert not requested.exists()
    assert module.load_pkl(str(requested), 7, key="forwarded") == {
        "native_parse_unchanged": True
    }
    assert calls == [(str(auxiliary.resolve()), (7,), {"key": "forwarded"})]
    other = (
        Path(module.ASSETS_PATH) / "Traj/RoboDojo/imitate_sorting_sequence/0/112.pkl"
    )
    module.load_pkl(other)
    assert calls[-1][0] is other
    assert module.load_pkl is not original
    assert install_task_dependencies(module, case) == receipt


def test_non_imitation_does_not_patch_loader_or_require_episode_files(tmp_path):
    module = SimpleNamespace(load_pkl=lambda value: value)
    loader = module.load_pkl
    receipt = install_task_dependencies(module, {"task_name": "play_tic_tac_toe"})
    assert not receipt["installed"] and module.load_pkl is loader


def test_scene_manifest_and_episode_binding_must_be_verified(dependency):
    case, module, _, _, scene, episode = dependency
    (case.directory / "scene_manifest.json").write_text("{}")
    with pytest.raises(TaskDependencyError, match="checksum"):
        install_task_dependencies(module, case)
    case = rewrite_case(case, scene, episode)
    scene["layout_sha256"] = "wrong-layout"
    case = rewrite_case(case, scene)
    with pytest.raises(TaskDependencyError, match="another layout"):
        install_task_dependencies(module, case)


def test_wrong_native_asset_id_or_changed_demo_scene_fails_closed(dependency):
    case, module, _, _, scene, _ = dependency
    scene["auxiliary_demonstration"]["eval_layout_id"] = 1
    case = rewrite_case(case, scene)
    with pytest.raises(TaskDependencyError, match="IDs disagree"):
        install_task_dependencies(module, case)
    scene["auxiliary_demonstration"]["eval_layout_id"] = 0
    scene["variation"]["demonstration_objects_unchanged"] = False
    case = rewrite_case(case, scene)
    with pytest.raises(TaskDependencyError, match="preserve"):
        install_task_dependencies(module, case)


def test_auxiliary_unavailable_tampered_or_wrong_module_not_global_fallback(dependency):
    case, module, calls, auxiliary, _, _ = dependency
    auxiliary.write_bytes(b"tampered")
    with pytest.raises(TaskDependencyError, match="checksum"):
        install_task_dependencies(module, case)
    assert calls == []
    auxiliary.write_bytes(b"fixture-native-NPC-only")
    module.__name__ = "unrelated.module"
    with pytest.raises(TaskDependencyError, match="native imitation module"):
        install_task_dependencies(module, case)


def test_post_preflight_asset_change_does_not_call_loader(dependency):
    case, module, calls, auxiliary, _, _ = dependency
    receipt = install_task_dependencies(module, case)
    auxiliary.write_bytes(b"changed-after-freeze")
    with pytest.raises(TaskDependencyError, match="changed after preflight"):
        module.load_pkl(receipt["requested_native_path"])
    assert calls == []


def test_scene_seed_metadata_is_not_replaced_by_catalog_layout_id(dependency):
    case, module, _, _, scene, _ = dependency
    scene["scene_seed"] = 111
    case = rewrite_case(case, scene)
    with pytest.raises(TaskDependencyError, match="another layout"):
        install_task_dependencies(module, case)


def test_already_bound_process_cannot_be_reused_for_other_episode(dependency):
    case, module, _, _, _, _ = dependency
    install_task_dependencies(module, case)
    other = Case(
        case.task_name,
        112,
        case.source_episode_id,
        case.scene_seed,
        case.directory,
        case.manifest_sha256,
        case.layout_sha256,
    )
    with pytest.raises(TaskDependencyError, match="already bound"):
        install_task_dependencies(module, other)


def test_read_only_resolver_does_not_patch_or_call_native_parser(dependency):
    case, module, calls, _, _, _ = dependency
    loader = module.load_pkl
    receipt = resolve_task_dependencies(case)
    assert not receipt["installed"]
    assert module.load_pkl is loader and calls == []
    assert receipt["source_layout_sha256"] == case.layout_sha256
