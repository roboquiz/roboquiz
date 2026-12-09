"""The scene builder's case records do not depend on where the roots sit on a machine."""
import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/build_roboquiz600.py"


def builder():
    spec = importlib.util.spec_from_file_location("build_roboquiz600_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ordered(module, simulator, data, assets, files):
    module.SIMULATOR[0], module.DATA_ROOT[0] = Path(simulator), Path(data)
    module.REBASE.clear()
    module.REBASE["Assets"] = Path(assets)
    relative = {root: name for name, root in (("sim", simulator), ("data", data), ("assets", assets))}
    keys = sorted((str(Path(root) / rel) for root, rel in files), key=module.binding_order)
    for prefix in sorted(relative, key=len, reverse=True):
        keys = [k.replace(prefix, relative[prefix], 1) if k.startswith(prefix + "/") else k for k in keys]
    return keys


def test_bound_files_are_ordered_by_root_then_relative_path():
    m = builder()
    files = lambda s, d, a: [(d, "eval_scenes/t/id/episode_0/layout.json"), (s, "task/RoboDojo/tasks/t.py"),
                             (a, "Object/RoboDojo/Rigid/x/00000/m.png"), (d, "track1/source_mapping/t.json")]
    # dev layout: simulator sorts before the data root by absolute path; clean room: the other way round, Assets
    # inside the data root
    a = ordered(m, "/opt/rq/simulator", "/srv/data", "/srv/x/Assets",
                files("/opt/rq/simulator", "/srv/data", "/srv/x/Assets"))
    b = ordered(m, "/cr/repo/simulator", "/cr/data", "/cr/data/Assets",
                files("/cr/repo/simulator", "/cr/data", "/cr/data/Assets"))
    assert a == b == ["sim/task/RoboDojo/tasks/t.py", "data/eval_scenes/t/id/episode_0/layout.json",
                      "data/track1/source_mapping/t.json", "assets/Object/RoboDojo/Rigid/x/00000/m.png"]


def test_case_digest_is_the_same_on_a_machine_whose_root_equals_a_recorded_path(tmp_path, monkeypatch):
    from agentbench.storage import case_digest, manifest_digest

    recorded = "/srv/recording-host/Assets"     # a path the episode's own scene_manifest.json names

    def digest(data, assets):
        monkeypatch.setenv("E2RUA_MACHINE", str(tmp_path / "no-machine.json"))
        monkeypatch.setenv("ROBOQUIZ_DATA_ROOT", data)
        monkeypatch.setenv("ROBOQUIZ_ASSETS_DIR", assets)
        case = {"case_id": "r/t/ID1", "files": [{"path": f"{data}/eval_scenes/t/id/episode_0/layout.json"}],
                "source_documents": {"scene_manifest.json": {"assets_root": recorded,
                                                             "layout": {"path": f"{recorded}/x/layout.json"}}}}
        return case_digest(case), manifest_digest({"name": "r", "cases": [case]})

    assert digest("/cr/data", "/cr/data/Assets") == digest("/srv/rq", recorded)
