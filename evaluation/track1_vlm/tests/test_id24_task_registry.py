"""Native dynamic registry pair contract, shared by all 38 ID24 locks."""
import hashlib
import importlib
from types import SimpleNamespace

import pytest

from agentbench.id24.runtime import ID24RuntimeError
from agentbench.runtime import id24_backend as backend, id24_rigid as rigid


@pytest.fixture
def native_registry(tmp_path, monkeypatch):
    # Match the real task_registry API and dynamic import path. The native
    # create_eval_env caller below must still be able to unpack (name, class).
    package = tmp_path / "id24_native_registry_fixture"
    (package / "tasks").mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "tasks/__init__.py").write_text("")
    (package / "tasks/build_tower.py").write_text("class build_tower:\n    pass\n")
    (package / "tasks/other.py").write_text("class other:\n    pass\n")
    (package / "task_registry.py").write_text(
        "import importlib\nimport importlib.util\n"
        "def load_task_class(task_name):\n"
        "    module_name = f'{__package__}.tasks.{task_name}'\n"
        "    if importlib.util.find_spec(module_name) is None:\n"
        "        raise ModuleNotFoundError(f'Could not resolve task {task_name!r}')\n"
        "    task_module = importlib.import_module(module_name)\n"
        "    if not hasattr(task_module, task_name):\n"
        "        raise ModuleNotFoundError(f'Could not resolve task class {task_name!r}')\n"
        "    return task_name, getattr(task_module, task_name)\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    import sys
    for name in list(sys.modules):
        if name == package.name or name.startswith(package.name + "."):
            monkeypatch.delitem(sys.modules, name)
    registry = importlib.import_module(package.name + ".task_registry")
    source = package / "tasks/build_tower.py"
    record = dict(task_name="build_tower", case_id="unibench-id24-v1/build_tower/ID1",
                  runtime={"task_source": dict(path=str(source), sha256=hashlib.sha256(source.read_bytes()).hexdigest())})
    monkeypatch.setattr(rigid, "rigid_launch_description", lambda record: {"task_program": None})
    yield registry, record, source
    for name in list(sys.modules):
        if name == package.name or name.startswith(package.name + "."):
            sys.modules.pop(name, None)


FAMILIES = ["native_rigid", "cloth", "fluid", "demonstration", "conveyor", "pack_small", "new7"]


@pytest.mark.parametrize("family", FAMILIES)
def test_native_create_eval_env_can_unpack_registry_pair(native_registry, family):
    registry, record, _ = native_registry
    expected = registry.load_task_class(record["task_name"])
    other = registry.load_task_class("other")
    case = dict(id24_record=record, id24_runtime={"binding": {"family": family}})
    backend.install_task_registry(registry, case)
    # This is the actual native eval_env.create_eval_env call contract.
    task_name, task_class = registry.load_task_class(record["task_name"])
    assert (task_name, task_class) == expected
    assert task_class().__class__ is expected[1]
    assert registry.load_task_class("other") == other
    with pytest.raises(ModuleNotFoundError, match="Could not resolve task"):
        registry.load_task_class("absent")
    with pytest.raises(ID24RuntimeError, match="registry_already_bound"):
        backend.install_task_registry(registry, case)


def test_rigid_case_program_replaces_only_class_in_native_pair(native_registry, monkeypatch):
    registry, record, _ = native_registry
    original_name, original_class = registry.load_task_class(record["task_name"])
    class Configured(original_class):
        pass
    calls = []
    def configure(base, task, program):
        calls.append((base, task, program))
        return Configured
    program = {"source_bound": True}
    monkeypatch.setattr(rigid, "rigid_launch_description", lambda record: {"task_program": program})
    monkeypatch.setattr(rigid, "_locked_module", lambda record, name: SimpleNamespace(configured_task_class=configure))
    rigid.install_rigid_task_registry(registry, record)
    assert registry.load_task_class(record["task_name"]) == (original_name, Configured)
    assert calls == [(original_class, original_name, program)]


@pytest.mark.parametrize("family", FAMILIES)
def test_imported_task_source_check_still_rejects_changes(native_registry, family):
    registry, record, source = native_registry
    registry.load_task_class(record["task_name"])
    backend.install_task_registry(registry, dict(id24_record=record, id24_runtime={"binding": {"family": family}}))
    source.write_text(source.read_text() + "# changed\n")
    with pytest.raises(ID24RuntimeError, match="imported_task_source_changed"):
        registry.load_task_class(record["task_name"])


@pytest.mark.parametrize("family", ["native_rigid", "new7", "pack_small"])
@pytest.mark.parametrize("bad_result", [None, ("wrong", object), ("build_tower", object()), ["build_tower", object], object])
def test_invalid_selected_registry_contract_fails_closed(native_registry, family, bad_result):
    registry, record, _ = native_registry
    registry.load_task_class = lambda name: bad_result
    backend.install_task_registry(registry, dict(id24_record=record, id24_runtime={"binding": {"family": family}}))
    with pytest.raises(ID24RuntimeError, match="native_registry_result_invalid"):
        registry.load_task_class(record["task_name"])
