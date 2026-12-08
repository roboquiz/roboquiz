from types import SimpleNamespace

import pytest

from agentbench.runtime.source_archive import archive_native_sources
from agentbench.storage import file_sha, read_json


def test_loaded_sources_are_archived_once_with_exact_bytes(tmp_path):
    native = tmp_path / "native"
    source = native / "task/selected.py"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"# source fixture\nanswer = 42\n")
    modules = [SimpleNamespace(__file__=str(source))] * 2 + [SimpleNamespace()]
    root = tmp_path / "episode"
    receipt = archive_native_sources(native, root, modules)
    archived = root / "private/native_source_archive/task/selected.py"
    assert archived.read_bytes() == source.read_bytes()
    assert receipt["python_source_sha256"] == {"task/selected.py": file_sha(source)}
    assert receipt["source_archive"]["task/selected.py"] == {
        "path": "private/native_source_archive/task/selected.py",
        "sha256": file_sha(archived),
    }
    assert read_json(root / "private/native_sources.json") == receipt


def test_external_compiled_and_symlink_sources_are_not_copied(tmp_path):
    native = tmp_path / "native"
    native.mkdir()
    outside = tmp_path / "external.py"
    outside.write_text("private_external = True\n")
    compiled = native / "compiled.so"
    compiled.write_bytes(b"binary")
    linked = native / "linked.py"
    linked.symlink_to(outside)
    real = native / "real.py"
    real.write_text("fixture = 1\n")
    linked_local = native / "alias.py"
    linked_local.symlink_to(real)
    directory_link = native / "alias_directory"
    directory_link.symlink_to(native, target_is_directory=True)
    modules = [
        SimpleNamespace(__file__=str(path))
        for path in [
            outside,
            compiled,
            linked,
            linked_local,
            directory_link / "real.py",
        ]
    ]
    root = tmp_path / "episode"
    receipt = archive_native_sources(native, root, modules)
    assert receipt["python_source_sha256"] == {}
    assert not (root / "private/native_source_archive").exists()


def test_evidence_archive_cannot_overwrite_an_existing_snapshot(tmp_path):
    native = tmp_path / "native"
    native.mkdir()
    source = native / "task.py"
    source.write_text("fixture = 1\n")
    root = tmp_path / "episode"
    modules = [SimpleNamespace(__file__=str(source))]
    archive_native_sources(native, root, modules)
    source.write_text("fixture = 2\n")
    with pytest.raises(FileExistsError):
        archive_native_sources(native, root, modules)
    assert (
        root / "private/native_source_archive/task.py"
    ).read_text() == "fixture = 1\n"
