import pytest
from agentbench.runtime.experience import prepare_experience
from agentbench.storage import read_json


def test_owned_experience_only_changes_verified_version_and_relative_paths(tmp_path):
    source = tmp_path / "original/isaaclab.python.kit"
    source.parent.mkdir()
    text = '"isaacsim.asset.importer.urdf" = {version = "2.4.31", exact = true}\nfolders=["${app}","${app}/../source"]\n'
    source.write_text(text)
    extension = tmp_path / "extension.toml"
    extension.write_text('[package]\nversion = "2.4.30"\n')
    out = prepare_experience(source, extension, "2.4.30", tmp_path / "owned")
    assert source.read_text() == text
    assert 'version = "2.4.30"' in out.read_text()
    assert str(source.parent) in out.read_text()
    assert (
        read_json(out.parent / "compatibility.json")["upstream_installation_modified"]
        is False
    )


def test_unverified_version_fails_without_writing(tmp_path):
    source = tmp_path / "source.kit"
    source.write_text(
        '"isaacsim.asset.importer.urdf" = {version = "3.0", exact = true}'
    )
    extension = tmp_path / "extension.toml"
    extension.write_text('version = "2.4.30"')
    with pytest.raises(ValueError, match="Unverified"):
        prepare_experience(source, extension, "2.4.30", tmp_path / "owned")
    assert not (tmp_path / "owned").exists()
