"""Make an owned Kit experience for the installed, explicitly pinned URDF plugin.

Never edit an existing IsaacLab installation. Unknown version mismatches fail.
"""

from __future__ import annotations

import re
from pathlib import Path
from ..storage import file_sha, write_bytes_new, write_new


def prepare_experience(
    source: Path, extension: Path, target_version: str, output: Path
) -> Path:
    text = source.read_text()
    metadata = extension.read_text()
    installed = re.search(r'^version\s*=\s*"([^"]+)"', metadata, re.MULTILINE)
    dependency = re.compile(
        r'("isaacsim\.asset\.importer\.urdf"\s*=\s*\{version\s*=\s*")([^\"]+)(",\s*exact\s*=\s*true\})'
    )
    requested = dependency.search(text)
    if not installed or not requested or installed[1] != target_version:
        raise ValueError("Pinned URDF extension does not match the installed runtime")
    allowed = {("2.4.31", "2.4.30"), (target_version, target_version)}
    if (requested[2], target_version) not in allowed:
        raise ValueError("Unverified IsaacLab/URDF version combination")
    replacement = dependency.sub(lambda m: m[1] + target_version + m[3], text, count=1)
    # Moving an experience changes ${app}; preserve its original extension paths.
    replacement = replacement.replace("${app}", str(source.parent.resolve()))
    path = output / "agentbench.python.kit"
    write_bytes_new(path, replacement.encode())
    write_new(
        output / "compatibility.json",
        dict(
            source_experience=str(source),
            source_sha256=file_sha(source),
            installed_extension=str(extension),
            extension_sha256=file_sha(extension),
            source_urdf_version=requested[2],
            installed_urdf_version=target_version,
            owned_experience_sha256=file_sha(path),
            upstream_installation_modified=False,
        ),
    )
    return path
