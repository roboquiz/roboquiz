"""Path and reproducibility setup, without modifying the shared fastunidit tree."""
import os
import hashlib
import re
import sys
from pathlib import Path

EXPECTED_SOURCE_COMMIT = "61612d66d810b6ceba7407e9034b7b91e01928c7"
EXPECTED_FRAMEWORK_COMMIT = "505041197b257b5bace2405415a3f3d5512fc94d"


def integration_provenance():
    """Record only small, allowlisted code files; never credentials or assets."""
    directory = Path(__file__).resolve().parent
    repository = directory.parents[1]
    metadata_files = {"dependencies.json", "requirements.txt", "environment.observed.txt"}
    files = sorted(path for path in directory.iterdir()
                   if path.is_file() and (path.suffix in (".py", ".sh") or path.name in metadata_files))
    try:
        revision = source_commit(repository)
    except (FileNotFoundError, ValueError):
        revision = None  # A source export has no .git; file hashes still identify it.
    return {"repository_commit": revision,
            "files_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                             for path in files}}


def source_commit(directory):
    """Read HEAD without a Git executable (prepared snapshots use detached HEAD).

    Also support ordinary loose/packed refs and .git files used by submodules
    and worktrees. Missing/unsupported metadata is an error, never an assumed
    expected revision. This checks revision identity, not working-tree dirtiness,
    matching the previous `git rev-parse HEAD` contract.
    """
    root = Path(directory).resolve()
    git_dir = root / ".git"
    if git_dir.is_file():
        pointer = git_dir.read_text().strip()
        if not pointer.startswith("gitdir: "):
            raise ValueError(f"Invalid .git pointer at {git_dir}")
        git_dir = (root / pointer.removeprefix("gitdir: ")).resolve()
    if not (git_dir / "HEAD").is_file():
        raise FileNotFoundError(f"Missing Git HEAD metadata at {git_dir}; use the prepared source snapshot")
    common_dir = git_dir
    if (git_dir / "commondir").is_file():
        common_dir = (git_dir / (git_dir / "commondir").read_text().strip()).resolve()
    value = (git_dir / "HEAD").read_text().strip()
    visited = set()
    while value.startswith("ref: "):
        ref = value.removeprefix("ref: ")
        if not ref.startswith("refs/") or ".." in Path(ref).parts or ref in visited or len(visited) >= 32:
            raise ValueError(f"Invalid/cyclic Git HEAD reference at {root}: {ref}")
        visited.add(ref)
        for base in dict.fromkeys((git_dir, common_dir)):
            if (base / ref).is_file():
                value = (base / ref).read_text().strip()
                break
        else:
            packed = common_dir / "packed-refs"
            matches = [line.split()[0] for line in packed.read_text().splitlines()
                       if len(line.split()) == 2 and line.split()[1] == ref] if packed.is_file() else []
            if len(matches) != 1:
                raise ValueError(f"Unresolved Git HEAD reference at {root}: {ref}; use the prepared detached snapshot")
            value = matches[0]
    if not re.fullmatch(r"[0-9a-fA-F]{40}|[0-9a-fA-F]{64}", value):
        raise ValueError(f"Invalid Git HEAD object ID at {root}")
    return value.lower()


def configure(source):
    root = Path(source).resolve()
    if not (root / "cosmos_integration/model.py").is_file():
        raise FileNotFoundError(f"Not a fastunidit checkout: {root}")
    for directory, expected in ((root, EXPECTED_SOURCE_COMMIT),
                                 (root/"third_party/cosmos-framework", EXPECTED_FRAMEWORK_COMMIT)):
        actual = source_commit(directory)
        if actual != expected and os.environ.get("COSMOS_ALLOW_SOURCE_MISMATCH") != "1":
            raise ValueError(f"Unvalidated source revision at {directory}: {actual}; expected {expected}")
    sys.dont_write_bytecode = True
    for directory in (root, root / "third_party/cosmos-framework"):
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("COSMOS_ALLOW_TRAIN_DENSE_SINGLE_SAMPLE", "1")
    return root
