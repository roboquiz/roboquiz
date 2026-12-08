"""Immutable manifests, small on-demand reads, and explicit integrity failures."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import uuid


class ReplayError(RuntimeError):
    """A qualification or integrity gap, never a policy failure."""


def require(value, message):
    if not value:
        raise ReplayError(message)


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    with Path(path).open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def object_sha(value):
    return digest(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode())


def file_ref(path):
    path = Path(path).absolute()
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return {"path": str(path), "sha256": h.hexdigest(), "bytes": path.stat().st_size}


def verify(item):
    actual = file_ref(item["path"])
    require(actual["sha256"] == item["sha256"], f"SHA mismatch: {item['path']}")
    size = item.get("bytes", item.get("byte_size"))
    require(size is None or actual["bytes"] == size, f"Size mismatch: {item['path']}")
    return actual


def references(value):
    if isinstance(value, dict):
        if isinstance(value.get("path"), str) and value.get("sha256"):
            yield value
        for child in value.values():
            yield from references(child)
    elif isinstance(value, list):
        for child in value:
            yield from references(child)


def write(path, value):
    path = Path(path)
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + ".writing_" + uuid.uuid4().hex)
    with temporary.open("x") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        # Publish a complete file exclusively. Never replace immutable evidence.
        os.link(temporary, path)
    finally:
        temporary.unlink()


def safe_id(value):
    require(bool(re.fullmatch(r"[A-Za-z0-9_.-]+", value)) and value not in (".", ".."), "Unsafe identity")
    return value


def code_identity():
    package = Path(__file__).parent
    repo = package.parents[1]
    paths = sorted(p for p in package.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    manifest = [{"name": str(p.relative_to(package)), **file_ref(p)} for p in paths]

    def git(*args):
        result = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=False)
        return result.stdout.strip() if result.returncode == 0 else None

    return freeze_code_identity(
        {
            "package_tree_sha256": object_sha([{k: v for k, v in x.items() if k != "path"} for x in manifest]),
            "files": manifest,
            "git_commit": git("rev-parse", "HEAD"),
            "git_branch": git("branch", "--show-current"),
            "package_status": git("status", "--porcelain", "--", str(package)),
        }
    )


def freeze_code_identity(identity):
    """Resolve code by bytes, preserving older committed code after a compatible repair."""
    root = Path("./runs/evaluation")
    root.mkdir(parents=True, exist_ok=True)
    manifest = identity["files"]
    tree = object_sha([{k: v for k, v in x.items() if k != "path"} for x in manifest])
    require(tree == identity["package_tree_sha256"], "Code manifest tree SHA mismatch")
    frozen = root / tree
    refs = []
    repo = Path(__file__).parents[2]
    with (root / ".freeze.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for item in manifest:
            name = Path(item["name"])
            require(not name.is_absolute() and ".." not in name.parts, "Unsafe code manifest path")
            target = frozen / name
            if not target.exists():
                source = Path(item["path"])
                data = source.read_bytes() if source.is_file() else b""
                if digest(data) != item["sha256"]:
                    commit = identity.get("git_commit")
                    require(commit and re.fullmatch(r"[0-9a-f]{40}", commit), "Missing historical code commit")
                    result = subprocess.run(
                        ["git", "-C", str(repo), "show", f"{commit}:pyrualean_full/decision_replay/{name}"],
                        capture_output=True,
                        check=False,
                    )
                    require(result.returncode == 0, f"Historical code unavailable: {name}")
                    data = result.stdout
                require(
                    digest(data) == item["sha256"] and len(data) == item["bytes"],
                    f"Historical code bytes differ: {name}",
                )
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as stream:
                    stream.write(data)
            verify({**item, "path": str(target)})
            refs.append({**item, "path": str(target)})
    return {**identity, "files": refs, "immutable_code_root": str(frozen)}


def load_case(release, case_id):
    root = Path(release)
    lock = read(root / "release.json")
    verify(lock["index"])
    index = read(root / "index.json")
    require(case_id in index, f"Unknown case: {case_id}")
    record = index[case_id]
    path = root / record["relative_path"]
    verify({**record, "path": str(path)})
    case = read(path)
    if (root / "publication.json").exists():
        publication = read(root / "publication.json")
        require(publication["release"] == file_ref(root / "release.json"), "Publication release differs")
        verify(publication["case_gaps"])
        case["source_integrity"] = read(publication["case_gaps"]["path"])[case_id]
        case["publication"] = file_ref(root / "publication.json")
    if (root / "physical_diagnostics_v1.json").exists():
        diagnostics = read(root / "physical_diagnostics_v1.json")
        require(diagnostics["release"] == file_ref(root / "release.json"), "Diagnostic extension release differs")
        verify(diagnostics["source"])
        case["historical_physical_diagnostic"] = diagnostics["cases"].get(case_id)
        case["physical_diagnostic_extension"] = file_ref(root / "physical_diagnostics_v1.json")
    return case, file_ref(path), file_ref(root / "release.json")
