"""Private, byte-exact archive of the native Python modules actually loaded."""

from __future__ import annotations

from pathlib import Path

from ..storage import write_bytes_new, write_new


def archive_native_sources(native_root, episode_root, modules) -> dict:
    """Preserve predicate definitions, not just hashes of unavailable files.

    Only regular Python files reached inside the declared native source tree are
    included. Do not follow file or directory symlinks into unrelated sources.
    Config values are saved separately by the runtime; environment variables and
    arbitrary module globals are never inspected here.
    """
    native_root = Path(native_root).resolve(strict=True)
    episode_root = Path(episode_root)
    paths = set()
    for module in modules:
        filename = getattr(module, "__file__", None)
        if not isinstance(filename, str):
            continue
        path = Path(filename).absolute()
        if path.suffix != ".py" or not path.is_relative_to(native_root):
            continue
        relative = path.relative_to(native_root)
        if ".." in relative.parts or any(
            (native_root / Path(*relative.parts[:index])).is_symlink()
            for index in range(1, len(relative.parts) + 1)
        ):
            continue
        if not path.is_file():
            raise FileNotFoundError(f"Loaded native source is missing: {relative}")
        paths.add(path)
    sources, archive = {}, {}
    for path in sorted(paths):
        relative = path.relative_to(native_root).as_posix()
        output = Path("private/native_source_archive") / relative
        digest = write_bytes_new(episode_root / output, path.read_bytes())
        sources[relative] = digest
        archive[relative] = dict(path=output.as_posix(), sha256=digest)
    receipt = dict(
        schema="agentbench.native-source-archive.v1",
        native_root=str(native_root),
        python_source_sha256=sources,
        source_archive=archive,
        scope="native Python modules loaded before initial reset",
    )
    write_new(episode_root / "private/native_sources.json", receipt)
    return receipt
