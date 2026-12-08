"""Keep writable runtime assets outside this code repository (including symlinks)."""
import argparse
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def require_external_paths(*paths, repository=REPOSITORY_ROOT):
    repository = Path(repository).resolve()
    for value in paths:
        path = Path(value).expanduser().resolve()
        if path == repository or repository in path.parents:
            raise ValueError(f"Runtime assets must stay outside the code repository: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+")
    require_external_paths(*parser.parse_args().paths)
