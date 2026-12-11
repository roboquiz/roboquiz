"""Shared path resolution, argument validation, and subprocess execution."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
POLICIES = ROOT / "baselines/policies"


def task_ids():
    registry = ROOT / "configs/tasks/tasks_24.json"
    return tuple(task["id"] for task in json.loads(registry.read_text())["tasks"])


def absolute(p):
    return Path(p).expanduser().absolute()


def location(value, key, fallback):
    return absolute(value or os.environ.get(key) or fallback)


def python_bin(value):
    # Preserve the venv's name even if its executable is a symlink.
    return str(absolute(value)) if "/" in value else shutil.which(value) or value


def pythonpath(*paths):
    return os.pathsep.join([*map(str, paths), *filter(None, [os.environ.get("PYTHONPATH")])])


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def gpu_list(value):
    if not re.fullmatch(r"[0-9]+(,[0-9]+)*", value) or len(set(map(int, value.split(",")))) != len(value.split(",")):
        raise argparse.ArgumentTypeError("expected distinct GPU IDs, e.g. 0,1,2,3")
    return value


def gpu_id(value):
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError("GPU ID must be nonnegative")
    return n


def slug(value):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", value):
        raise argparse.ArgumentTypeError("expected a name using letters, digits, ., _ or -")
    return value


def websocket(value):
    try:
        url = urlsplit(value)
        if url.scheme in {"ws", "wss"} and url.hostname and (url.port is None or url.port > 0):
            return value
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("expected a ws:// or wss:// URL")


class Workflow:
    def __init__(self, args):
        self.preview = args.dry_run
        self.data = location(getattr(args, "data_root", None), "ROBOQUIZ_DATA_ROOT", ROOT / "data/roboquiz")

    def require(self, path, hint, *, directory=False):
        if not self.preview and not (path.is_dir() if directory else path.is_file()):
            raise ValueError(f"Missing {path}. {hint}")

    def fresh(self, path):
        if not self.preview and path.exists():
            raise ValueError(f"Output already exists: {path}. Choose a new --work-dir.")

    def command(self, label, args, cwd, env):
        args = list(map(str, args))
        print(f"\n[{label}] (cwd: {cwd})", flush=True)
        assignments = [f"{key}={shlex.quote(value)}" for key, value in env.items()]
        print(" ".join([*assignments, shlex.join(args)]), flush=True)
        return args

    def run(self, label, *args, cwd=ROOT, env=None):
        env = env or {}
        args = self.command(label, args, cwd, env)
        if not self.preview:
            subprocess.run(args, cwd=cwd, env=os.environ | env, check=True)


def add_track(tracks, key, description, handler):
    track = tracks.add_parser(key, help=description, description=description)
    track.set_defaults(handler=handler)
    return track.add_subparsers(dest="action", required=True)


def add_action(actions, name, description, *, data=True, aliases=()):
    action = actions.add_parser(name, help=description, description=description, aliases=aliases)
    action.add_argument("--dry-run", action="store_true", help="Print the planned commands without starting them.")
    if data:
        action.add_argument("--data-root", help="Downloaded RoboQuiz root (default: $ROBOQUIZ_DATA_ROOT or data/roboquiz).")
    return action
