"""Launch RoboQuiz track workflows using their native recipes and evaluators."""
from __future__ import annotations

import argparse
import subprocess
import sys

from . import track1, track2, track3, track4
from .common import Workflow


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    tracks = root.add_subparsers(dest="track", required=True)
    for track in (track1, track2, track3, track4):
        track.register(tracks)
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        args.handler(args, Workflow(args))
    except (ValueError, OSError) as exc:
        print(f"roboquiz: {exc}", file=sys.stderr)
        return 2
    except subprocess.CalledProcessError as exc:
        print(f"roboquiz: step failed with exit status {exc.returncode}; remaining steps skipped.", file=sys.stderr)
        return exc.returncode if exc.returncode > 0 else 128 - exc.returncode
    except KeyboardInterrupt:
        return 130
    return 0
