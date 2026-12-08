"""Child interpreter for e²RUA run_python: public evidence only, no processes or sockets.

Usage: python -I sandbox_child.py SPEC.json
An audit hook (cannot be removed once installed) restricts file opens to the
public observation directory, the agent workspace, the Python installation and
read-only system locations; writes only to the agent scratch/NOTES; process
creation, sockets and ctypes loading are refused.
"""

import json
import os
import sys

spec = json.load(open(sys.argv[1]))
READ = [os.path.realpath(p) for p in spec["read"]]
WRITE = [os.path.realpath(p) for p in spec["write"]]
SYSTEM = [os.path.realpath(p) for p in {sys.prefix, sys.base_prefix, sys.exec_prefix, os.path.dirname(os.__file__)}]
SYSTEM += ["/usr", "/lib", "/lib64", "/etc", "/proc", "/sys", "/dev", "/tmp", "/opt/conda", "/root/miniforge"]
BLOCKED = ("subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork", "os.forkpty",
           "socket.connect", "socket.bind", "socket.__new__", "ctypes.dlopen", "os.kill", "pty.spawn")


def _inside(path, roots):
    return any(path == r or path.startswith(r.rstrip("/") + "/") for r in roots)


def _hook(event, args):
    if event in BLOCKED or any(event.startswith(b) for b in BLOCKED):
        raise PermissionError(f"sandbox: {event} is not permitted")
    if event == "open":
        path, mode = args[0], args[1] if len(args) > 1 else "r"
        if isinstance(path, int):
            return
        real = os.path.realpath(os.fsdecode(path))
        writing = isinstance(mode, str) and any(c in mode for c in "wax+")
        if isinstance(mode, int):
            writing = bool(mode & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND))
        if writing:
            if not (_inside(real, WRITE) or real.startswith("/tmp/") or real == "/dev/null"):
                raise PermissionError(f"sandbox: write outside the agent scratch: {real}")
        elif not (_inside(real, READ) or _inside(real, WRITE) or _inside(real, SYSTEM)):
            raise PermissionError(f"sandbox: read outside public evidence: {real}")
    elif event in ("os.remove", "os.rename", "os.rmdir", "shutil.rmtree", "os.mkdir"):
        target = os.path.realpath(os.fsdecode(args[0]))
        if not (_inside(target, WRITE) or target.startswith("/tmp/")):
            raise PermissionError(f"sandbox: {event} outside the agent scratch")
    elif event in ("os.listdir", "os.scandir", "glob.glob"):
        target = args[0] if args else "."
        if isinstance(target, (str, bytes)):
            real = os.path.realpath(os.fsdecode(target))
            if not (_inside(real, READ) or _inside(real, WRITE) or _inside(real, SYSTEM)):
                raise PermissionError(f"sandbox: listing outside public evidence: {real}")


# Import heavy libraries before the hook so their own loaders are unaffected.
import numpy as np  # noqa: E402

try:
    import cv2  # noqa: F401,E402
except Exception:
    cv2 = None
from PIL import Image  # noqa: F401,E402

observation = {}
observation_path = None
images = {}
read_root = READ[0]
try:
    folders = sorted(d for d in os.listdir(read_root) if d.isdigit())
    if folders:
        observation_path = os.path.join(read_root, folders[-1], "observation.json")
        observation = json.load(open(observation_path))
        images = {i.get("camera"): i.get("path") for i in observation.get("images", [])}
except Exception:
    pass
cameras = (observation.get("public_measurements") or {}).get("cameras") or {}

sys.addaudithook(_hook)
namespace = dict(np=np, cv2=cv2, Image=Image, OBS=observation, IMAGES=images, CAMERAS=cameras,
                 OUT=spec["out"], OBSERVATION_PATH=observation_path, __name__="__main__", **spec.get("globals", {}))
exec(compile(spec["code"], "agent_code.py", "exec"), namespace)
