"""Restrict replay worker filesystem writes to its dedicated run and pod scratch."""

import ctypes
import errno
import json
import os
from pathlib import Path
import platform
import subprocess
import sys


class PathRule(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("access", ctypes.c_uint64), ("parent_fd", ctypes.c_int)]


def restrict(run):
    if platform.machine() != "x86_64":
        raise RuntimeError("Landlock syscall numbers are pinned for x86_64")
    libc = ctypes.CDLL(None, use_errno=True)

    def checked(function, *args):
        result = function(*args)
        if result < 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))
        return result

    abi = checked(libc.syscall, 444, 0, 0, 1)
    # WRITE_FILE and all directory mutations from the base ABI.
    rights = (1 << 1) | sum(1 << bit for bit in range(4, 13))
    if abi >= 2:
        rights |= 1 << 13  # REFER, cross-directory rename/link.
    if abi >= 3:
        rights |= 1 << 14  # TRUNCATE.
    attr = ctypes.c_uint64(rights)
    fd = checked(libc.syscall, 444, ctypes.byref(attr), ctypes.sizeof(attr), 0)
    try:
        for path in (run, "/tmp", "/dev", "/dev/shm", "/run", "/var/tmp", "/proc"):
            if not Path(path).exists():
                continue
            path_fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                # CUDA compat sets its helper thread name via /proc/self/task/<tid>/comm.
                # Child PIDs change, so permit writes to existing procfs entries only.
                allowed = (1 << 1) if path == "/proc" else rights
                rule = PathRule(allowed, path_fd)
                checked(libc.syscall, 445, fd, 1, ctypes.byref(rule), 0)
            finally:
                os.close(path_fd)
        checked(libc.prctl, 38, 1, 0, 0, 0)  # PR_SET_NO_NEW_PRIVS
        checked(libc.syscall, 446, fd, 0)
    finally:
        os.close(fd)
    return abi


def main():
    run, stage, read_only_probe = map(Path, sys.argv[1:4])
    stage.resolve().relative_to(run.resolve())
    if not stage.is_dir() or not read_only_probe.is_file():
        raise RuntimeError("Required replay mount is missing")

    def cuda_probe(environment, tracer=None):
        code = (
            "import ctypes,json; c=ctypes.CDLL('libcuda.so.1'); "
            "rc=c.cuInit(0); n=ctypes.c_int(); cr=c.cuDeviceGetCount(ctypes.byref(n)); "
            "v=ctypes.c_int(); vr=c.cuDriverGetVersion(ctypes.byref(v)); "
            "print(json.dumps(dict(init=rc,count_rc=cr,count=n.value,driver_rc=vr,driver=v.value)))"
        )
        command = [sys.executable, "-c", code]
        if tracer is not None:
            command = [
                str(tracer),
                "-f",
                "-e",
                "trace=%file,ioctl,connect",
                "-o",
                str(stage / "cuda_compatibility_strace.log"),
                *command,
            ]
        result = subprocess.run(command, text=True, capture_output=True, timeout=30, env=environment)
        return dict(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)

    def one_gpu(probe, minimum_driver=0):
        try:
            result = json.loads(probe["stdout"])
        except ValueError:
            return False
        return (
            probe["returncode"] == 0
            and result["init"] == result["count_rc"] == result["driver_rc"] == 0
            and result["count"] == 1
            and result["driver"] >= minimum_driver
        )

    scratch = stage / "worker_cache"
    scratch.mkdir(exist_ok=False)
    os.environ.update(CUDA_CACHE_PATH=str(scratch / "cuda"), XDG_CACHE_HOME=str(scratch / "xdg"))
    default_environment = dict(os.environ)
    default_environment.pop("CUDA_VISIBLE_DEVICES", None)
    before_cuda = cuda_probe(default_environment)
    request = stage / "preflight_request.json"
    frozen_environment = None
    before_frozen = None
    if request.exists():
        request_environment = json.loads(request.read_text())["environment"]
        frozen_environment = dict(default_environment, **request_environment)
        frozen_environment.pop("CUDA_VISIBLE_DEVICES", None)
        before_frozen = cuda_probe(frozen_environment)
    abi = restrict(run)
    # Opening without TRUNC or CREATE has no write side effect.
    try:
        fd = os.open(read_only_probe, os.O_WRONLY | os.O_CLOEXEC)
    except OSError as error:
        if error.errno not in {errno.EACCES, errno.EPERM, errno.EROFS}:
            raise
    else:
        os.close(fd)
        raise RuntimeError("Write to shared source was not denied")
    after_cuda = cuda_probe(default_environment)
    driver_profile = None
    if frozen_environment is not None:
        frozen_probe = cuda_probe(frozen_environment)
        driver_profile = dict(before_write_scope=before_frozen, frozen=frozen_probe, selected="frozen")
        if not one_gpu(frozen_probe, minimum_driver=12090):
            native_environment = dict(frozen_environment)
            native_environment["LD_LIBRARY_PATH"] = ":".join(
                part for part in frozen_environment["LD_LIBRARY_PATH"].split(":") if "cuda129-compat-a800" not in part
            )
            native_probe = cuda_probe(native_environment)
            driver_profile["without_compatibility_directory"] = native_probe
            if one_gpu(native_probe, minimum_driver=12090):
                driver_profile["selected"] = "platform_native"
                os.environ["DECISION_REPLAY_DRIVER_PROFILE"] = "platform_native"
            else:
                driver_profile["selected"] = None
                tracer = stage / "strace"
                if tracer.is_file():
                    driver_profile["trace_probe"] = cuda_probe(frozen_environment, tracer=tracer)
    with (stage / "worker_write_scope.json").open("x") as proof:
        json.dump(
            dict(
                landlock_abi=abi,
                outside_run_write_denied=True,
                cuda_before=before_cuda,
                cuda_after=after_cuda,
                driver_profile=driver_profile,
            ),
            proof,
            indent=2,
        )
    if not one_gpu(after_cuda) or (driver_profile is not None and driver_profile["selected"] is None):
        raise RuntimeError("CUDA probe failed under the replay write scope")
    command = sys.argv[4:]
    os.execv(command[0], command)


if __name__ == "__main__":
    main()
