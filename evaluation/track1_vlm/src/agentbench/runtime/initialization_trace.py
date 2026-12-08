"""Scoped diagnostics for native environment creation/reset only.

No profiling hook, stdout redirection, reward change, or extra native call is
performed. Timed faulthandler dumps and instance wrappers end with the scope.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import faulthandler
from functools import wraps
import inspect
import json
import math
from pathlib import Path
import threading
import time

_TIMER_OWNER = threading.Lock()


class ScopedInitializationTrace:
    def __init__(
        self,
        ndjson_path: Path,
        stack_path: Path,
        *,
        interval_seconds: float = 120,
    ):
        if (
            isinstance(interval_seconds, bool)
            or not isinstance(interval_seconds, (int, float))
            or not math.isfinite(interval_seconds)
            or interval_seconds <= 0
        ):
            raise ValueError("Initialization dump interval must be positive and finite")
        self.ndjson_path = Path(ndjson_path)
        self.stack_path = Path(stack_path)
        if self.ndjson_path.resolve() == self.stack_path.resolve():
            raise ValueError("Trace events and faulthandler need independent files")
        self.interval_seconds = float(interval_seconds)
        self.active = False
        self._events = self._stacks = None
        self._timer_armed = False
        self._owns_timer_lock = False
        self._installed = []
        self._keys = set()
        self._sequence = 0
        self._calls = 0
        self._write_lock = threading.RLock()
        self._local = threading.local()
        self.diagnostic_errors = []

    def _event(self, event: str, **fields):
        # A failed diagnostic write must not change a native return/exception.
        try:
            with self._write_lock:
                self._sequence += 1
                row = {
                    "sequence": self._sequence,
                    "utc": datetime.now(timezone.utc).isoformat(),
                    "monotonic_seconds": time.monotonic(),
                    "thread_id": threading.get_ident(),
                    "event": event,
                    **fields,
                }
                self._events.write(json.dumps(row, sort_keys=True) + "\n")
                self._events.flush()
        except Exception as error:
            self.diagnostic_errors.append(type(error).__name__)

    def __enter__(self):
        if self.active:
            raise RuntimeError("Initialization trace is already active")
        if not _TIMER_OWNER.acquire(blocking=False):
            raise RuntimeError("Another initialization trace owns the process timer")
        self._owns_timer_lock = True
        try:
            self.ndjson_path.parent.mkdir(parents=True, exist_ok=True)
            self.stack_path.parent.mkdir(parents=True, exist_ok=True)
            self._events = self.ndjson_path.open("x", encoding="utf-8")
            self._stacks = self.stack_path.open("xb", buffering=0)
            self.active = True
            self._event("scope.enter", interval_seconds=self.interval_seconds)
            faulthandler.dump_traceback_later(
                self.interval_seconds,
                repeat=True,
                file=self._stacks,
                exit=False,
            )
            self._timer_armed = True
            return self
        except BaseException:
            self._cleanup()
            raise

    def _cleanup(self):
        # Cleanup is best-effort and cannot replace a native initialization error.
        if self._timer_armed:
            try:
                faulthandler.cancel_dump_traceback_later()
            except Exception as error:
                self.diagnostic_errors.append(type(error).__name__)
                self._event(
                    "diagnostic.cancel_error", exception_type=type(error).__name__
                )
            finally:
                self._timer_armed = False
        for obj, name, had_own, original_own, wrapper in reversed(self._installed):
            try:
                # Preserve an unrelated explicit replacement made by its owner.
                if getattr(obj, name) is not wrapper:
                    self._event("diagnostic.restore_skipped", method=name)
                    continue
                if had_own:
                    setattr(obj, name, original_own)
                else:
                    delattr(obj, name)
            except Exception as error:
                self.diagnostic_errors.append(type(error).__name__)
                self._event(
                    "diagnostic.restore_error",
                    method=name,
                    exception_type=type(error).__name__,
                )
        self._installed.clear()
        self._keys.clear()
        self.active = False
        for handle in (self._stacks, self._events):
            if handle is not None:
                try:
                    handle.close()
                except Exception as error:
                    self.diagnostic_errors.append(type(error).__name__)
        self._stacks = self._events = None
        if self._owns_timer_lock:
            _TIMER_OWNER.release()
            self._owns_timer_lock = False

    def __exit__(self, exc_type, exc, traceback):
        self._event(
            "scope.error" if exc_type else "scope.exit",
            exception_type=exc_type.__name__ if exc_type else None,
        )
        self._cleanup()
        return False

    @contextmanager
    def stage(self, label: str):
        """Record a block without wrapping/altering its operation."""
        if not self.active:
            raise RuntimeError("Initialization stage requires an active trace")
        with self._write_lock:
            self._calls += 1
            call_id = self._calls
        depth = getattr(self._local, "depth", 0)
        self._local.depth = depth + 1
        start = time.monotonic()
        self._event("enter", label=label, call_id=call_id, depth=depth)
        try:
            yield
        except BaseException as error:
            self._event(
                "error",
                label=label,
                call_id=call_id,
                depth=depth,
                elapsed_seconds=time.monotonic() - start,
                exception_type=type(error).__name__,
            )
            raise
        else:
            self._event(
                "exit",
                label=label,
                call_id=call_id,
                depth=depth,
                elapsed_seconds=time.monotonic() - start,
            )
        finally:
            self._local.depth = depth

    def wrap_method(self, obj, name: str, *, label: str | None = None):
        """Wrap one declared instance method, preserving its signature and calls."""
        if not self.active:
            raise RuntimeError("Methods may only be installed in an active trace")
        key = (id(obj), name)
        if key in self._keys:
            return
        original = getattr(obj, name)
        if not callable(original):
            raise TypeError("Initialization trace target must be callable")
        if not hasattr(obj, "__dict__"):
            raise TypeError("Only native Python instance methods may be traced")
        had_own = name in vars(obj)
        original_own = vars(obj).get(name)
        stage_label = label or f"{type(obj).__name__}.{name}"

        @wraps(original)
        def traced(*args, **kwargs):
            if not self.active:
                return original(*args, **kwargs)
            with self.stage(stage_label):
                return original(*args, **kwargs)

        # Bound original methods have already consumed self; the instance overlay
        # intentionally remains a plain callable, so arguments are untouched.
        traced.__signature__ = inspect.signature(original)
        setattr(obj, name, traced)
        self._installed.append((obj, name, had_own, original_own, traced))
        self._keys.add(key)
        self._event("method.installed", label=stage_label)

    def install_native(self, env):
        """Only the source-verified native initialization/settling/render methods."""
        declarations = [
            (env, "env", ("reset", "setup_scene", "sim_step", "render")),
            (
                getattr(env, "scene_manager", None),
                "scene_manager",
                (
                    "reload_scene",
                    "reload_envs",
                    "apply_saved_poses",
                    "reload_env_scene",
                ),
            ),
        ]
        scene = getattr(env, "scene_manager", None)
        declarations.append(
            (
                getattr(scene, "layout_manager", None),
                "layout_manager",
                ("check_layout_stability",),
            )
        )
        installed = []
        for obj, prefix, methods in declarations:
            if obj is None:
                continue
            for name in methods:
                if callable(getattr(obj, name, None)):
                    self.wrap_method(obj, name, label=f"{prefix}.{name}")
                    installed.append(f"{prefix}.{name}")
        return installed
