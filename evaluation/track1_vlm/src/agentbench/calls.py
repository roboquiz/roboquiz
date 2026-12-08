"""One inference request with serialized, non-physical simulator keepalive."""

from concurrent.futures import ThreadPoolExecutor, TimeoutError as WaitTimeout
from contextlib import contextmanager
from contextvars import ContextVar
import math
import signal
import threading
import time


def completion_with_heartbeat(fn, heartbeat=None, interval_seconds=30):
    """Run fn once; keep every metadata heartbeat on the calling thread.

    fn must perform inference/transport only, never simulator RPC. If a heartbeat
    or inference fails, the same request is not retried. Join the finite-timeout
    inference worker before propagating failures so no request remains in the
    background while the caller closes or advances the simulator.
    """
    if heartbeat is None:
        return fn()
    if (
        not callable(heartbeat)
        or type(interval_seconds) not in (float, int)
        or not math.isfinite(interval_seconds)
        or interval_seconds <= 0
    ):
        raise ValueError("Heartbeat callback and positive finite interval are required")
    executor = ThreadPoolExecutor(
        max_workers=1, thread_name_prefix="agentbench-inference"
    )
    try:
        future = executor.submit(fn)
        while True:
            try:
                return future.result(timeout=interval_seconds)
            except WaitTimeout:
                # A transport TimeoutError is the completed request's failure,
                # not permission to heartbeat or send another request.
                if future.done():
                    return future.result()
                heartbeat()
    finally:
        executor.shutdown(wait=True, cancel_futures=False)


class ControlDeadlineExceeded(BaseException):
    """An episode's control clock expired; transport retries must not catch it."""


class ControlHeartbeatTimeout(RuntimeError):
    """A metadata heartbeat could not finish safely within its own deadline."""

    category = "control_heartbeat_timeout"


class _ControlHeartbeatFailed(BaseException):
    """Carry an RPC exception past transport's broad Exception retry handlers."""

    def __init__(self, error):
        self.error = error


_active_control_deadline = ContextVar("agentbench_control_deadline", default=None)


@contextmanager
def defer_control_deadline():
    """Publish one immutable archive receipt before checking control expiry."""
    deadline = _active_control_deadline.get()
    if deadline is None:
        yield
        return
    deadline.deferred += 1
    signal.setitimer(signal.ITIMER_REAL, 0)
    try:
        yield
    except BaseException:
        # Preserve the archive's primary failure; the helper disarms on unwind.
        deadline.deferred -= 1
        raise
    else:
        deadline.deferred -= 1
        if not deadline.deferred:
            deadline.arm()


class _ControlDeadline:
    def __init__(self, remaining_seconds, heartbeat, interval, heartbeat_timeout):
        self.remaining_seconds = remaining_seconds
        self.heartbeat = heartbeat
        self.interval = interval
        self.heartbeat_timeout = heartbeat_timeout
        self.next_heartbeat = time.monotonic() + interval
        self.in_heartbeat = False
        self.deferred = 0
        self.closed = False

    def remaining(self):
        remaining = self.remaining_seconds()
        if type(remaining) not in (int, float) or not math.isfinite(remaining):
            raise ValueError("Remaining control time must be finite")
        if remaining <= 0:
            raise ControlDeadlineExceeded()
        return remaining

    def arm(self):
        remaining = self.remaining()
        if self.heartbeat is not None:
            remaining = min(remaining, max(self.next_heartbeat - time.monotonic(), 1e-6))
        signal.setitimer(signal.ITIMER_REAL, max(remaining, 1e-6))

    def alarm(self, signum, frame):
        if self.closed:
            return
        if self.in_heartbeat:
            # Exception (not BaseException): RPC.request must close a partial
            # frame via its existing except Exception path. Never reuse it in
            # the normal wall-budget finish path.
            raise ControlHeartbeatTimeout("control metadata heartbeat exceeded deadline")
        if self.deferred:
            return
        self.remaining()
        if self.heartbeat is not None and time.monotonic() >= self.next_heartbeat:
            self.in_heartbeat = True
            signal.setitimer(signal.ITIMER_REAL, self.heartbeat_timeout)
            try:
                self.heartbeat()
            except Exception as error:
                # The RPC has already handled/closed its partial frame. Carry
                # its failure beyond HTTPError.read's broad except Exception,
                # then restore the original exception outside the transport.
                raise _ControlHeartbeatFailed(error) from None
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
                self.in_heartbeat = False
            self.next_heartbeat = time.monotonic() + self.interval
        self.arm()


def completion_with_control_deadline(
    fn,
    *,
    remaining_seconds,
    heartbeat=None,
    interval_seconds=30,
    heartbeat_timeout_seconds=5,
):
    """Run transport synchronously under the existing episode control clock.

    Only inference and its transport retries belong in fn, never physical RPC.
    Metadata heartbeats stay serialized on this main thread, finish within their
    own bound, and are never re-entered. A healthy heartbeat may defer control
    expiry by at most heartbeat_timeout_seconds; an incomplete heartbeat raises
    an ordinary exception so its RPC closes before episode infrastructure cleanup.
    Archive callbacks can use defer_control_deadline for atomic publication.
    The legacy threaded helper above is deliberately unchanged.
    """
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("Control deadline requires the main thread")
    if not all(hasattr(signal, name) for name in ("SIGALRM", "ITIMER_REAL", "setitimer")):
        raise RuntimeError("Control deadline requires Unix interval timers")
    if not callable(fn) or not callable(remaining_seconds):
        raise ValueError("Inference and remaining control time must be callable")
    if heartbeat is not None and not callable(heartbeat):
        raise ValueError("Heartbeat must be callable")
    for value in (interval_seconds, heartbeat_timeout_seconds):
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError("Heartbeat intervals must be positive and finite")
    if _active_control_deadline.get() is not None or any(signal.getitimer(signal.ITIMER_REAL)):
        raise RuntimeError("Control deadline cannot share an active interval timer")
    deadline = _ControlDeadline(
        remaining_seconds, heartbeat, interval_seconds, heartbeat_timeout_seconds
    )
    previous_handler = signal.getsignal(signal.SIGALRM)
    token = _active_control_deadline.set(deadline)
    try:
        signal.signal(signal.SIGALRM, deadline.alarm)
        deadline.arm()  # Expired budgets never dispatch a request.
        try:
            result = fn()
        except _ControlHeartbeatFailed as failure:
            raise failure.error from None
        deadline.remaining()  # A complete but late reply cannot execute a tool.
        return result
    finally:
        deadline.closed = True
        try:
            signal.setitimer(signal.ITIMER_REAL, 0)
        finally:
            try:
                signal.signal(signal.SIGALRM, previous_handler)
            finally:
                _active_control_deadline.reset(token)
