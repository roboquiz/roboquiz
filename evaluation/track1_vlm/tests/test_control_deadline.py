"""CPU-only synthetic transports: never dispatch a provider API request."""

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import signal
import socket
import struct
import threading
import time

import pytest

from agentbench.calls import (
    ControlDeadlineExceeded,
    ControlHeartbeatTimeout,
    completion_with_control_deadline,
    defer_control_deadline,
)
from agentbench.config import ModelProfile
from agentbench.compat import load
from agentbench.models.client import ChatClient

pytestmark = pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="Unix timer required")


def deadline_call(fn, seconds=0.12, **kwargs):
    expires = time.monotonic() + seconds
    return completion_with_control_deadline(
        fn, remaining_seconds=lambda: expires - time.monotonic(), **kwargs
    )


@contextmanager
def local_server(mode):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            self.server.requests += 1
            if mode == "backoff":
                self.send_response(500)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"{}")
                self.wfile.flush()
                return
            self.send_response(500 if mode == "error_body" else 200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", "1000000")
            self.end_headers()
            fragment = b"x" if mode in ("partial_line", "error_body") else b": keepalive\n\n"
            try:
                while not self.server.stop.wait(0.01):
                    self.wfile.write(fragment)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                self.server.closed.set()
            finally:
                self.close_connection = True

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    server.requests = 0
    server.stop = threading.Event()
    server.closed = threading.Event()
    thread = threading.Thread(target=server.serve_forever, daemon=True, name="test-local-http")
    thread.start()
    try:
        yield server, f"http://127.0.0.1:{server.server_port}/v1"
    finally:
        server.stop.set()
        server.shutdown()
        server.server_close()
        thread.join(2)


def client_for(url, **kwargs):
    profile = ModelProfile(
        name="synthetic", model="synthetic-mimo", base_url=url, transport="sse",
        timeout_seconds=3600, retries=3, max_output_tokens=131072,
        reasoning_effort="high",
    )
    return ChatClient(profile, None, **kwargs)


@pytest.mark.parametrize("mode", ["keepalive", "partial_line", "error_body"])
def test_real_http_stream_has_absolute_budget_and_no_inference_worker(mode):
    before = {t.ident for t in threading.enumerate() if t.name.startswith("agentbench-inference")}
    with local_server(mode) as (server, url):
        client = client_for(url)
        original = client.profile.public()
        prepared = client.prepare([dict(role="user", content="synthetic test")])
        started = time.monotonic()
        with pytest.raises(ControlDeadlineExceeded):
            deadline_call(lambda: client.send(prepared))
        assert time.monotonic() - started < 1
        assert server.requests == 1  # Error-body expiry must not enter retry.
        assert client.profile.public() == original
        assert prepared.body["max_tokens"] == 131072
        assert prepared.body["reasoning_effort"] == "high"
        assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)
        assert server.closed.wait(1), "cancelled HTTP response remained open"
    after = {t.ident for t in threading.enumerate() if t.name.startswith("agentbench-inference")}
    assert after == before


def test_deadline_during_retry_backoff_is_not_an_extra_dispatch():
    with local_server("backoff") as (server, url):
        client = client_for(url, backoff=(10, 30, 90))
        prepared = client.prepare([dict(role="user", content="synthetic test")])
        with pytest.raises(ControlDeadlineExceeded):
            deadline_call(lambda: client.send(prepared))
        assert server.requests == 1


def test_deadline_runs_in_calling_thread_and_next_call_has_no_late_alarm():
    calling = threading.get_ident()
    with pytest.raises(ControlDeadlineExceeded):
        deadline_call(lambda: time.sleep(1), 0.025)
    assert deadline_call(lambda: threading.get_ident(), 0.1) == calling
    time.sleep(0.03)
    assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)


def test_immutable_publication_finishes_before_expiry_is_raised():
    published = []

    def infer():
        with defer_control_deadline():
            time.sleep(0.04)
            published.append("complete")
        pytest.fail("late publication must expire before any subsequent action")

    with pytest.raises(ControlDeadlineExceeded):
        deadline_call(infer, 0.015)
    assert published == ["complete"]


def test_publication_failure_remains_primary_and_timer_is_disarmed():
    def infer():
        with defer_control_deadline():
            time.sleep(0.03)
            raise ValueError("archive publication failed")

    with pytest.raises(ValueError, match="archive publication failed"):
        deadline_call(infer, 0.01)
    assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)


def test_heartbeat_stays_serial_and_cannot_be_reentered():
    calling = threading.get_ident()
    heartbeats = []

    def heartbeat():
        heartbeats.append(threading.get_ident())
        time.sleep(0.012)

    with pytest.raises(ControlDeadlineExceeded):
        deadline_call(
            lambda: time.sleep(1), 0.06, heartbeat=heartbeat,
            interval_seconds=0.005, heartbeat_timeout_seconds=0.05,
        )
    assert heartbeats and set(heartbeats) == {calling}


def test_heartbeat_timeout_closes_real_partial_rpc_and_does_not_wall_finish():
    protocol = load("hybrid_rollout.robodojo.robodojo_server.protocol")
    reader, writer = socket.socketpair()
    client = protocol.RPCClient.__new__(protocol.RPCClient)
    client.sock = reader
    requested = []
    release = threading.Event()

    def peer():
        requested.append(protocol.receive_packet(writer)["op"])
        writer.sendall(struct.pack("!I", 100) + b"xx")
        release.wait(1)

    worker = threading.Thread(target=peer)
    worker.start()
    try:
        with pytest.raises(ControlHeartbeatTimeout):
            deadline_call(
                lambda: time.sleep(1), 0.2, heartbeat=lambda: client.request("metadata"),
                interval_seconds=0.005, heartbeat_timeout_seconds=0.02,
            )
        assert requested == ["metadata"] and client.sock is None
        assert reader.fileno() == -1
        assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)
        assert deadline_call(lambda: "next-case", 0.03) == "next-case"
    finally:
        release.set()
        worker.join(1)
        client.close()
        writer.close()


def test_healthy_partial_metadata_finishes_before_wall_budget_stop():
    reader, writer = socket.socketpair()
    writer.sendall(b"partial")
    received = []
    timer = threading.Timer(0.035, lambda: writer.sendall(b"\n"))

    def metadata():
        data = b""
        while not data.endswith(b"\n"):
            data += reader.recv(1024)
        received.append(data)

    timer.start()
    try:
        with pytest.raises(ControlDeadlineExceeded):
            deadline_call(
                lambda: time.sleep(1), 0.02, heartbeat=metadata,
                interval_seconds=0.005, heartbeat_timeout_seconds=0.1,
            )
        assert received == [b"partial\n"]
    finally:
        timer.join(1)
        reader.close()
        writer.close()


def test_previous_signal_handler_is_restored_on_success_and_failure():
    previous = signal.getsignal(signal.SIGALRM)

    def sentinel(signum, frame):
        pytest.fail("unrelated handler should never run")

    signal.signal(signal.SIGALRM, sentinel)
    try:
        assert deadline_call(lambda: "ok") == "ok"
        assert signal.getsignal(signal.SIGALRM) is sentinel
        with pytest.raises(ControlDeadlineExceeded):
            deadline_call(lambda: time.sleep(1), 0.01)
        assert signal.getsignal(signal.SIGALRM) is sentinel
    finally:
        signal.signal(signal.SIGALRM, previous)


def test_existing_timer_or_nonmain_thread_is_rejected_before_dispatch():
    calls = []
    signal.setitimer(signal.ITIMER_REAL, 1)
    try:
        with pytest.raises(RuntimeError, match="active interval timer"):
            deadline_call(lambda: calls.append(1))
        assert signal.getitimer(signal.ITIMER_REAL)[0] > 0
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    errors = []

    def nonmain():
        try:
            deadline_call(lambda: calls.append(1))
        except RuntimeError as error:
            errors.append(str(error))

    worker = threading.Thread(target=nonmain)
    worker.start()
    worker.join(1)
    assert errors == ["Control deadline requires the main thread"] and calls == []


@pytest.mark.parametrize("timeout", [False, True])
def test_heartbeat_failure_inside_http_error_body_bypasses_retry_catch(timeout):
    def heartbeat():
        if timeout:
            time.sleep(1)
        else:
            raise ValueError("synthetic metadata failure")

    with local_server("error_body") as (server, url):
        client = client_for(url)
        prepared = client.prepare([dict(role="user", content="synthetic test")])
        failure = ControlHeartbeatTimeout if timeout else ValueError
        started = time.monotonic()
        with pytest.raises(failure):
            deadline_call(
                lambda: client.send(prepared), 0.2, heartbeat=heartbeat,
                interval_seconds=0.015, heartbeat_timeout_seconds=0.02,
            )
        assert time.monotonic() - started < 1
        assert server.requests == 1
        assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)
        assert server.closed.wait(1)
        assert deadline_call(lambda: "next-case", 0.03) == "next-case"
