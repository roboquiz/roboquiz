import threading

import pytest

from agentbench.calls import completion_with_heartbeat


def test_without_callback_keeps_original_calling_thread_and_one_dispatch():
    current = threading.get_ident()
    calls = []

    def infer():
        calls.append(threading.get_ident())
        return "first-answer"

    assert completion_with_heartbeat(infer) == "first-answer"
    assert calls == [current]


def test_slow_request_runs_once_and_metadata_heartbeat_is_serial_on_main_thread():
    current = threading.get_ident()
    released = threading.Event()
    finished = threading.Event()
    network_calls, heartbeats = [], []

    def infer():
        network_calls.append(threading.get_ident())
        assert released.wait(2)
        finished.set()
        return "first-answer"

    def heartbeat():
        heartbeats.append(threading.get_ident())
        if len(heartbeats) == 3:
            released.set()

    assert (
        completion_with_heartbeat(infer, heartbeat, interval_seconds=0.005)
        == "first-answer"
    )
    assert len(network_calls) == 1 and network_calls[0] != current
    assert heartbeats == [current] * 3
    assert finished.is_set()


@pytest.mark.parametrize("failure", [RuntimeError, TimeoutError])
def test_request_error_is_not_retried_or_mistaken_for_wait_timeout(failure):
    calls, heartbeats = [], []

    def infer():
        calls.append(1)
        raise failure("first-dispatch-failure")

    with pytest.raises(failure, match="first-dispatch-failure"):
        completion_with_heartbeat(
            infer, lambda: heartbeats.append(1), interval_seconds=0.1
        )
    assert calls == [1] and heartbeats == []


def test_failed_keepalive_joins_existing_request_before_cleanup_and_never_retries():
    release, finished = threading.Event(), threading.Event()
    calls, heartbeats = [], []

    def infer():
        calls.append(1)
        assert release.wait(2)
        finished.set()
        return "already-dispatched-answer"

    def heartbeat():
        heartbeats.append(1)
        release.set()
        raise RuntimeError("metadata-unavailable")

    with pytest.raises(RuntimeError, match="metadata-unavailable"):
        completion_with_heartbeat(infer, heartbeat, interval_seconds=0.005)
    assert finished.is_set() and calls == [1] and heartbeats == [1]


def test_heartbeat_failure_remains_primary_if_existing_request_also_fails():
    release, finished = threading.Event(), threading.Event()

    def infer():
        assert release.wait(2)
        finished.set()
        raise ValueError("network-also-failed")

    def heartbeat():
        release.set()
        raise RuntimeError("metadata-primary-failure")

    with pytest.raises(RuntimeError, match="metadata-primary-failure"):
        completion_with_heartbeat(infer, heartbeat, interval_seconds=0.005)
    assert finished.is_set()


@pytest.mark.parametrize("interval", [0, -1, True, float("nan"), float("inf")])
def test_invalid_heartbeat_interval_is_rejected_before_request_dispatch(interval):
    calls = []
    with pytest.raises(ValueError):
        completion_with_heartbeat(lambda: calls.append(1), lambda: None, interval)
    assert calls == []
