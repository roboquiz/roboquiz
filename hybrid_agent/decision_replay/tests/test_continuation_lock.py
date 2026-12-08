"""Paid continuation requests must have only one concurrent mailbox consumer."""
from concurrent.futures import ThreadPoolExecutor
import threading

from pyrualean_full.decision_replay import campaign_continuation


def test_concurrent_consumers_do_not_duplicate_request(tmp_path, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    calls = []

    def consume(stage):
        calls.append(stage)
        entered.set()
        assert release.wait(5)
        return {"status": "continued"}

    monkeypatch.setattr(campaign_continuation, "_service_unlocked", consume)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(campaign_continuation.service, tmp_path)
        assert entered.wait(5)
        try:
            second = pool.submit(campaign_continuation.service, tmp_path).result(timeout=5)
            assert second == {"status": "continuation_service_busy"}
            assert calls == [tmp_path]
        finally:
            release.set()
        assert first.result(timeout=5) == {"status": "continued"}


def test_consumer_exception_releases_lock(tmp_path, monkeypatch):
    def broken(stage):
        raise ValueError("preserved failure")

    monkeypatch.setattr(campaign_continuation, "_service_unlocked", broken)
    import pytest

    with pytest.raises(ValueError, match="preserved failure"):
        campaign_continuation.service(tmp_path)
    monkeypatch.setattr(campaign_continuation, "_service_unlocked", lambda stage: {"status": "continued"})
    assert campaign_continuation.service(tmp_path) == {"status": "continued"}
