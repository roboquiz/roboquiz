from types import SimpleNamespace
from unittest.mock import patch

import pytest

from pyrualean_full.decision_replay.backend import platform_status


@pytest.mark.parametrize(
    "finished,pod,expected",
    [
        ('"2026-11-12T11:58:05Z"', "Stopped", "Terminated"),
        ('""', "Running", "Stopping"),
        ('"2026-11-12T11:58:05Z"', "Running", "Stopping"),
    ],
)
def test_manual_stop_only_releases_confirmed_terminal_jobs(finished, pod, expected):
    raw = (
        f"    status: ManualTermination\n    finishedat: {finished}\n          podstatus:\n            status: {pod}\n"
    )
    with patch("subprocess.run", return_value=SimpleNamespace(returncode=0, stdout=raw, stderr="")):
        status, retained = platform_status("job-example")
    assert status == expected
    assert retained == raw


@pytest.mark.parametrize("assigned,phase,restarts,expected", [
    ("false", "Stopped", 0, "Terminated"),
    ("true", "Stopped", 0, "Stopping"),
    ("false", "Running", 0, "Stopping"),
    ("false", "Stopped", 1, "Stopping"),
])
def test_stopped_pod_requires_device_release_and_no_restart(assigned, phase, restarts, expected):
    raw = (
        '    status: Stopping\n    finishedat: ""\n    enablefaulttolerance: false\n'
        f'        totalitems: 1\n                BAIDU_COM_DEVICE_ASSIGNED: "{assigned}"\n'
        f'            podphase: {phase}\n          restartcount: {restarts}\n'
        '          finishedat: "2026-11-12T23:03:08Z"\n'
    )
    with patch("subprocess.run", return_value=SimpleNamespace(returncode=0, stdout=raw, stderr="")):
        status, retained = platform_status("job-example")
    assert status == expected
    assert retained == raw
