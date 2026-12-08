from types import SimpleNamespace
from unittest.mock import patch

import pytest

from pyrualean_full.decision_replay import backend
from pyrualean_full.decision_replay.common import file_ref, read, write


@pytest.mark.parametrize("running,queued,allocated,expected", [(10, 0, 111, 27), (10, 5, 111, 27), (10, 5, 126, 15)])
def test_idle_capacity_does_not_double_count_pending_jobs(tmp_path, running, queued, allocated, expected):
    auth = tmp_path / "authorization.json"
    write(
        auth,
        dict(
            run_root=str(tmp_path),
            resource_policy="all_currently_idle",
            pool=backend.POOL,
            queue_id="queue-3dsm2cek7y6k",
        ),
    )
    write(tmp_path / "resource_capacity.json", dict(authorization=file_ref(auth)))
    raw = (
        "    capability:\n        acceleratorcardlist:\n"
        '            - acceleratorcount: "128"\n              acceleratortype: NVIDIA A800-SXM4-80GB\n'
        "    allocated:\n        acceleratorcardlist:\n"
        f'            - acceleratorcount: "{allocated}"\n              acceleratortype: NVIDIA A800-SXM4-80GB\n'
        "    runningjobs: 40\n"
    )
    live = [dict(status="Running")] * running + [dict(status="Created")] * queued
    with patch.object(backend.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout=raw, stderr="")):
        assert backend.refresh_idle_capacity(tmp_path, live) == expected
    assert backend.capacity(tmp_path) == expected
    config = read(tmp_path / "resource_capacity.json")
    config["effective_maximum_concurrent_A800_cards"] += 1
    (tmp_path / "resource_capacity.json").unlink()
    write(tmp_path / "resource_capacity.json", config)
    with pytest.raises(Exception, match="accounting mismatch"):
        backend.capacity(tmp_path)
