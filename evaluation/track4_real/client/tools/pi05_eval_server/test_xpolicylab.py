from unittest.mock import Mock

import numpy as np
import pytest

from tools.pi05_eval_server.xpolicylab import SonglingPi05Policy


def test_bad_observation_cannot_reuse_last_observation():
    adapter = Mock()
    pack = Mock(return_value=np.zeros(14))
    policy = SonglingPi05Policy(adapter, pack, Mock())
    rgb = np.zeros((2, 2, 3), dtype=np.uint8)
    obs = {
        "state": {},
        "instruction": "Fold the towel.",
        "vision": {name: {"color": rgb}
                   for name in ("cam_high", "cam_left_wrist", "cam_right_wrist")},
    }

    policy.update_obs(obs)
    with pytest.raises(ValueError, match="Missing XPolicyLab camera"):
        policy.update_obs({**obs, "vision": {}})
    with pytest.raises(ValueError, match="fresh update_obs"):
        policy.get_action()
    adapter.predict_rgb.assert_not_called()
