"""Single trial XPolicyLab transport for the dual-arm Songling Pi0.5 policy."""

from pathlib import Path
import sys


_ROBOT_DIMS = {"arm_dim": [6, 6], "ee_dim": [1, 1]}
_CAMERA_NAMES = {
    "head_camera": ("cam_high", "head_camera"),
    "left_wrist_camera": ("cam_left_wrist", "left_wrist_camera"),
    "right_wrist_camera": ("cam_right_wrist", "right_wrist_camera"),
}


class SonglingPi05Policy:
    def __init__(self, adapter, pack_robot_state, unpack_robot_state):
        self._adapter = adapter
        self._pack_robot_state = pack_robot_state
        self._unpack_robot_state = unpack_robot_state
        self._observation = None

    def reset(self):
        self._observation = None
        self._adapter.reset()

    def update_obs(self, obs):
        # Drop the previous input before validation so a failed update cannot
        # be followed by inference on a stale observation.
        self._observation = None
        state = self._pack_robot_state(obs, "joint", _ROBOT_DIMS)
        vision = obs["vision"]
        images = {}
        for key, aliases in _CAMERA_NAMES.items():
            name = next((alias for alias in aliases if alias in vision), None)
            if name is None:
                raise ValueError(f"Missing XPolicyLab camera {key}")
            camera = vision[name]
            if isinstance(camera, dict):
                camera = camera.get("color", camera.get("rgb"))
            images[key] = camera
        self._observation = state, images, obs["instruction"]

    def get_action(self):
        if self._observation is None:
            raise ValueError("XPolicyLab requires one fresh update_obs before each get_action")
        observation, self._observation = self._observation, None
        actions = self._adapter.predict_rgb(*observation)
        return self._unpack_robot_state(actions, "joint", _ROBOT_DIMS)


async def serve_xpolicylab(adapter, host, port):
    root = Path(__file__).resolve().parents[5]
    common = root / "baselines" / "policies" / "common"
    sys.path.insert(0, str(common))
    from client_server.ws.model_server import PolicyServer, PolicyServerConfig
    from XPolicyLab.utils.process_data import pack_robot_state, unpack_robot_state

    policy = SonglingPi05Policy(adapter, pack_robot_state, unpack_robot_state)
    server = PolicyServer(policy, PolicyServerConfig(host=host, port=port))
    await server.serve_forever()
