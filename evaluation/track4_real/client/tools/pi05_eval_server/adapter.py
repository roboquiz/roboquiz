"""Pi0.5 RoboMIND real3 policy -> absolute Piper joint14.

The training reader, not an ALOHA/old Domino adapter, defines this contract:
  state/action16 = [left6, zero, left_grip_m, right6, zero, right_grip_m].
  joint actions are deltas from the SAME observed puppet state for the entire
  chunk; grippers are absolute physical metres. Official OpenPI inference
  handles normalization and its configured inverse transforms. This adapter
  restores deltas only when the official output chain has not already done so.

There is no ROS/CAN dependency and no hardware action in this module.
"""
from __future__ import annotations

import base64
import copy
import dataclasses
import hashlib
import io
import json
from pathlib import Path
import sys
from typing import Any, Mapping

import numpy as np
from PIL import Image


CONFIG_NAME = "pi05_robomind_real3_full"
NORMALIZATION_ASSET_IDS = ("robomind_real3_train1500", "robomind_songling3")
ROBOT_PREFIX = "Agilex dual-arm robot. "
IMAGE_MAP = {
    "head_camera": "base_0_rgb",
    "left_wrist_camera": "left_wrist_0_rgb",
    "right_wrist_camera": "right_wrist_0_rgb",
}
# The installed Piper SDK 0.6.1 piper_param_manager.py joint defaults.
# Gripper 0..0.08 m follows this robot's existing ROS and evaluation contract.
LOWER = np.array([-2.6179, 0., -2.967, -1.745, -1.22, -2.09439, 0.] * 2, dtype=np.float64)
UPPER = np.array([2.6179, 3.14, 0., 1.745, 1.22, 2.09439, .08] * 2, dtype=np.float64)
JOINT_MASK16 = [True] * 7 + [False] + [True] * 7 + [False]
WIRE_INDICES = list(range(6)) + [7] + list(range(8, 14)) + [15]
WIRE_NAMES = ["left_j"+str(i) for i in range(1, 7)] + ["left_gripper"] + ["right_j"+str(i) for i in range(1, 7)] + ["right_gripper"]


def state14_to_canonical16(value: Any) -> np.ndarray:
    state = np.asarray(value, dtype=np.float32)
    if state.shape != (14,) or not np.isfinite(state).all():
        raise ValueError("Pi05 expects exactly 14 finite Piper state values")
    if not (0 <= state[6] <= .08 and 0 <= state[13] <= .08):
        raise ValueError("Piper observed grippers must be physical metres in [0, 0.08]")
    output = np.zeros(16, dtype=np.float32)
    output[WIRE_INDICES] = state
    return output


def _decode_rgb(value: Any, name: str) -> np.ndarray:
    if not isinstance(value, str) or not value:
        raise ValueError("Missing base64 image: " + name)
    try:
        raw = base64.b64decode(value, validate=True)
        with Image.open(io.BytesIO(raw)) as image:
            image.load()
            return np.array(image.convert("RGB"), dtype=np.uint8)
    except Exception as exc:
        raise ValueError("Invalid encoded image: " + name) from exc


def prepare_observation(payload: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    if not isinstance(payload, Mapping):
        raise ValueError("Observation must be a mapping")
    prompt = payload.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("A nonempty exact evaluation prompt is required")
    images = payload.get("images")
    if not isinstance(images, Mapping):
        raise ValueError("Three RGB camera images are required")
    rgb = {source: _decode_rgb(images.get(source), source) for source in IMAGE_MAP}
    return prepare_rgb_observation(payload.get("state"), rgb, prompt)


def prepare_rgb_observation(state, images, prompt):
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("A nonempty exact evaluation prompt is required")
    model_prompt = prompt if prompt.startswith(ROBOT_PREFIX) else ROBOT_PREFIX + prompt
    rgb = {}
    for source, target in IMAGE_MAP.items():
        image = np.asarray(images[source])
        if image.ndim != 3 or image.shape[-1] != 3 or not image.size or image.dtype != np.uint8:
            raise ValueError(f"{source} must be an HWC uint8 RGB image")
        rgb[target] = image
    observation = {
        "state": state14_to_canonical16(state),
        "image": rgb,
        "image_mask": {target: np.bool_(True) for target in IMAGE_MAP.values()},
        "prompt": model_prompt,
    }
    return observation, {"inputPrompt": prompt, "modelPrompt": model_prompt}


def outputs_are_absolute(data_outputs: Any, model_outputs: Any = ()) -> bool:
    """Validate the official transform contract instead of guessing deltas."""
    if model_outputs:
        raise ValueError("Unexpected Pi05 model output transforms; review action semantics")
    if not data_outputs:
        return False
    if len(data_outputs) != 1 or type(data_outputs[0]).__name__ != "AbsoluteActions":
        raise ValueError("Unexpected real3 data output transforms; review action semantics")
    mask = list(getattr(data_outputs[0], "mask", []))
    if mask != JOINT_MASK16:
        raise ValueError("Official AbsoluteActions mask does not match canonical joint16")
    return True


def canonical_actions_to_joint14(actions: Any, state16: np.ndarray, *, official_absolute: bool) -> tuple[np.ndarray, dict[str, Any]]:
    values = np.asarray(actions, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] not in (16, 32) or not np.isfinite(values).all():
        raise ValueError("Pi05 must return a nonempty finite [T,16] or padded [T,32] action chunk")
    state = np.asarray(state16, dtype=np.float64)
    if state.shape != (16,) or not np.isfinite(state).all():
        raise ValueError("Invalid canonical observation state")
    canonical = values[:, :16].copy()
    if not official_absolute:
        mask = np.asarray(JOINT_MASK16)
        canonical[:, mask] += state[None, mask]  # Fixed observation, never cumsum.
    raw_wire = canonical[:, WIRE_INDICES]
    bounded = np.clip(raw_wire, LOWER, UPPER)
    indices = np.argwhere(raw_wire != bounded)
    entries = [{"step": int(t), "index": int(i), "name": WIRE_NAMES[i],
                "raw": float(raw_wire[t, i]), "clipped": float(bounded[t, i])}
               for t, i in indices]
    details = {
        "jointReconstruction": "official_absolute_output" if official_absolute else "delta_plus_observation_once",
        "gripperSemantics": "absolute_master_position_metres",
        "modelActionShape": list(values.shape), "wireActionShape": list(bounded.shape),
        "discardedCanonicalSlots": [6, 14], "discardedModelPaddingSlots": list(range(16, values.shape[1])),
        "clipping": {"applied": bool(len(indices)), "valueCount": int(len(indices)),
                     "stepCount": len(set(int(row[0]) for row in indices)),
                     "maxAbsoluteChange": float(np.max(np.abs(raw_wire-bounded))), "entries": entries},
    }
    return bounded.astype(np.float32), details


def configure_checkpoint_assets(train_config, checkpoint_path: Path, asset_id: str | None = None):
    """Keep normalization and the official policy loader on the same training asset.

    Songling-only training reuses the model config name but overrides its asset
    ID. Never substitute another statistics file just because it is available.
    """
    selected_id = train_config.data.assets.asset_id if asset_id is None else asset_id
    if selected_id not in NORMALIZATION_ASSET_IDS:
        raise ValueError("Unreviewed Pi05 normalization asset ID: " + str(selected_id))
    norm_file = checkpoint_path / "assets" / selected_id / "norm_stats.json"
    norm_payload = json.loads(norm_file.read_text())
    for key in ("state", "actions"):
        stats = norm_payload.get("norm_stats", {}).get(key, {})
        for statistic in ("mean", "std", "q01", "q99"):
            value = np.asarray(stats.get(statistic), dtype=np.float64)
            if value.shape != (16,) or not np.isfinite(value).all():
                raise ValueError("Checkpoint normalization must contain finite real3 16-D " + key + "." + statistic)
    assets = dataclasses.replace(train_config.data.assets,
                                 assets_dir=str(checkpoint_path / "assets"), asset_id=selected_id)
    train_config = dataclasses.replace(train_config, data=dataclasses.replace(train_config.data, assets=assets))
    return train_config, norm_file


class Pi05Adapter:
    def __init__(self, openpi_root: str, checkpoint: str, config_name: str = CONFIG_NAME,
                 num_inference_steps: int = 10, asset_id: str | None = None):
        if config_name != CONFIG_NAME:
            raise ValueError("This adapter is only verified for " + CONFIG_NAME)
        if isinstance(num_inference_steps, bool) or not isinstance(num_inference_steps, int) or num_inference_steps <= 0:
            raise ValueError("num_inference_steps must be a positive integer")
        root, checkpoint_path = Path(openpi_root).expanduser().resolve(), Path(checkpoint).expanduser().resolve()
        if not (root / "src/openpi/training/robomind_real_dataset.py").is_file():
            raise ValueError("openpi_root lacks the actual RoboMIND real3 reader")
        if not (checkpoint_path / "params").is_dir():
            raise ValueError("Checkpoint params directory is missing")
        sys.path.insert(0, str(root / "src"))
        from openpi.policies import policy_config
        from openpi.training import config as configs
        if not Path(configs.__file__).resolve().is_relative_to(root):
            raise ValueError("Another OpenPI installation was already imported")
        train_config = configs.get_config(config_name)
        contract = dict(train_config.policy_metadata)
        if (contract.get("canonical_layout") != "left_arm7,left_gripper,right_arm7,right_gripper"
                or contract.get("agilex_missing_joints") != [6, 14]
                or contract.get("joint_actions") != "delta_from_current_puppet_state"
                or contract.get("gripper_actions") != "absolute_master_position"):
            raise ValueError("Training metadata does not match the reviewed real3 action contract")
        # Training manifests may store non-local dataset prefixes. Explicitly point
        # the data-config lookup to THIS checkpoint; create_trained_policy
        # independently loads inference norm stats from the same checkpoint.
        train_config, norm_file = configure_checkpoint_assets(train_config, checkpoint_path, asset_id)
        data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
        if data_config.data_transforms.inputs or data_config.repack_transforms.inputs or data_config.repack_transforms.outputs:
            raise ValueError("Unexpected real3 input/repack transforms; refusing an ALOHA or Domino remapping")
        self._official_absolute = outputs_are_absolute(data_config.data_transforms.outputs, data_config.model_transforms.outputs)
        self.metadata = {
            "model_name": "pi05", "representation": "joint", "action_dim": 14, "input_state_dim": 14,
            "canonical_dim": 16, "model_action_dim": int(train_config.model.action_dim),
            "action_horizon": int(train_config.model.action_horizon), "config_name": config_name,
            "checkpoint": str(checkpoint_path), "openpi_root": str(root),
            "num_inference_steps": num_inference_steps, "policy_metadata": contract,
            "normalization_file": str(norm_file), "normalization_sha256": hashlib.sha256(norm_file.read_bytes()).hexdigest(),
            "normalization_asset_id": train_config.data.assets.asset_id,
            "inputImageMap": dict(IMAGE_MAP), "imageColor": "RGB", "robotPromptPrefix": ROBOT_PREFIX,
            "outputInterface": "absolute_joint14_radians_gripper_metres",
            "officialOutputsAbsolute": self._official_absolute,
            "clipLower": LOWER.tolist(), "clipUpper": UPPER.tolist(),
            "clipSource": "installed Piper SDK 0.6.1 joint defaults; existing Piper gripper 0..0.08m contract",
        }
        self._policy = policy_config.create_trained_policy(
            train_config, checkpoint_path, sample_kwargs={"num_steps": num_inference_steps})
        self.last_prediction_metadata: dict[str, Any] = {}

    def predict(self, payload: Mapping[str, Any]) -> np.ndarray:
        return self._predict_observation(*prepare_observation(payload))

    def predict_rgb(self, state, images, prompt):
        return self._predict_observation(*prepare_rgb_observation(state, images, prompt))

    def _predict_observation(self, observation, prompts):
        original_state = observation["state"].copy()
        result = self._policy.infer(observation)
        if not isinstance(result, Mapping) or "actions" not in result:
            raise ValueError("OpenPI policy response is missing actions")
        actions, details = canonical_actions_to_joint14(result["actions"], original_state,
                                                      official_absolute=self._official_absolute)
        self.last_prediction_metadata = {
            **prompts, **details, "normalizationSha256": self.metadata["normalization_sha256"],
            "inputPromptSha256": hashlib.sha256(prompts["inputPrompt"].encode()).hexdigest(),
            "modelPromptSha256": hashlib.sha256(prompts["modelPrompt"].encode()).hexdigest(),
        }
        return actions

    def reset(self) -> None:
        self.last_prediction_metadata = {}
