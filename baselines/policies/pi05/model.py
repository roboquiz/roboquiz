#!/usr/bin/env python
# -- coding: UTF-8
"""
#!/usr/bin/python3
"""
from pathlib import Path
import dataclasses
import json
import os
import sys
from typing import Any

import numpy as np

from openpi.policies import policy_config as _policy_config
from openpi.shared import normalize as _normalize
from openpi.training import config as _config

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.checkpoint_resolver import candidate_checkpoint_roots
from XPolicyLab.utils.process_data import (
    get_robot_action_dim_info,
    pack_robot_state,
    unpack_robot_state,
)


_POLICY_DIR = Path(__file__).resolve().parent
_CHECKPOINTS_DIR = _POLICY_DIR / "checkpoints"


def _ee20_profile(config):
    return str(config.get("train_config_name", "")).startswith("pi05_ee20_")


def _joint14_profile(config):
    return str(config.get("train_config_name", "")) in (
        "pi05_joint14_mix24_sdk_v1", "pi05_joint14_mix24_chunkquantile_v2")


def _model_only_profile(config):
    return _ee20_profile(config) or _joint14_profile(config)


def _extract_step_number(value: Any) -> int | None:
    matches = [part for part in str(value).split("/") if part]
    if not matches:
        return None
    digits = "".join(ch for ch in matches[-1] if ch.isdigit())
    return int(digits) if digits else None


def _resolve_pi05_model_root(model_cfg: dict[str, Any]) -> Path:
    # Shared precedence: model_path/checkpoint_path keys > ckpt_name-as-path >
    # {bench}-{ckpt}-{env}-{action}-{seed} concat > checkpoints/<ckpt_name>.
    candidates = candidate_checkpoint_roots(
        model_cfg,
        _CHECKPOINTS_DIR,
        policy_dir=_POLICY_DIR,
        explicit_keys=("model_path", "checkpoint_path"),
    )
    if not candidates:
        raise ValueError("ckpt_name or model_path is required for Pi_05.")
    checkpoint_root = next((candidate for candidate in candidates if candidate.exists()), candidates[0])
    if not checkpoint_root.is_dir():
        return checkpoint_root

    candidate_dirs = []
    if ((checkpoint_root / "params").exists() or (checkpoint_root / "assets").exists()
            or (checkpoint_root / "model.safetensors").exists()):
        candidate_dirs.append(checkpoint_root)
    candidate_dirs.extend(
        child
        for child in sorted(checkpoint_root.iterdir())
        if child.is_dir() and ((child / "params").exists() or (child / "assets").exists()
                               or (child / "model.safetensors").exists())
    )
    if not candidate_dirs:
        if _model_only_profile(model_cfg):
            raise FileNotFoundError(f"Pi05 model-only checkpoint is incomplete: {checkpoint_root}")
        return checkpoint_root

    if _model_only_profile(model_cfg):
        desired = _extract_step_number(model_cfg.get("checkpoint_num"))
        if (checkpoint_root / "model.safetensors").is_file():
            selected = checkpoint_root
        elif desired is not None:
            matches = [p for p in candidate_dirs if _extract_step_number(p.name) == desired
                       and (p / "model.safetensors").is_file()]
            if len(matches) != 1:
                raise FileNotFoundError(f"Exact Pi05 checkpoint step {desired} is unavailable")
            selected = matches[0]
        else:
            raise ValueError("Pi05 model-only requires an explicit checkpoint directory or optimizer step")
        import json
        manifest = json.loads((selected / "checkpoint_manifest.json").read_text())
        if desired is not None and manifest["optimizer_updates"] != desired:
            raise ValueError("Requested optimizer step differs from checkpoint manifest")
        return selected

    checkpoint_num = model_cfg.get("checkpoint_num")
    desired_step = _extract_step_number(checkpoint_num)
    if desired_step is not None:
        normalized = str(desired_step)
        for candidate in candidate_dirs:
            name = candidate.name.lstrip("0") or "0"
            if name == normalized:
                return candidate

        for candidate in candidate_dirs:
            candidate_step = _extract_step_number(candidate.name)
            if candidate_step is None:
                continue
            scaled_step = desired_step
            while len(str(scaled_step)) < len(str(candidate_step)):
                scaled_step *= 10
            if candidate_step in {desired_step, scaled_step}:
                return candidate

    numeric_dirs = [candidate for candidate in candidate_dirs if _extract_step_number(candidate.name) is not None]
    if numeric_dirs:
        return max(numeric_dirs, key=lambda candidate: _extract_step_number(candidate.name) or -1)
    return candidate_dirs[0]


class Model(ModelTemplate):
    def __init__(self, model_cfg: dict[str, Any]):
        self.task_name = model_cfg["task_name"]
        self.ee20 = _ee20_profile(model_cfg)
        self.joint14 = _joint14_profile(model_cfg)
        self.action_type = model_cfg.get("action_type", "ee" if self.ee20 else "joint")
        if self.ee20 and self.action_type != "ee":
            raise ValueError("EE20 Pi05 requires action_type=ee")
        if self.joint14 and self.action_type != "joint":
            raise ValueError("Joint14 Pi05 requires action_type=joint")
        self.last_ee20_bridge_audit = {}
        self.robot_action_dim_info = (
            get_robot_action_dim_info(model_cfg["env_cfg_type"]) if model_cfg.get("env_cfg_type") is not None else None
        )
        if self.ee20:
            if self.robot_action_dim_info is None:
                raise ValueError("EE20 requires a registered arx_x5 robot")
            if (self.robot_action_dim_info["arm_dim"], self.robot_action_dim_info["ee_dim"]) != ([6, 6], [1, 1]):
                raise ValueError("Current EE20 calibration supports the registered dual X5 robot")
        self.observation_window: dict[str, Any] | None = None
        self._latest_env_idx_list: list[int] = [0]

        self.policy = self.get_model(model_cfg=model_cfg)
        self.model = self.policy

    def get_model(self, model_cfg: dict[str, Any]):
        train_config_name = model_cfg.get("train_config_name", "pi05_aloha")
        repo_id = model_cfg.get("repo_id", "1118")
        model_root = _resolve_pi05_model_root(model_cfg)

        config = _config.get_config(train_config_name)
        if self.ee20 or self.joint14:
            tokenizer = model_root / "tokenizer"
            if not (tokenizer / "tokenizer.json").is_file():
                tokenizer = tokenizer / "paligemma_tokenizer.model"
            if self.joint14:
                from openpi.policies import joint14_policy
                asset_id = joint14_policy.asset_id(config.data.profile)
            else:
                asset_id = "benchmark2027_ee20"
            config = dataclasses.replace(config, data=dataclasses.replace(
                config.data, assets=_config.AssetsConfig(assets_dir=str(model_root / "assets"),
                                                        asset_id=asset_id),
                tokenizer_path=str(tokenizer)))
            repo_id = None if self.joint14 else "benchmark2027_ee20"
        norm_stats = None
        if repo_id is not None:
            norm_stats = _normalize.load(model_root / "assets" / str(repo_id))

        return _policy_config.create_trained_policy(config, str(model_root), norm_stats=norm_stats)

    def update_obs(self, obs):
        self.update_obs_batch([obs])

    def update_obs_batch(self, obs_list):
        self._latest_env_idx_list = [obs.get("env_idx", index) for index, obs in enumerate(obs_list)]
        encoded_obs_list = [
            (encode_ee20_obs(obs) if self.ee20 else
             encode_obs(obs, self.action_type, self.robot_action_dim_info)) for obs in obs_list
        ]
        self.observation_window = stack_obs(encoded_obs_list)

    def get_action(self, **kwargs):
        action_list = self.get_action_batch(env_idx_list=[self._latest_env_idx_list[0]], **kwargs)
        return action_list[0]

    def get_action_batch(self, env_idx_list=None, **kwargs):
        if self.observation_window is None:
            raise AssertionError("update_obs or update_obs_batch first!")

        env_idx_list = env_idx_list or self._latest_env_idx_list
        # actions = self.policy.infer(self.observation_window, **kwargs)["actions"]
        action_list = []

        for batch_index, _ in enumerate(env_idx_list):
            single_observation = slice_stacked_obs(self.observation_window, batch_index)
            actions = self.policy.infer(single_observation, **kwargs)["actions"]
            trace_path = os.environ.get("PI05_DIAGNOSTIC_ACTION_LOG")
            if trace_path:
                trace_index = getattr(self, "_diagnostic_action_batch_index", 0)
                self._diagnostic_action_batch_index = trace_index + 1
                with open(trace_path, "a", encoding="utf-8") as trace_file:
                    trace_file.write(json.dumps({
                        "batch_index": trace_index,
                        "env_idx": int(env_idx_list[batch_index]),
                        "shape": list(np.asarray(actions).shape),
                        "actions": np.asarray(actions).tolist(),
                    }, allow_nan=True) + "\n")
            if self.ee20:
                from openpi.policies.ee20_bridge import prepare_robodojo_chunk
                poses, audit = prepare_robodojo_chunk(actions)
                from openpi.policies.ee20_continuity import continuity_metrics
                audit["continuity_physical"] = continuity_metrics(
                    actions, np.ones(len(actions), dtype=bool))
                audit["chunk_boundary"] = "NOT_VERIFIED: controller executed-target history is not provided"
                self.last_ee20_bridge_audit[env_idx_list[batch_index]] = audit
                # Shared unpack_robot_state uses joint-width arm_dim even in EE
                # mode. Emit standard pose dictionaries, as OpenWAM does.
                action_list.append([
                    dict(left_ee_pose=row[:7], left_ee_joint_state=row[7:8],
                         right_ee_pose=row[8:15], right_ee_joint_state=row[15:16])
                    for row in poses])
            elif self.robot_action_dim_info is None:
                action_list.append(actions)
            else:
                action_list.append(
                    unpack_robot_state(
                        actions,
                        self.action_type,
                        self.robot_action_dim_info,
                        source_type="obs",
                    )
                )

        return action_list

    def reset(self):
        self.observation_window = None
        self._latest_env_idx_list = [0]
        self.last_ee20_bridge_audit = {}

    def reset_obsrvationwindows(self):
        self.reset()


def encode_ee20_obs(observation):
    from openpi.policies.ee20_contract import quaternion_wxyz_to_rot6d
    if "images" in observation and not isinstance(observation.get("state"), dict):
        state = np.asarray(observation["state"], dtype=np.float32)
        images = {name: ensure_chw_uint8(observation["images"][name])
                  for name in ("cam_high", "cam_left_wrist", "cam_right_wrist")}
    else:
        raw = observation["state"]
        arms = []
        for arm in ("left", "right"):
            pose = np.asarray(raw[f"{arm}_ee_pose"], dtype=np.float32).reshape(-1)
            grip = np.asarray(raw[f"{arm}_ee_joint_state"], dtype=np.float32).reshape(-1)
            if pose.shape != (7,) or grip.shape != (1,) or not np.isfinite(grip).all() or (grip < 0).any() or (grip > 1).any():
                raise ValueError("EE20 observation requires xyz+wxyz pose and normalized [0,1] gripper")
            arms.append(np.concatenate((pose[:3], quaternion_wxyz_to_rot6d(pose[3:]), grip)))
        state = np.concatenate(arms)
        images = {
            "cam_high": ensure_chw_uint8(extract_image(observation, ["cam_high", "cam_head", "head_camera", "top_camera"])),
            "cam_left_wrist": ensure_chw_uint8(extract_image(observation, ["cam_left_wrist", "left_camera", "left_wrist", "wrist_left"])),
            "cam_right_wrist": ensure_chw_uint8(extract_image(observation, ["cam_right_wrist", "right_camera", "right_wrist", "wrist_right"])),
        }
    if state.shape != (20,) or not np.isfinite(state).all():
        raise ValueError("Expected finite environment-local world EE20 state")
    prompt = observation.get("instruction", observation.get("instructions", observation.get("prompt")))
    return {"state": state, "images": images, "prompt": prompt}


def encode_obs(observation, action_type, robot_action_dim_info):
    if "images" in observation and "state" in observation:
        state = np.asarray(observation["state"], dtype=np.float32)
        images = {
            "cam_high": ensure_chw_uint8(observation["images"]["cam_high"]),
            "cam_left_wrist": ensure_chw_uint8(observation["images"]["cam_left_wrist"]),
            "cam_right_wrist": ensure_chw_uint8(observation["images"]["cam_right_wrist"]),
        }
        prompt = observation.get("instruction")
        return {"state": state, "images": images, "prompt": prompt}

    if robot_action_dim_info is None:
        raise ValueError("env_cfg_type is required when encoding raw environment observations.")

    images = {
        "cam_high": ensure_chw_uint8(extract_image(observation, ["cam_high", "cam_head", "head_camera", "top_camera"])),
        "cam_left_wrist": ensure_chw_uint8(
            extract_image(observation, ["cam_left_wrist", "left_camera", "left_wrist", "wrist_left"])
        ),
        "cam_right_wrist": ensure_chw_uint8(
            extract_image(observation, ["cam_right_wrist", "right_camera", "right_wrist", "wrist_right"])
        ),
    }
    state = pack_robot_state(observation, action_type, robot_action_dim_info, source_type="obs").astype(np.float32)
    prompt = observation.get("instruction")
    return {"state": state, "images": images, "prompt": prompt}


def stack_obs(obs_list: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "state": np.stack([obs["state"] for obs in obs_list], axis=0),
        "images": {
            "cam_high": np.stack([obs["images"]["cam_high"] for obs in obs_list], axis=0),
            "cam_left_wrist": np.stack([obs["images"]["cam_left_wrist"] for obs in obs_list], axis=0),
            "cam_right_wrist": np.stack([obs["images"]["cam_right_wrist"] for obs in obs_list], axis=0),
        },
        "prompt": [obs["prompt"] for obs in obs_list],
    }


def slice_stacked_obs(obs: dict[str, Any], batch_index: int) -> dict[str, Any]:
    return {
        "state": obs["state"][batch_index],
        "images": {
            "cam_high": obs["images"]["cam_high"][batch_index],
            "cam_left_wrist": obs["images"]["cam_left_wrist"][batch_index],
            "cam_right_wrist": obs["images"]["cam_right_wrist"][batch_index],
        },
        "prompt": obs["prompt"][batch_index],
    }


def extract_image(observation, candidate_names):
    vision = observation.get("vision", {})
    for candidate_name in candidate_names:
        if candidate_name not in vision:
            continue
        image = vision[candidate_name]
        if isinstance(image, dict):
            for image_key in ("color", "rgb"):
                if image_key in image:
                    return image[image_key]
        else:
            return image
    raise KeyError(f"Could not find any image for candidates: {candidate_names}")


def ensure_chw_uint8(image):
    image = np.asarray(image)

    if image.ndim != 3:
        raise ValueError(f"Expected image ndim=3, got shape {image.shape}")

    if np.issubdtype(image.dtype, np.floating):
        image = np.clip(image, 0.0, 1.0)
        image = (image * 255.0).astype(np.uint8)
    elif image.dtype != np.uint8:
        image = image.astype(np.uint8)

    if image.shape[-1] in (1, 3):
        image_hwc = image
    elif image.shape[0] in (1, 3):
        image_hwc = np.transpose(image, (1, 2, 0))
    else:
        raise ValueError(f"Unsupported image shape: {image.shape}")

    return np.transpose(image_hwc, (2, 0, 1))
