"""EE20 inference boundary. Inputs are server-decoded RGB; no simulator is imported."""

from pathlib import Path
import sys
import numpy as np

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.process_data import get_robot_action_dim_info
from XPolicyLab.utils.checkpoint_resolver import candidate_checkpoint_roots

POLICY = Path(__file__).resolve().parent
sys.path.insert(0, str(POLICY))


class EE20Model(ModelTemplate):
    def __init__(self, model_cfg):
        import json
        from .benchmark2027_train import load_model, load_processor
        from .benchmark2027_data import EE20Normalizer, EE20Processor

        self.model_cfg = model_cfg
        self.env_cfg_type = model_cfg.get("env_cfg_type") or "arx_x5"
        if model_cfg.get("action_type") != "ee" or self.env_cfg_type != "arx_x5":
            raise ValueError("EE20 profile requires arx_x5 with action_type=ee")
        self.robot_action_dim_info = get_robot_action_dim_info(self.env_cfg_type)
        if len(self.robot_action_dim_info["arm_dim"]) != 2 or self.robot_action_dim_info["ee_dim"] != [1, 1]:
            raise ValueError("This physical contract requires dual ARX5 with one gripper per arm")
        checked = []
        root = None
        for p in candidate_checkpoint_roots(
            model_cfg,
            POLICY / "checkpoints",
            policy_dir=POLICY,
            explicit_keys=("model_path", "checkpoint_path", "ckpt_path"),
        ):
            checked.append(str(p))
            if (Path(p) / "ee20_contract.json").is_file() and (Path(p) / "model.safetensors").is_file():
                root = Path(p)
                break
        if root is None:
            raise FileNotFoundError("An EE20 model-only checkpoint is required: " + str(checked))
        contract = json.loads((root / "ee20_contract.json").read_text())
        if contract["physical_dim"] != 20 or contract["history_enabled"] or contract["relative_actions"]:
            raise ValueError("Checkpoint has another action/MEM contract")
        self.model, self.identity = load_model(root, dtype="bfloat16", training=False)
        self.model = self.model.cuda().eval()
        self.bridge = EE20Processor(
            load_processor(root), EE20Normalizer(root / "normalization_stats.json", contract["normalization_sha256"])
        )
        self.action_steps = int(model_cfg.get("action_steps") or 10)
        if not 0 < self.action_steps <= 50:
            raise ValueError("action_steps must be within chunk_size=50")
        self.diffusion_noise_seed = model_cfg.get("diffusion_noise_seed")
        self.reset()

    def update_obs(self, obs):
        self.update_obs_batch([obs])

    def update_obs_batch(self, obs_list):
        self._latest = []
        for i, obs in enumerate(obs_list):
            index = obs.get("env_idx", i)
            self._observations[index] = obs
            self._latest.append(index)

    def _predict(self, index):
        import torch
        from scipy.spatial.transform import Rotation
        from .benchmark2027_data import ee20_to_robodojo

        obs = self._observations[index]
        # The shared registry describes joint widths (6), even for action_type=ee.
        # Read the standard xyz+wxyz pose fields directly, as Pi05/OpenWAM do.
        state = []
        for arm in ("left", "right"):
            pose = np.asarray(obs["state"][f"{arm}_ee_pose"], dtype=np.float32)
            gripper = np.asarray(obs["state"][f"{arm}_ee_joint_state"], dtype=np.float32)
            if pose.shape != (7,) or gripper.shape != (1,):
                raise ValueError("EE20 observation requires xyz+wxyz pose and one gripper")
            if not np.isfinite(pose).all() or not np.isfinite(gripper).all():
                raise ValueError("Nonfinite EE observation")
            if not np.all((gripper >= 0) & (gripper <= 1)):
                raise ValueError("State gripper must be past-command normalized01")
            quat = pose[3:7]
            matrix = Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix()
            state.extend([pose[:3], matrix[:, 0], matrix[:, 1], gripper])
        images = []
        for aliases in [("cam_head", "cam_high"), ("cam_left_wrist", "left_wrist"), ("cam_right_wrist", "right_wrist")]:
            values = [obs["vision"][k]["color"] for k in aliases if k in obs["vision"]]
            if not values:
                raise KeyError(aliases)
            pixels = np.asarray(values[0])
            if pixels.ndim != 3 or pixels.shape[-1] != 3:
                raise ValueError("The policy server must provide decoded HWC RGB")
            images.append(pixels)
        instruction = obs.get("instruction", obs.get("instructions", self.model_cfg.get("task_name")))
        if not isinstance(instruction, str) or not instruction:
            raise ValueError("Natural language instruction is required")
        batch = {k: v.cuda() for k, v in self.bridge.observation(images, np.concatenate(state), instruction).items()}
        batch["action_mask"] = torch.zeros(1, 50, 32, device="cuda", dtype=torch.bool)
        batch["action_mask"][..., :20] = True
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            pred = self.model.inference_action(
                **batch, diffusion_steps=10, diffusion_noise_seed=self.diffusion_noise_seed
            )
        physical = self.bridge.normalizer.denormalize(pred.float().cpu().numpy())[0]
        converted = ee20_to_robodojo(physical[: self.action_steps])
        return [
            dict(
                left_ee_pose=row[:7],
                left_ee_joint_state=row[7:8],
                right_ee_pose=row[8:15],
                right_ee_joint_state=row[15:16],
            )
            for row in converted
        ]

    def get_action(self):
        return self._predict(self._latest[0])

    def get_action_batch(self, env_idx_list=None):
        return [self._predict(i) for i in (self._latest if env_idx_list is None else env_idx_list)]

    def reset(self):
        self._observations = {}
        self._latest = []
