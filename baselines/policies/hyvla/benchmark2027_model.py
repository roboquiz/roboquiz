"""EE20 deployment opt-in; leaves the upstream relative/UMI adapter available."""
from collections import deque
from pathlib import Path
import sys

import numpy as np
import torch

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.checkpoint_resolver import resolve_checkpoint_root
from XPolicyLab.utils.process_data import get_robot_action_dim_info


class EE20Model(ModelTemplate):
    def __init__(self, cfg):
        self.cfg = cfg
        self.dims = get_robot_action_dim_info(cfg['env_cfg_type'])
        if cfg.get('action_type') != 'ee' or len(self.dims['arm_dim']) != 2 or list(self.dims['ee_dim']) != [1, 1]:
            raise ValueError('EE20 requires a dual-arm one-gripper EE robot')
        source = Path(__file__).resolve().parent/'Hy-Embodied-0.5-VLA'
        sys.path.insert(0, str(source))
        from hy_vla import HyVLA, HyVLAConfig
        from hy_vla.benchmark2027_checkpoint import validate_checkpoint
        from hy_vla.data.benchmark2027_ee20 import processor_from_pretrained
        root = resolve_checkpoint_root(cfg, Path(__file__).resolve().parent/'checkpoints')
        validate_checkpoint(root)
        self.root = Path(root)/'pretrained_model'
        import json
        self.contract = json.loads((self.root/'processor_config.json').read_text())
        if self.contract.get('history_padding') != 'zero_rgb_unavailable':
            raise ValueError('Checkpoint must declare native zero-RGB unavailable history')
        self.processor = processor_from_pretrained(self.root)
        policy_config = HyVLAConfig.from_pretrained(str(self.root), local_files_only=True)
        relative_flag = bool(getattr(policy_config, 'ee20_relative_umi', False))
        if relative_flag != self.processor.relative or (not relative_flag and not policy_config.ee20_absolute):
            raise ValueError('Policy and processor action contracts differ')
        if self.processor.relative and cfg.get('observation_ee_reference_frame') != self.contract['source_pose_reference']:
            raise ValueError('Declare matching observation EE link/tool frame for this relative checkpoint')
        self.execute = int(cfg.get('exc_action_size', 10))
        if not 1 <= self.execute <= policy_config.n_action_steps:
            raise ValueError('execute_steps outside checkpoint horizon')
        if int(self.contract['horizon']) != policy_config.n_action_steps:
            raise ValueError('Processor and policy horizons differ')
        self.policy = HyVLA.from_pretrained(str(self.root), config=policy_config, strict=True, local_files_only=True).cuda().to(torch.bfloat16).eval()
        self.reset()

    def reset(self):
        self.obs = {}
        self.history = {}

    def update_obs(self, obs):
        self.update_obs_batch([obs])

    def update_obs_batch(self, obs_list):
        from .model import _extract_image, _to_hwc_uint8_rgb, CAM_HEAD, CAM_LEFT, CAM_RIGHT
        for i, obs in enumerate(obs_list):
            idx = int(obs.get('env_idx', i))
            # A caller must provide the last ACTUALLY executed normalized command.
            # Inferring it from the last predicted chunk or measured gripper is unsafe.
            if 'past_gripper_command01' not in obs:
                raise ValueError('curated v4 requires obs.past_gripper_command01 (last executed command), including initial command')
            grip = np.asarray(obs['past_gripper_command01'], np.float32)
            if grip.shape != (2,) or not np.isfinite(grip).all() or (grip < 0).any() or (grip > 1).any():
                raise ValueError('Expected two normalized past gripper commands')
            images = [_to_hwc_uint8_rgb(_extract_image(obs, keys)) for keys in (CAM_HEAD, CAM_LEFT, CAM_RIGHT)]
            hist = self.history.setdefault(idx, deque(maxlen=self.contract['history_size']*self.contract['history_interval']))
            # This contract requires update_obs once per 25Hz action step, even when replanning every10.
            hist.append(images)
            self.obs[idx] = (obs, grip)

    def get_action(self):
        return self.get_action_batch([next(iter(self.obs))])[0]

    def get_action_batch(self, env_idx_list=None):
        from scipy.spatial.transform import Rotation
        from hy_vla.data.benchmark2027_ee20 import MODEL_CAMERAS
        indices = list(self.obs) if env_idx_list is None else list(env_idx_list)
        results = []
        for idx in indices:
            obs, grip = self.obs[idx]
            state20 = []
            for arm, g in zip(('left', 'right'), grip):
                pose = np.asarray(obs['state'][arm+'_ee_pose'], np.float32)
                rot = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
                state20.extend([*pose[:3], *rot[:, 0], *rot[:, 1], g])
            state = np.pad(self.processor.normalize(state20, 'observation.state'), (0, 12))
            batch = {'observation.state': torch.tensor(state, device='cuda')[None],
                     'task': [obs.get('instruction', obs.get('instructions', ''))]}
            hist = self.history[idx]
            for j, camera in enumerate(MODEL_CAMERAS):
                frames = []
                for k in range(self.contract['history_size']):
                    pos = len(hist)-1-(self.contract['history_size']-1-k)*self.contract['history_interval']
                    frames.append(hist[pos][j] if pos >= 0 else np.zeros_like(hist[0][j]))
                rgb = np.stack(frames).transpose(0, 3, 1, 2).copy()
                batch['observation.images.'+camera] = torch.tensor(rgb, device='cuda', dtype=torch.bfloat16)[None]/255
            with torch.inference_mode():
                pred = self.policy.forward_evaluate(batch)['pred'].float().cpu().numpy()[0]
            packet = self.processor.robodojo_actions(pred, np.asarray(state20))[:self.execute]
            results.append([dict(left_ee_pose=a[:7], left_ee_joint_state=a[7:8],
                                 right_ee_pose=a[8:15], right_ee_joint_state=a[15:16]) for a in packet])
        return results
