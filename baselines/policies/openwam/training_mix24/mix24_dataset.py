"""OpenWAM-alpha adapter for the exact 2400-episode SDK EE20 dataset."""
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

MIX_SOURCE = Path(__file__).resolve().parents[2] / 'common' / 'mix24_wam' / 'scripts'
os.environ.setdefault('COSMOS_LEGACY_TRAIN', str(MIX_SOURCE / 'legacy'))
sys.path.insert(0, str(MIX_SOURCE))
from mix24_train import MixDataset, MixGroups, old_data  # noqa: E402

from openwam.dataloader.bases import BaseDataset  # noqa: E402
from openwam.dataloader.transforms.multiview import format_prompt_for_inference  # noqa: E402
from openwam.dataloader.transforms.normalize import Normalizer  # noqa: E402
from pyav_runtime import install_decoder_guard  # noqa: E402

# Install after upstream imports; the guard resets the callback again for each
# camera read so lazy imports cannot silently undo the worker-side fix.
install_decoder_guard(old_data)

SLOTS = np.asarray([*range(10), *range(34, 44)], dtype=np.int64)


class OpenWAMMix24Dataset(BaseDataset):
    """32 action targets + 9 video frames in alpha's fixed 80-slot space."""

    def __init__(self, root, source_stats, normalization_stats_path, *, seed=42):
        self.root = Path(root)
        self.dataset = MixDataset(self.root, source_stats, seed=seed,
                                  video_frames=9, video_frame_stride=4,
                                  image_augmentation='none')
        # Do not pass Cosmos q01/q99-normalized values to the pretrained alpha
        # model; its contract requires raw EE20 followed by min-max normalization.
        self.dataset.stats['action_normalization'] = 'none'
        self.groups = MixGroups(self.dataset, batch_size=1, num_replicas=1,
                                rank=0, seed=seed, drop_last=True)
        self.normalization_stats_path = str(normalization_stats_path)
        values = np.load(self.normalization_stats_path, allow_pickle=True).item()
        self.action_normalizer = Normalizer(mode='min_max', stats=values['eef'])
        self.state_normalizer = Normalizer(mode='min_max', stats=values['eef_state'])

    @classmethod
    def from_config(cls, config, split='train'):
        if split != 'train':
            raise ValueError('All 2400 episodes are training data; no validation split')
        if (int(config.num_frames), int(config.video_stride)) != (33, 4):
            raise ValueError('Expected 33 source frames, 9 sampled frames and 32 actions')
        if not config.unify_action or list(config.unify_action_map) != ['0-9', '34-43']:
            raise ValueError('OpenWAM-alpha requires the canonical two-arm 80D mapping')
        if str(config.normalize_mode) != 'min-max':
            raise ValueError('OpenWAM-alpha requires min-max normalization')
        return cls(config.dataset_dir, config.source_stats_path,
                   config.normalization_stats_path, seed=int(getattr(config, 'seed', 42)))

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        # Reuse Cosmos's scene->instruction->episode->window selector. OpenWAM's
        # distributed shuffle visits these keys in a different order, and its
        # local batches are not prompt-homogeneous, so exposure is comparable
        # but not bit-identical to Cosmos's grouped sampler.
        key = self.groups._batch(int(index))[0]
        row = self.dataset[key]
        action = self.action_normalizer.normalize(row['actions'].numpy())
        state = self.state_normalizer.normalize(row['state'].numpy()[None])
        if action.shape != (32, 20) or state.shape != (1, 20):
            raise ValueError('Unexpected EE20 action/state shape')
        action80 = np.zeros((32, 80), dtype=np.float32)
        state80 = np.zeros((1, 80), dtype=np.float32)
        action80[:, SLOTS], state80[:, SLOTS] = action, state
        action_mask = torch.zeros((32, 80), dtype=torch.bool)
        proprio_mask = torch.zeros((1, 80), dtype=torch.bool)
        action_mask[:, SLOTS], proprio_mask[:, SLOTS] = True, True
        high, left, right = (row['video_cam_high'], row['video_cam_left_wrist'],
                             row['video_cam_right_wrist'])
        # Same 384x320 T-layout as the Cosmos training adapter. PIL is the
        # official OpenWAM video input; rounding introduces <= 0.5/255 error.
        canvas = torch.cat((high, torch.cat((left, right), dim=-1)), dim=-2)
        images = canvas.permute(0, 2, 3, 1).mul(255).round().clamp(0, 255).byte().numpy()
        video = [Image.fromarray(frame, mode='RGB') for frame in images]
        return dict(video=video, vace_video=None, first_frame_image=[video[0]],
                    action=torch.from_numpy(action80), action_mask=action_mask,
                    proprio=torch.from_numpy(state80), proprio_mask=proprio_mask,
                    video_mask=torch.ones(9, dtype=torch.bool),
                    prompt=format_prompt_for_inference(row['prompts']),
                    episode_index=row['episode_index'])
