"""Mix24 EE20 full-window adapter for the official FastWAM training API."""
import sys
from pathlib import Path

import torch
from torch.utils.data import Dataset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'common' / 'mix24_wam' / 'scripts'))
from mix24_train import MixDataset, MixGroups, old_data

# Reuse the exact guard validated by the OpenWAM dual-node run. This imports
# only a small dependency-light utility, not OpenWAM or its environment.
sys.path.append(str(HERE.parents[1] / 'openwam' / 'training_mix24'))
from pyav_runtime import install_decoder_guard

install_decoder_guard(old_data, env_key='FASTWAM_PYAV_LOGGING')

PROMPT = "A video recorded from a robot's point of view executing the following instruction: {}"


class FastWAMMix24(Dataset):
    def __init__(self, data, stats):
        self.source = MixDataset(Path(data), Path(stats), video_frames=9, video_frame_stride=4,
                                 image_augmentation='none')
        # Match the OpenWAM adapter's scene -> instruction -> episode -> window
        # mapping; distributed sampler ordering is model-specific.
        self.groups = MixGroups(self.source, batch_size=1, num_replicas=1,
                                rank=0, seed=42, drop_last=True)

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        item = self.source[self.groups._batch(int(index))[0]]
        top = item['video_cam_high']
        left, right = item['video_cam_left_wrist'], item['video_cam_right_wrist']
        # The same RoboTwin mosaic used by official FastWAM: top 256x320,
        # wrist cameras side-by-side at 128x160 each. Inputs are in [0,1].
        video = torch.cat((top, torch.cat((left, right), dim=-1)), dim=-2)
        video = video.permute(1, 0, 2, 3).contiguous().mul(2).sub(1)
        if video.shape != (3, 9, 384, 320) or item['actions'].shape != (32, 20):
            raise ValueError('Unexpected Mix24 video/action shape')
        return {'video': video, 'action': item['actions'],
                # FastWAM conditions on proprio[:, 0, :], the current state.
                'proprio': item['state'].unsqueeze(0),
                'prompt': PROMPT.format(item['prompts']),
                'image_is_pad': torch.zeros(9, dtype=torch.bool),
                'action_is_pad': torch.zeros(32, dtype=torch.bool),
                'proprio_is_pad': torch.zeros(1, dtype=torch.bool)}
