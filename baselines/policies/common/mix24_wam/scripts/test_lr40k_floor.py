"""Regression checks for fresh and interrupted 40k-decay/70k-floor runs."""
import argparse
import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent/'legacy'))
from train import learning_rate_factor, validate_lr_target, validate_resume_contract


class ScheduleTests(unittest.TestCase):
    def args(self, **updates):
        values=dict(lr_schedule='lambda_linear', lr_extension='constant_floor_full_run',
                    lr_cycle_steps=40000, lr_warmup_steps=1000, lr_max_factor=1.,
                    lr_min_factor=.1, max_steps=70000, resume=None)
        values.update(updates)
        return argparse.Namespace(**values)

    def test_fresh_and_boundary_factors(self):
        a=self.args()
        validate_lr_target(a)
        self.assertAlmostEqual(learning_rate_factor(a, 0), .001)
        self.assertAlmostEqual(learning_rate_factor(a, 999), 1.)
        self.assertAlmostEqual(learning_rate_factor(a, 1000), 1.)
        self.assertGreater(learning_rate_factor(a, 39999), .1)
        for index in (40000, 40001, 49999, 69999):
            self.assertAlmostEqual(learning_rate_factor(a,index), .1)

    def test_extension_requires_explicit_mode_and_positive_floor(self):
        for a in (self.args(lr_extension='error'), self.args(lr_min_factor=0),
                  self.args(lr_schedule='constant')):
            with self.assertRaises(ValueError): validate_lr_target(a)
        with self.assertRaises(ValueError):
            validate_lr_target(self.args(lr_extension='constant_floor', resume=None))
        validate_lr_target(self.args(lr_extension='constant_floor', resume=Path('/checkpoint')))

    def test_resume_before_and_after_40k(self):
        metadata=dict(variant='native', contract='mix24_sdk_ee20_absolute_25hz_full2400_v1',
            stats_sha256='abc', source_commit='def', global_batch=384, condition_tokens=128,
            learning_rate=5e-5, weight_decay=.05, seed=42, training_protocol='mix24_full2400',
            subset_manifest_sha256=None, episodes_per_task=0, video_frames=9,
            video_frame_stride=4, image_augmentation='none', sampling='task_episode',
            ema=True, activation_checkpointing='none', lr_schedule='lambda_linear',
            lr_cycle_steps=40000, lr_warmup_steps=1000, lr_max_factor=1., lr_min_factor=.1,
            prompt_format='action_json_horizon_v1', cfg_dropout_rate=.1,
            micro_batch_per_gpu=12, action_representation='absolute_ee_rot6d', action_dim=20,
            data_revision='mix24-sdk-ee20-instruction-v2', action_head_lr_multiplier=5.,
            lr_extension='constant_floor_full_run', max_steps=70000)
        for step in (5000, 39999, 40000, 45000, 65000):
            old={**copy.deepcopy(metadata), 'step':step}
            validate_resume_contract(old, metadata)
        old={**copy.deepcopy(metadata), 'step':40000, 'lr_cycle_steps':70000}
        with self.assertRaises(ValueError): validate_resume_contract(old,metadata)
        old={**copy.deepcopy(metadata), 'step':40000, 'lr_extension':'error'}
        with self.assertRaises(ValueError): validate_resume_contract(old,metadata)


if __name__ == '__main__':
    unittest.main()
