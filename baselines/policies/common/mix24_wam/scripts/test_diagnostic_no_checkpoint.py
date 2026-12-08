"""Ensure no-save mode cannot accidentally affect long or resumed training."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent / 'legacy'))
from train import should_save_checkpoint, validate_diagnostic_mode


class DiagnosticSafetyTest(unittest.TestCase):
    def test_diagnostic_never_saves(self):
        args = SimpleNamespace(diagnostic_no_checkpoints=True, max_steps=64,
                               resume=None, sample_after=False, save_every=10)
        validate_diagnostic_mode(args)
        for step in (1, 10, 64):
            self.assertFalse(should_save_checkpoint(args, step))

    def test_reject_long_or_resumed_diagnostics(self):
        for changes in ({'max_steps': 101}, {'resume': '/tmp/checkpoint'}, {'sample_after': True}):
            values = dict(diagnostic_no_checkpoints=True, max_steps=64,
                          resume=None, sample_after=False, save_every=10)
            values.update(changes)
            with self.assertRaises(ValueError):
                validate_diagnostic_mode(SimpleNamespace(**values))

    def test_normal_saves_unchanged(self):
        args = SimpleNamespace(diagnostic_no_checkpoints=False, max_steps=64,
                               resume=None, sample_after=False, save_every=10)
        validate_diagnostic_mode(args)
        self.assertFalse(should_save_checkpoint(args, 1))
        self.assertTrue(should_save_checkpoint(args, 10))
        self.assertTrue(should_save_checkpoint(args, 64))


if __name__ == '__main__':
    unittest.main()
