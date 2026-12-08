import base64
import io
import dataclasses
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
from PIL import Image

from tools.pi05_eval_server.adapter import (
    IMAGE_MAP, JOINT_MASK16, LOWER, ROBOT_PREFIX, UPPER, WIRE_INDICES,
    Pi05Adapter, canonical_actions_to_joint14, configure_checkpoint_assets, outputs_are_absolute,
    prepare_observation, state14_to_canonical16,
)


def sample_payload():
    image = np.zeros((4, 5, 3), dtype=np.uint8)
    image[:, :, 0] = 220
    image[:, :, 2] = 17
    stream = io.BytesIO()
    Image.fromarray(image).save(stream, format="PNG")
    encoded = base64.b64encode(stream.getvalue()).decode()
    return {"images": {key: encoded for key in IMAGE_MAP},
            "state": [.1, .2, -.3, .4, -.5, .6, .012, -.1, .3, -.4, .5, -.6, .7, .023],
            "prompt": "Fold the towel from bottom to top, then left to right."}


class AdapterContractTests(unittest.TestCase):
    def test_songling_asset_override_keeps_validation_and_policy_loader_on_same_file(self):
        @dataclasses.dataclass
        class Assets:
            assets_dir: str = '/old/training/assets'
            asset_id: str = 'robomind_real3_train1500'
        @dataclasses.dataclass
        class Data:
            assets: Assets
        @dataclasses.dataclass
        class Config:
            data: Data
        original = Config(Data(Assets()))
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary)
            for asset_id, marker in [('robomind_real3_train1500', 1.), ('robomind_songling3', 2.)]:
                path = checkpoint / 'assets' / asset_id / 'norm_stats.json'
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps({'norm_stats': {
                    key: {stat: [marker] * 16 for stat in ('mean', 'std', 'q01', 'q99')}
                    for key in ('state', 'actions')}}))
            configured, norm_file = configure_checkpoint_assets(original, checkpoint, 'robomind_songling3')
            self.assertEqual(configured.data.assets.asset_id, 'robomind_songling3')
            self.assertEqual(configured.data.assets.assets_dir, str(checkpoint / 'assets'))
            self.assertEqual(norm_file, checkpoint / 'assets' / configured.data.assets.asset_id / 'norm_stats.json')
            self.assertEqual(json.loads(norm_file.read_text())['norm_stats']['actions']['mean'], [2.] * 16)
            self.assertEqual(original.data.assets.asset_id, 'robomind_real3_train1500')
            default, default_file = configure_checkpoint_assets(original, checkpoint)
            self.assertEqual(default.data.assets.asset_id, 'robomind_real3_train1500')
            self.assertEqual(json.loads(default_file.read_text())['norm_stats']['actions']['mean'], [1.] * 16)
            norm_file.unlink()
            with self.assertRaises(FileNotFoundError):
                configure_checkpoint_assets(original, checkpoint, 'robomind_songling3')
            for invalid in ('../elsewhere', 'unreviewed'):
                with self.assertRaises(ValueError):
                    configure_checkpoint_assets(original, checkpoint, invalid)

    def test_canonical_padding_preserves_both_grippers_and_right_arm(self):
        payload = sample_payload()
        state = state14_to_canonical16(payload["state"])
        np.testing.assert_allclose(state[WIRE_INDICES], payload["state"])
        self.assertEqual(state[6], 0)
        self.assertEqual(state[14], 0)
        self.assertAlmostEqual(float(state[7]), .012)
        self.assertAlmostEqual(float(state[15]), .023)

    def test_exact_rgb_camera_names_masks_and_training_prompt_prefix(self):
        payload = sample_payload()
        obs, prompts = prepare_observation(payload)
        self.assertEqual(set(obs["image"]), set(IMAGE_MAP.values()))
        for img in obs["image"].values():
            np.testing.assert_array_equal(img[0, 0], [220, 0, 17])
        self.assertTrue(all(obs["image_mask"].values()))
        self.assertEqual(prompts["inputPrompt"], payload["prompt"])
        self.assertEqual(obs["prompt"], ROBOT_PREFIX + payload["prompt"])
        payload["prompt"] = obs["prompt"]
        obs2, _ = prepare_observation(payload)
        self.assertEqual(obs2["prompt"], payload["prompt"])

    def test_missing_images_prompt_or_bad_state_fail_before_policy(self):
        for change in [lambda p: p["images"].pop("left_wrist_camera"),
                       lambda p: p.update(prompt=""), lambda p: p.update(state=[0.] * 16),
                       lambda p: p["state"].__setitem__(6, -.0072),
                       lambda p: p["state"].__setitem__(0, float("nan")),
                       lambda p: p["images"].update(head_camera="badbase64")]:
            p = sample_payload(); change(p)
            with self.assertRaises(ValueError): prepare_observation(p)

    def test_delta_is_added_to_same_observation_once_not_cumulative(self):
        state = state14_to_canonical16(sample_payload()["state"])
        delta = np.zeros((3, 32))
        delta[:, :6] = [.01, .02, -.03, .04, -.05, .06]
        delta[:, 8:14] = [-.01, .02, -.03, .04, -.05, .06]
        delta[:, 7], delta[:, 15] = .033, .044
        delta[:, 6], delta[:, 14], delta[:, 16:] = 888, 999, 777
        actions, details = canonical_actions_to_joint14(delta, state, official_absolute=False)
        np.testing.assert_allclose(actions[:, :6], np.tile(state[:6]+delta[0, :6], (3, 1)), rtol=1e-6)
        np.testing.assert_allclose(actions[:, 7:13], np.tile(state[8:14]+delta[0, 8:14], (3, 1)), rtol=1e-6)
        np.testing.assert_allclose(actions[:, [6, 13]], [[.033, .044]]*3)
        np.testing.assert_array_equal(actions[0], actions[-1])
        self.assertFalse(details["clipping"]["applied"])
        self.assertEqual(details["discardedCanonicalSlots"], [6, 14])

    def test_official_absolute_actions_are_not_added_again(self):
        state = state14_to_canonical16(sample_payload()["state"])
        actions, _ = canonical_actions_to_joint14(np.tile(state, (2, 1)), state, official_absolute=True)
        np.testing.assert_allclose(actions, np.tile(sample_payload()["state"], (2, 1)), rtol=1e-6)

    def test_only_reviewed_official_absolute_mask_is_accepted(self):
        self.assertFalse(outputs_are_absolute([]))
        AbsoluteActions = type("AbsoluteActions", (), {})
        transform = AbsoluteActions(); transform.mask = JOINT_MASK16
        self.assertTrue(outputs_are_absolute([transform]))
        transform.mask = [True] * 16
        with self.assertRaises(ValueError): outputs_are_absolute([transform])
        with self.assertRaises(ValueError): outputs_are_absolute([object()])
        with self.assertRaises(ValueError): outputs_are_absolute([], [object()])

    def test_every_clip_is_reported_with_original_value_and_slot(self):
        state = state14_to_canonical16(sample_payload()["state"])
        raw = np.tile(state, (2, 1)).astype(np.float64)
        raw[0, 2] = .02
        raw[1, 5] = 3.
        raw[1, 7] = .12
        actions, details = canonical_actions_to_joint14(raw, state, official_absolute=True)
        self.assertEqual(float(actions[0, 2]), 0.)
        self.assertAlmostEqual(float(actions[1, 5]), 2.09439, places=6)
        self.assertAlmostEqual(float(actions[1, 6]), .08, places=6)
        clip = details["clipping"]
        self.assertEqual(clip["valueCount"], 3)
        self.assertEqual(clip["stepCount"], 2)
        self.assertEqual([(x["step"], x["index"], x["raw"]) for x in clip["entries"]], [(0, 2, .02), (1, 5, 3.), (1, 6, .12)])
        self.assertTrue(np.all(actions >= LOWER-1e-6))
        self.assertTrue(np.all(actions <= UPPER+1e-6))

    def test_no_nonfinite_or_silently_reshaped_actions(self):
        state = state14_to_canonical16(sample_payload()["state"])
        for bad in [np.zeros(16), np.zeros((1, 14)), np.zeros((1, 20)), np.zeros((0, 16)), np.full((1, 32), np.nan)]:
            with self.assertRaises(ValueError): canonical_actions_to_joint14(bad, state, official_absolute=False)

    def test_predict_preserves_observation_even_if_official_pipeline_mutates_and_reports_prompts(self):
        payload = sample_payload()
        original = state14_to_canonical16(payload["state"])
        class FakePolicy:
            def infer(self, obs):
                obs["state"][:] = 99  # Normalization/padding may mutate its copy.
                action = np.zeros((2, 32)); action[:, 7] = .01; action[:, 15] = .02
                return {"actions": action}
        adapter = object.__new__(Pi05Adapter)
        adapter._policy = FakePolicy()
        adapter._official_absolute = False
        adapter.metadata = {"normalization_sha256": "test-norm"}
        actions = adapter.predict(payload)
        np.testing.assert_allclose(actions[:, :6], np.tile(original[:6], (2, 1)))
        meta = adapter.last_prediction_metadata
        self.assertEqual(meta["inputPrompt"], payload["prompt"])
        self.assertEqual(meta["modelPrompt"], ROBOT_PREFIX + payload["prompt"])
        self.assertEqual(len(meta["inputPromptSha256"]), 64)
        adapter.reset()
        self.assertEqual(adapter.last_prediction_metadata, {})


if __name__ == "__main__":
    unittest.main()
