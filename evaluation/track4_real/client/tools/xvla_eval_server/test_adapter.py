import asyncio
import base64
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from .adapter import (wire_to_native_state, native_to_wire_actions, decode_images,
                      validate_training_metadata, CAMERAS)
from tools.openwam_eval_server.server import OpenWAMEEJSONServer


def pair_state():
    # Nonidentity, non-axis-aligned rotations prevent an accidental identity-only pass.
    matrices = Rotation.from_euler('xyz', [[.4, -.3, .8], [-.2, .6, -.5]]).as_matrix()
    wire, native = [], []
    for i, rotation in enumerate(matrices):
        position = [.17 + i * .02, -.08, .21]
        opening = [.25, .8][i]
        wire.extend(position + rotation[:, 0].tolist() + rotation[:, 1].tolist() + [opening])
        native.extend(position + rotation[:, :2].reshape(-1).tolist() + [1 - opening])
    return np.array(wire), np.array(native)


class AdapterTests(unittest.TestCase):
    def test_layout_matches_matrix_definition_for_both_arms(self):
        wire, native = pair_state()
        np.testing.assert_allclose(wire_to_native_state(wire), native, atol=1e-7)
        np.testing.assert_allclose(native_to_wire_actions(native[None])[0], wire, atol=1e-7)

    def test_absolute_positions_and_full_horizon_preserved(self):
        _, native = pair_state()
        chunk = np.tile(native, (30, 1))
        chunk[:, 0] += np.arange(30) * .001
        chunk[:, 12] -= np.arange(30) * .002
        wire = native_to_wire_actions(chunk)
        self.assertEqual(wire.shape, (30, 20))
        np.testing.assert_allclose(wire[:, [0, 1, 2, 10, 11, 12]],
                                   chunk[:, [0, 1, 2, 10, 11, 12]], atol=1e-7)

    def test_gripper_semantics_open_closed_are_inverted_once(self):
        wire, native = pair_state()
        wire[[9, 19]] = [0, 1]
        np.testing.assert_array_equal(wire_to_native_state(wire)[[9, 19]], [1, 0])
        native[[9, 19]] = [0, 1]
        np.testing.assert_array_equal(native_to_wire_actions(native[None])[0, [9, 19]], [1, 0])

    def test_no_silent_gripper_clipping_or_nonfinite_pose(self):
        wire, _ = pair_state()
        for index, invalid in [(9, -.01), (19, 1.01), (0, np.nan), (13, np.inf)]:
            value = wire.copy()
            value[index] = invalid
            with self.assertRaises(ValueError):
                wire_to_native_state(value)
            with self.assertRaises(ValueError):
                native_to_wire_actions(value[None])

    def test_shapes_and_boolean_state_rejected(self):
        for value in [np.zeros(14), np.zeros((1, 20)), np.ones(20, dtype=bool)]:
            with self.assertRaises(ValueError):
                wire_to_native_state(value)
        for value in [np.zeros((0, 20)), np.zeros((2, 14)), np.zeros(20)]:
            with self.assertRaises(ValueError):
                native_to_wire_actions(value)

    def test_camera_order_and_rgb_are_preserved(self):
        images = {}
        colors = [(231, 12, 3), (4, 215, 6), (7, 8, 190)]
        for key, color in zip(CAMERAS, colors):
            buffer = io.BytesIO()
            Image.new('RGB', (9, 7), color).save(buffer, format='PNG')
            images[key] = base64.b64encode(buffer.getvalue()).decode()
        decoded = decode_images({'images': images})
        self.assertEqual([value.getpixel((0, 0)) for value in decoded], colors)
        images.pop(CAMERAS[1])
        with self.assertRaises(ValueError):
            decode_images({'images': images})

    def test_metadata_rejects_wrong_embodiment_contract(self):
        meta = {'dataset_name': 'robomind-real-v3', 'datalist': [
            {'embodiment': 'agilex', 'domain_id': 16, 'gripper_open_width': .08,
             'qdur': 4.0, 'episodes': [0, 1]}]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'meta.json'
            path.write_text(json.dumps(meta))
            self.assertEqual(validate_training_metadata(path)['agilexEpisodeCount'], 2)
            for key, value in [('domain_id', 0), ('gripper_open_width', .05), ('qdur', 3)]:
                bad = json.loads(json.dumps(meta))
                bad['datalist'][0][key] = value
                path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    validate_training_metadata(path)
            meta['idx_for_delta'] = [0, 1, 2]
            path.write_text(json.dumps(meta))
            with self.assertRaises(ValueError):
                validate_training_metadata(path)

    def test_protocol_advertises_xvla_and_correct_training_time(self):
        class Fake:
            metadata = {'model_name': 'xvla', 'checkpoint': '/test/xvla/ckpt-30000',
                        'representation': 'eef', 'action_dim': 20, 'action_frame': 'per_arm_base'}
        server = OpenWAMEEJSONServer(Fake(), action_dt=4 / 30)
        ping = asyncio.run(server.handle_message({'type': 'ping'}))
        self.assertEqual(ping['model_name'], 'xvla')
        self.assertEqual(ping['action_dt'], 4 / 30)
        self.assertEqual(ping['action_space'], 'absolute')


if __name__ == '__main__':
    unittest.main()
