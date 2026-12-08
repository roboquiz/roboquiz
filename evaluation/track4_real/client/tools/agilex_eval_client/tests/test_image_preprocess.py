"""Camera wire-contract checks for opt-in training-compatible preprocessing."""
import base64
import io
import unittest

import numpy as np
from PIL import Image, UnidentifiedImageError

from tools.agilex_eval_client.image_preprocess import encode_camera_observation
from tools.agilex_eval_client.run import build_parser


def encoded(image, format='PNG'):
    stream = io.BytesIO()
    image.save(stream, format=format)
    return stream.getvalue()


class ImagePreprocessTests(unittest.TestCase):
    def test_default_raw_mode_preserves_existing_jpeg_bytes(self):
        data = encoded(Image.new('RGB', (1280, 720), (230, 20, 80)), 'JPEG')
        for camera in ('head', 'left_wrist', 'right_wrist'):
            self.assertEqual(base64.b64decode(encode_camera_observation(data, camera)), data)
        args = build_parser().parse_args(['--uri', 'ws://localhost', '--instruction', 'test'])
        self.assertEqual(args.image_preprocess, 'raw')

    def test_opt_in_uses_training_slot_dimensions_and_lossless_rgb_png(self):
        # Distinct red/blue channels catch the RGB/BGR mistake that shape checks miss.
        data = encoded(Image.new('RGB', (1280, 720), (231, 37, 79)))
        for camera, size in [('head', (320, 256)), ('left_wrist', (160, 128)), ('right_wrist', (160, 128))]:
            with self.subTest(camera=camera):
                raw = base64.b64decode(encode_camera_observation(data, camera, 'openwam-lshape'))
                image = Image.open(io.BytesIO(raw))
                self.assertEqual(image.format, 'PNG')
                self.assertEqual(image.mode, 'RGB')
                self.assertEqual(image.size, size)
                np.testing.assert_array_equal(np.asarray(image), np.broadcast_to([231, 37, 79], (*size[::-1], 3)))

    def test_already_sized_rgb_is_not_modified_or_jpeg_encoded(self):
        rng = np.random.default_rng(231506)
        source = rng.integers(0, 256, size=(128, 160, 3), dtype=np.uint8)
        data = encoded(Image.fromarray(source))
        raw = base64.b64decode(encode_camera_observation(data, 'right_wrist', 'openwam-lshape'))
        restored = np.asarray(Image.open(io.BytesIO(raw)))
        np.testing.assert_array_equal(restored, source)

    def test_resize_preserves_spatial_order_and_all_of_camera_view(self):
        # Four distinct corners catch cropping, reflection, and channel reorder.
        source = np.zeros((720, 1280, 3), dtype=np.uint8)
        source[:360, :640] = [255, 0, 0]
        source[:360, 640:] = [0, 255, 0]
        source[360:, :640] = [0, 0, 255]
        source[360:, 640:] = [255, 255, 0]
        raw = base64.b64decode(encode_camera_observation(encoded(Image.fromarray(source)), 'head', 'openwam-lshape'))
        result = np.asarray(Image.open(io.BytesIO(raw)))
        np.testing.assert_array_equal(result[[0, 0, -1, -1], [0, -1, 0, -1]],
                                      [[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0]])

    def test_invalid_modes_and_corrupt_images_fail_before_inference(self):
        for args in [(b'data', 'head', 'unknown'), (b'data', 'unknown', 'raw'), (b'', 'head', 'raw')]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                encode_camera_observation(*args)
        with self.assertRaises(UnidentifiedImageError):
            encode_camera_observation(b'not an image', 'head', 'openwam-lshape')
        args = build_parser().parse_args(['--uri', 'ws://localhost', '--instruction', 'test',
                                         '--image-preprocess', 'openwam-lshape'])
        self.assertEqual(args.image_preprocess, 'openwam-lshape')


if __name__ == '__main__':
    unittest.main()
