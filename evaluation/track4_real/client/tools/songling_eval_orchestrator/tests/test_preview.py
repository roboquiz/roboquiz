import io
import tempfile
import time
import unittest
from pathlib import Path

from PIL import Image

from tools.songling_eval_orchestrator.app import create_app
from tools.tianyi_eval_orchestrator.app import create_app as create_tianyi_app


class PreviewTest(unittest.TestCase):
    def test_preview_is_bounded_and_raw_frame_is_unchanged(self):
        for factory in (create_app, create_tianyi_app):
            with self.subTest(factory=factory.__module__), tempfile.TemporaryDirectory() as temp:
                app = factory(Path(temp) / 'config.json', start_ros=False)
                ros = app.extensions['eval_ros']
                buf = io.BytesIO()
                Image.new('RGB', (1920, 1080), 'blue').save(buf, format='JPEG', quality=95)
                raw = buf.getvalue()
                for name in ('front', 'reset'):
                    ros.frames[name].update(data=raw, sequence=1, received=time.monotonic())
                response = app.test_client().get('/live/front.jpg')
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.headers['Cache-Control'], 'no-store')
                self.assertEqual(Image.open(io.BytesIO(response.data)).size, (640, 360))
                self.assertIs(ros.frames['front']['data'], raw)
                self.assertEqual(response.data, ros.snapshot('reset'))

    def test_missing_stale_and_unknown_frames_fail_promptly(self):
        with tempfile.TemporaryDirectory() as temp:
            app = create_app(Path(temp) / 'config.json', start_ros=False)
            client = app.test_client()
            self.assertEqual(client.get('/live/front.jpg').status_code, 503)
            self.assertEqual(client.get('/live/not-a-camera.jpg').status_code, 404)
            app.extensions['eval_ros'].frames['front'].update(data=b'old', sequence=1, received=time.monotonic()-10)
            self.assertEqual(client.get('/live/front.jpg').status_code, 503)


if __name__ == '__main__':
    unittest.main()
