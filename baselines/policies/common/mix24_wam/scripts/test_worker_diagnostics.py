"""Worker-stage diagnostics: slow operation reports identity and location."""
from pathlib import Path
import sys
import tempfile
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent / 'legacy'))
from worker_diagnostics import WorkerTrace


class WorkerDiagnosticsTest(unittest.TestCase):
    def test_stall_reports_file_episode_and_worker(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = WorkerTrace(directory, rank=18, worker=2, timeout=0.1, sample_limit=1)
            try:
                trace.begin(index=123, episode=2139, scene='test_scene', start=79)
                trace.mark('video_decode', camera='cam_high', path='/fake/sample.mp4')
                deadline = time.monotonic() + 3
                while time.monotonic() < deadline:
                    if '[DATA STALL]' in trace.path.read_text():
                        break
                    time.sleep(0.025)
                contents = trace.path.read_text()
                for text in ('[DATA STALL]', '"rank": 18', '"worker": 2',
                             '"episode": 2139', '"stage": "video_decode"',
                             '"camera": "cam_high"', '/fake/sample.mp4'):
                    self.assertIn(text, contents)
            finally:
                trace.finish()
                trace.stop.set()
                trace.thread.join(timeout=2)
                trace.stream.close()


if __name__ == '__main__':
    unittest.main()
