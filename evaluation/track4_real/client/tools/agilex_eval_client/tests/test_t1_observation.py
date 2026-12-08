"""Offline T1 synchronization checks; no ROS, sockets, or hardware commands."""
import base64
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout

from tools.agilex_eval_client.t1_observation import (
    CAMERAS, PROTOCOL, T1CameraCapture, T1StartGate, T1SyncError, atomic_json,
    temporal_capability,
)
from tools.agilex_eval_client.chunk_playback import execute_chunked_rollout
from tools.agilex_eval_client.tests.test_chunk_playback import (
    FakeClient, FakePublisher, FakeReader, chunk, metadata, response, vector,
)


class Clock:
    def __init__(self):
        self.now = 1000.
        self.tick = lambda: None

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds
        self.tick()


def descriptor(directory, count=3):
    value = {'protocol': PROTOCOL, 'sessionId': 'session-1', 'nonce': 'nonce-1',
             'parentPid': 22, 'timeoutSec': 120., 'colorDurationSec': 2.,
             'colorCount': count, 'sequenceDurationSec': 2.*count,
             'policyMode': 'per_color_inference_gated',
             'displayEventsPath': str(directory.parent/'rgb_display_events.jsonl')}
    atomic_json(directory/'session.json', value)
    return value


class PlaybackFixture:
    """A player that never advances before both minimum duration and ACK."""
    def __init__(self, directory, clock, desc):
        self.directory, self.clock, self.desc = directory, clock, desc
        self.index, self.shown_at, self.transitions = -1, 0., []
        self.cancel_after_ready = False
        self.wrong_nonce = False
        clock.tick = self.tick

    def display(self, index):
        self.index, self.shown_at = index, self.clock()
        self.transitions.append((index, self.clock()))
        event = {'type': 'display_submitted', 'index': index,
                 'phase': 'black' if index == self.desc['colorCount'] else 'color',
                 'sessionId': self.desc['sessionId'],
                 'nonce': 'wrong' if self.wrong_nonce else self.desc['nonce'],
                 'wallTimeSec': self.clock(), 'monotonicTimeSec': self.clock()}
        with Path(self.desc['displayEventsPath']).open('a') as handle:
            handle.write(json.dumps(event)+'\n')

    def tick(self):
        if self.index == -1 and (self.directory/'client_ready.json').exists():
            if self.cancel_after_ready:
                atomic_json(self.directory/'cancel.json', self.desc)
                return
            self.display(0)
        if 0 <= self.index < self.desc['colorCount']:
            ack = self.directory/f'color_{self.index:04d}_ack.json'
            if ack.exists() and self.clock()-self.shown_at >= self.desc['colorDurationSec']:
                self.display(self.index+1)
        if (self.directory/'observation_complete.json').exists():
            atomic_json(self.directory/'execute.json', {**self.desc, 'kind': 'execute_permit'})


class ObservationReader:
    timeout = 2.

    def __init__(self, clock):
        self.clock = clock
        self.t1_capture = None
        self.color_sources = []
        self.history_payload = None

    def start_t1_capture(self, gate):
        self.t1_capture = T1CameraCapture(gate.directory.parent/'t1_observation_frames.jsonl',
                                          clock=self.clock, wall=self.clock)

    def add(self):
        for camera in CAMERAS:
            self.t1_capture.append(camera, f'{camera}-{self.clock()}'.encode(), source_stamp=self.clock())

    def read(self, mode):
        self.add()
        return {camera: 'black' for camera in CAMERAS}, vector()

    def capture_first_t1_observation(self, mode, after, before, gate):
        self.clock.sleep(max(.01, after-self.clock())+.02)
        self.add()
        rows = self.t1_capture.snapshot(after_wall=after, before_wall=before,
                                        check=gate.check, sleep=self.clock.sleep)
        images = {camera: base64.b64encode(row['data']).decode() for camera, row in rows.items()}
        self.color_sources.append(copy.deepcopy(images))
        return (images, vector()), {camera: self.t1_capture.provenance(row) for camera, row in rows.items()}

    def read_joint_state(self):
        return vector()

    def attach_policy_history(self, payload):
        if self.history_payload is not None:
            payload['observation_history'] = copy.deepcopy(self.history_payload)
        return payload


class ObservationClient:
    def __init__(self, clock):
        self.clock, self.requests = clock, []
        self.after_predict = lambda: None

    def predict_chunk(self, payload):
        self.requests.append(copy.deepcopy(payload))
        self.clock.sleep(.25)
        self.after_predict()
        return response(chunk(start=.1*len(self.requests), length=3), len(self.requests))


class T1ObservationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name)/'t1_sync'
        self.directory.mkdir()
        self.desc = descriptor(self.directory)
        self.clock = Clock()
        self.gate = T1StartGate(self.directory, clock=self.clock, wall=self.clock,
                                sleep=self.clock.sleep, parent_alive=lambda _: True)
        self.player = PlaybackFixture(self.directory, self.clock, self.desc)
        self.reader = ObservationReader(self.clock)
        self.client = ObservationClient(self.clock)

    def tearDown(self):
        self.gate.close()
        if self.reader.t1_capture:
            self.reader.t1_capture.close()
        self.temp.cleanup()

    def prepare(self, metadata_value=None):
        with redirect_stdout(io.StringIO()):
            return self.gate.prepare(self.reader, 'joint', metadata_value or metadata(),
                                     self.client, 'Remember the lights.', measured_joints=True)

    def test_each_color_is_inferred_before_ack_and_only_last_chunk_retained(self):
        retained = self.prepare()
        self.assertEqual(len(self.client.requests), 3)
        self.assertEqual(retained['response']['inferenceIndex'], 3)
        self.assertEqual(retained['response']['actions'], chunk(.1*3, length=3))
        for i, request in enumerate(self.client.requests):
            self.assertEqual(request['prompt'], 'Remember the lights.')
            self.assertEqual(request['images']['head_camera'], self.reader.color_sources[i]['head'])
            self.assertNotIn('sequence', request)
            ack = json.loads((self.directory/f'color_{i:04d}_ack.json').read_text())
            self.assertEqual(ack['inferenceIndex'], i+1)
            self.assertFalse(ack['commandPublished'])
        self.assertGreaterEqual(self.player.transitions[1][1]-self.player.transitions[0][1], 2.)
        complete = json.loads((self.directory/'observation_complete.json').read_text())
        self.assertEqual(complete['completedColorCount'], 3)
        self.assertEqual(complete['observationOnlyChunks'], 2)
        self.assertTrue(complete['lastChunkRetained'])
        self.assertTrue(complete['finalBlackConfirmed'])
        self.assertFalse(complete['temporalCapability']['fullSequenceModelConsumptionVerified'])
        records = [json.loads(line) for line in (self.directory.parent/'t1_observation_inferences.jsonl').read_text().splitlines()]
        self.assertEqual([r['observationOnly'] for r in records], [True, True, False])
        self.assertTrue(all(r['modelConsumed'] and not r['commandPublished'] for r in records))

    def test_retained_chunk_executes_fully_without_black_reprediction_then_reobserves(self):
        retained = self.prepare()
        clock = self.clock
        reader = FakeReader()
        client = FakeClient([chunk(.7, length=2)], clock)
        publisher = FakePublisher(clock)
        trace, commands, chunks = io.StringIO(), io.StringIO(), io.StringIO()
        with redirect_stdout(io.StringIO()):
            count = execute_chunked_rollout(client, reader, publisher, trace, commands,
                instruction='Remember the lights.', max_steps=4, control_frequency=10,
                initial_observation_prediction=retained, chunk_trace=chunks,
                clock=clock, wall=clock, sleep=clock.sleep)
        self.assertEqual(count, 4)
        self.assertEqual(len(client.requests), 1)
        self.assertEqual(reader.calls, ['joint'])
        rows = [json.loads(line) for line in trace.getvalue().splitlines()]
        self.assertEqual([r['rawAction'] for r in rows[:3]], retained['response']['actions'])
        chunk_rows = [json.loads(line) for line in chunks.getvalue().splitlines()]
        self.assertEqual(chunk_rows[0]['observationSource'], 't1_final_color_retained')

    def test_native_history_payload_passes_through_without_sampling_changes(self):
        original = {'protocol': 'rgb_time_history_v1', 'frames': {'head_camera': [1, 2, 3, 4, 5, 6]},
                    'intervalSec': 20/30}
        self.reader.history_payload = original
        meta = {**metadata(), 'observation_history': {'protocol': 'rgb_time_history_v1', 'frames': 6, 'interval_sec': 20/30}}
        self.prepare(meta)
        self.assertTrue(all(r['observation_history'] == original for r in self.client.requests))
        capability = temporal_capability(meta, 8.)
        self.assertAlmostEqual(capability['nativeHistoryWindowSec'], 10/3)
        self.assertFalse(capability['sequenceFitsNativeWindow'])

    def test_cancel_before_first_color_never_predicts(self):
        self.player.cancel_after_ready = True
        with self.assertRaisesRegex(T1SyncError, 'cancelled'):
            self.prepare()
        self.assertFalse(self.client.requests)
        self.assertFalse((self.directory/'observation_complete.json').exists())

    def test_cancel_during_inference_never_acknowledges_or_permits(self):
        self.client.after_predict = lambda: atomic_json(self.directory/'cancel.json', self.desc)
        with self.assertRaisesRegex(T1SyncError, 'cancelled'):
            self.prepare()
        self.assertFalse((self.directory/'color_0000_ack.json').exists())
        self.assertFalse((self.directory/'observation_complete.json').exists())

    def test_wrong_session_display_cannot_start_prediction(self):
        self.player.wrong_nonce = True
        with self.assertRaisesRegex(T1SyncError, 'another session'):
            self.prepare()
        self.assertFalse(self.client.requests)

    def test_parent_exit_and_invalid_permit_are_rejected(self):
        self.gate.parent_alive = lambda _: False
        with self.assertRaisesRegex(T1SyncError, 'orchestrator exited'):
            self.gate.check()
        self.gate.parent_alive = lambda _: True
        atomic_json(self.directory/'execute.json', {**self.desc, 'nonce': 'other'})
        with self.assertRaisesRegex(T1SyncError, 'another session'):
            self.gate.wait_record('execute.json')


class CaptureTests(unittest.TestCase):
    def test_real_frame_window_three_cameras_and_bounded_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            clock = Clock()
            capture = T1CameraCapture(Path(directory)/'frames.jsonl', clock=clock, wall=clock, max_frames=5)
            try:
                for i in range(100):
                    for camera in CAMERAS:
                        capture.append(camera, f'{camera}-{i}'.encode(), source_stamp=clock())
                    clock.sleep(.01)
                self.assertTrue(all(len(rows) == 5 for rows in capture.rows.values()))
                selected = capture.snapshot(after_wall=1000.95, before_wall=1001.1, sleep=clock.sleep)
                self.assertEqual(set(selected), set(CAMERAS))
                records = [json.loads(line) for line in (Path(directory)/'frames.jsonl').read_text().splitlines()]
                self.assertEqual(len(records), 30)
                self.assertTrue(all('data' not in record and record['captureOnly'] for record in records))
            finally:
                capture.close()

    def test_stale_source_rejected_and_missing_third_camera_times_out(self):
        with tempfile.TemporaryDirectory() as directory:
            clock = Clock()
            capture = T1CameraCapture(Path(directory)/'frames.jsonl', clock=clock, wall=clock)
            try:
                for camera in CAMERAS[:2]:
                    capture.append(camera, b'actual', source_stamp=clock())
                with self.assertRaisesRegex(T1SyncError, 'three fresh'):
                    capture.snapshot(timeout=.1, sleep=clock.sleep)
                capture.append('right_wrist', b'old', source_stamp=clock()-1)
                with self.assertRaisesRegex(T1SyncError, 'stale'):
                    capture.snapshot(sleep=clock.sleep)
            finally:
                capture.close()


if __name__ == '__main__':
    unittest.main()
