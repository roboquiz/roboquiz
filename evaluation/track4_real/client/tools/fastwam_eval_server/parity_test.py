"""CPU parity against the actual real3 training reader, using saved RGB observations.

The source reader's decoder is supplied deterministic frames so its own image,
state, action and text transformations run without opening the training corpus.
No model is created and no robot IO is imported.
"""
import argparse
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.fastwam_eval_server.adapter import (
    FastWAMAdapter, CAMERAS, PREFIX, convert_actions, load_statistics, prepare_observation,
)
from tools.pi05_eval_server.adapter import _decode_rgb, state14_to_canonical16, WIRE_INDICES


class Frames:
    def __init__(self, rgb):
        self.rgb = rgb
        self.streams = SimpleNamespace(video=[SimpleNamespace(time_base=1 / 30)])

    def seek(self, *args, **kwargs):
        pass

    def decode(self, stream):
        for index in range(100):
            yield SimpleNamespace(time=index / 30, to_ndarray=lambda format: self.rgb)

    def close(self):
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--aha-source", required=True)
    parser.add_argument("--stats", required=True)
    parser.add_argument("--observation", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    sys.path[:0] = [str(Path(args.source) / "src"), str(Path(args.aha_source) / "src")]
    from fastwam.datasets.lerobot.robomind_v3_dataset import RoboMINDV3Dataset, _canonical, _FIELDS
    from ahawam.datasets.robomind_v3 import RoboMINDV3AHAWAMDataset

    payload = json.loads(Path(args.observation).read_text())
    payload["state"] = payload.get("state", payload["joint14"])
    stats = load_statistics(args.stats)
    image, state, prompt = prepare_observation(payload, stats)
    q = np.asarray(payload["state"], np.float32)
    streams = {}
    for side in ("puppet", "master"):
        for name, values in (("left_arm", q[:6]), ("left_grip", q[6:7]),
                             ("right_arm", q[7:13]), ("right_grip", q[13:14])):
            streams[_FIELDS[name].format(side=side)] = np.repeat(values[None], 100, axis=0)
    canonical = _canonical(streams, "puppet", 6, True)
    np.testing.assert_array_equal(canonical[0], state14_to_canonical16(q))
    target = _canonical(streams, "master", 6, True)
    names = ("camera_head", "camera_wrist_left", "camera_wrist_right")
    ds = {"info": {"features": dict.fromkeys(names), "video_path": "{video_key}.mp4"},
          "root": Path("/reader_parity_fixture"), "fps": 30, "emb": "agilex", "task": payload["prompt"],
          "bases": {(0, 0): 0}, "tables": {(0, 0): {"state": canonical, "action": target}}}
    ep = {"data/chunk_index": 0, "data/file_index": 0, "dataset_from_index": 0,
          "length": 100, "tasks": [payload["prompt"]]}
    for name in names:
        for key in ("chunk_index", "file_index", "from_timestamp"):
            ep[f"videos/{name}/{key}"] = 0
    reader = RoboMINDV3Dataset.__new__(RoboMINDV3Dataset)
    reader._video_cache = OrderedDict((ds["root"] / (name + ".mp4"), Frames(_decode_rgb(payload["images"][cam], cam)))
                                     for name, cam in zip(names, CAMERAS))
    reader._max_video_cache = 12
    reader._locate = lambda index: (ds, ep, index)
    for name, value in stats.items():
        setattr(reader, name, value)
    reader.num_obs_frames, reader.action_horizon, reader.video_stride = 33, 32, 4
    reader.context_len, reader._context_cache = 128, {}
    with tempfile.TemporaryDirectory() as temp:
        reader.text_embedding_cache_dir = Path(temp)
        embedding = torch.arange(128 * 4096, dtype=torch.float32).reshape(128, 4096) / 4096
        mask = torch.arange(128) < 104
        digest = hashlib.sha256(prompt.encode()).hexdigest()
        torch.save({"context": embedding, "mask": mask}, Path(temp) / (digest + ".t5_len128.wan22ti2v5b.pt"))
        sample = reader[0]
        torch.testing.assert_close(image[0], sample["video"][:, 0], rtol=0, atol=0)
        torch.testing.assert_close(state, sample["proprio"][0], rtol=0, atol=0)
        assert prompt == sample["prompt"] == PREFIX + payload["prompt"]
        adapter = FastWAMAdapter.__new__(FastWAMAdapter)
        adapter.text_cache, adapter.contexts = Path(temp), {}
        context, context_mask, _ = adapter._context(prompt)
        torch.testing.assert_close(context[0], sample["context"], rtol=0, atol=0)
        torch.testing.assert_close(context_mask[0], sample["context_mask"], rtol=0, atol=0)
        _, detail = convert_actions(sample["action"].numpy(), stats)
        np.testing.assert_allclose(detail["rawJoint14Actions"], target[:32, WIRE_INDICES], atol=2e-7)
        reader.num_obs_frames, reader.action_horizon, reader.video_stride = 65, 64, 8
        aha = RoboMINDV3AHAWAMDataset.__new__(RoboMINDV3AHAWAMDataset)
        aha.reader, aha.num_frames, aha.action_video_freq_ratio, aha.num_history_frames = reader, 65, 8, 6
        aha_sample = aha[0]
        torch.testing.assert_close(image[0], aha_sample["video"][:, 0], rtol=0, atol=0)
        torch.testing.assert_close(state, aha_sample["proprio"][0], rtol=0, atol=0)
        assert int(aha_sample["video_history_valid_len"]) == 0
    # Predictions outside gripper hardware range retain explicit raw evidence.
    normalized = np.zeros((1, 16), np.float32)
    normalized[0, 7] = (-.01 - stats["action_mean"][7]) / stats["action_std"][7]
    wire, detail = convert_actions(normalized, stats)
    assert detail["rawJoint14Actions"][0][6] < 0 and wire[0, 6] == 0
    assert any(entry["index"] == 6 for entry in detail["clipping"]["entries"])
    invalid = q.copy(); invalid[6] = -.0072
    try:
        state14_to_canonical16(invalid)
        raise AssertionError("Negative observed gripper was silently accepted")
    except ValueError:
        pass
    result = {"passed": True, "cudaInitialized": torch.cuda.is_initialized(),
              "checks": ["actual_training_reader_uint8_mosaic_exact", "puppet_canonical16_exact",
                         "normalized_state_exact", "training_prompt_exact", "T5_padding_mask_exact",
                         "absolute_master_action_roundtrip_no_delta", "AHA_first_frame_empty_history",
                         "raw_out_of_range_prediction_preserved", "negative_feedback_rejected"],
              "trainingReader": str(Path(sys.modules[RoboMINDV3Dataset.__module__].__file__).resolve()),
              "observation": args.observation}
    Path(args.output).write_text(json.dumps(result, indent=2))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
