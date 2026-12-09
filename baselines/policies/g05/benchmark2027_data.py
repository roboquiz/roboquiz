"""Read the frozen LeRobot v3 EE20 population without shifting targets again.

G05-local copy of the audited EE20 affine/rotation boundary, not a training loop.
MP4 pixels are already standard RGB; XPolicyLab HDF5 image buffers never enter it.
"""

from __future__ import annotations

import os
import bisect
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

PHYSICAL_DIM = 20
INTERNAL_DIM = 27
HORIZON = 32
ROTATION = np.r_[3:9, 13:19]
CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
VALID_COLUMNS = ("supervision.ee_valid",)  # Authoritative repaired EE target validity, exactly as prior DM05
DATASET = os.path.join((os.environ.get("ROBOQUIZ_DATA_ROOT") or os.environ.get("ROBOEXAM_DATA_ROOT", "./data")), "dataset")
STATS_SHA = "5b6b714d1dd32bbaa8ffd603a8ff46f304c662c0bacd0ca0b506cbd7d1527155"

MIX24_DATASET = (os.environ.get("ROBOQUIZ_TRAIN_DATA_ROOT") or os.environ.get("ROBOEXAM_TRAIN_DATA_ROOT", "./data/clean2400"))
MIX24_STATS_SHA = "de359c963e7efc0773b6120bdff6c8173e0747a91eb9251f3732b58d87f626b4"
POPULATIONS = {
    DATASET: dict(episodes=2500, frames=3035608, valid_columns=VALID_COLUMNS,
                  head_camera="cam_head", stats="meta/stats.json", stats_sha256=STATS_SHA),
    MIX24_DATASET: dict(episodes=2400, frames=1437987, valid_columns=("action_valid",),
                       head_camera="cam_high", stats="meta/consumption_stats_ee20_affine.v1.json",
                       stats_sha256=MIX24_STATS_SHA),
}


def population_contract(root):
    key = str(Path(root).resolve())
    if key not in POPULATIONS:
        raise ValueError(f"Unaudited EE20 population: {key}")
    return POPULATIONS[key]


def sha256(path):
    with Path(path).open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
        return h.hexdigest()


class EE20Normalizer:
    """The frozen population affine q01/q99 normalization; rot6D stays identity.

    No clipping and no joint delta transform. Statistics are population-wide.
    """

    def __init__(self, path, expected_sha=None):
        self.path = Path(path)
        if expected_sha and sha256(path) != expected_sha:
            raise ValueError("Wrong training-population normalization SHA")
        self.stats = json.loads(self.path.read_text())
        self.affine = {}
        for key in ("observation.state", "action"):
            low = np.asarray(self.stats[key]["q01"], dtype=np.float32).reshape(-1)
            high = np.asarray(self.stats[key]["q99"], dtype=np.float32).reshape(-1)
            if low.shape != (PHYSICAL_DIM,) or not np.isfinite([low, high]).all():
                raise ValueError("Expected finite pooled 20D q01/q99")
            if "offset" in self.stats[key] and "scale" in self.stats[key]:
                offset = np.asarray(self.stats[key]["offset"], dtype=np.float32).reshape(-1)
                scale = np.asarray(self.stats[key]["scale"], dtype=np.float32).reshape(-1)
                if (
                    offset.shape != (20,)
                    or scale.shape != (20,)
                    or not np.isfinite([offset, scale]).all()
                    or (scale <= 0).any()
                ):
                    raise ValueError("Invalid frozen affine statistics")
                if (offset[ROTATION] != 0).any() or (scale[ROTATION] != 1).any():
                    raise ValueError("Rotation normalization must be identity")
            else:
                if expected_sha:
                    raise ValueError("Frozen training statistics must contain offset/scale")
                offset = (high + low) / 2
                scale = np.maximum((high - low) / 2, 1e-8)
                offset[ROTATION], scale[ROTATION] = 0, 1
            self.affine[key] = (offset, scale)

    def normalize(self, value, key):
        offset, scale = self.affine[key]
        return (np.asarray(value, dtype=np.float32) - offset) / scale

    def denormalize(self, value, key="action"):
        offset, scale = self.affine[key]
        return np.asarray(value, dtype=np.float32)[..., :PHYSICAL_DIM] * scale + offset


def action_chunk(table, start, horizon=HORIZON, valid_columns=VALID_COLUMNS,
                 action_key="action", pad_columns=()):
    """Current row is already the future control target; no +1 shift.

    Use the confirmed EE-valid flag, terminal flag, exclusive boundary, and dimension mask.
    source.native_action_valid/action_mask describe the original recorder, not the
    validity of the recovered EE target; they remain traceability columns.
    Sanitize invalid NaNs before normalization or any diffusion arithmetic.
    """
    length = table.num_rows
    idx = np.minimum(np.arange(start, start + horizon), length - 1)
    inside = np.arange(start, start + horizon) < length
    rows = table.take(idx.tolist()).to_pydict()
    active = inside.copy()
    for key in valid_columns:
        active &= np.asarray(rows[key], dtype=bool).reshape(-1)
    active &= ~np.asarray(rows["source.terminal_padding"], dtype=bool).reshape(-1)
    for key in pad_columns:
        if key in rows:
            active &= ~np.asarray(rows[key], dtype=bool).reshape(-1)
    raw = np.asarray(rows[action_key], dtype=np.float32)
    mask = np.broadcast_to(active[:, None], raw.shape).copy()
    if not np.isfinite(raw[mask]).all():
        raise ValueError("Nonfinite supervised control target")
    return np.where(mask, raw, 0), mask


def rot6d_to_matrix(value):
    """Column-major first two columns, Gram-Schmidt with explicit degeneracy rejection."""
    v = np.asarray(value, dtype=np.float64)
    a, b = v[..., :3], v[..., 3:6]
    norm_a = np.linalg.norm(a, axis=-1, keepdims=True)
    if not np.isfinite(v).all() or (norm_a < 1e-8).any():
        raise ValueError("Nonfinite or degenerate first rot6D column")
    x = a / norm_a
    y = b - np.sum(x * b, axis=-1, keepdims=True) * x
    norm_y = np.linalg.norm(y, axis=-1, keepdims=True)
    if (norm_y < 1e-8).any():
        raise ValueError("Collinear rot6D columns")
    y /= norm_y
    return np.stack((x, y, np.cross(x, y)), axis=-1)


def ee20_to_robodojo(value):
    from scipy.spatial.transform import Rotation

    v = np.asarray(value, dtype=np.float32)
    if v.shape[-1] != PHYSICAL_DIM or not np.isfinite(v).all():
        raise ValueError("Expected finite physical EE20")
    result = []
    for base in (0, 10):
        matrix = rot6d_to_matrix(v[..., base + 3 : base + 9])
        quat_xyzw = Rotation.from_matrix(matrix.reshape(-1, 3, 3)).as_quat()
        quat = quat_xyzw[:, [3, 0, 1, 2]].reshape(*v.shape[:-1], 4)
        result.extend((v[..., base : base + 3], quat, v[..., base + 9 : base + 10]))
    return np.concatenate(result, axis=-1).astype(np.float32)


class EE20Dataset(Dataset):
    action_key = "action"
    state_key = "observation.state"
    physical_dim = PHYSICAL_DIM
    embodiment = "robodojo_ee20"
    pad_columns = ()
    population = staticmethod(population_contract)

    @staticmethod
    def split(value):
        return split_parts(value)

    def __init__(self, root=DATASET, processor=None, action_size=HORIZON, is_training_set=True, **kwargs):
        import pyarrow.parquet as pq

        self.horizon = int(action_size)
        self.dataset_dirs = [str(root)]
        self.root = Path(root)
        self.contract = self.population(root)
        self.stats_path = self.root / self.contract["stats"]
        if sha256(self.stats_path) != self.contract["stats_sha256"]:
            raise ValueError("Population statistics identity mismatch")
        self.info = json.loads((self.root / "meta/info.json").read_text())
        if (self.info["fps"] != 25 or self.info["features"][self.action_key]["shape"] != [self.physical_dim]
                or self.info["features"][self.state_key]["shape"] != [self.physical_dim]):
            raise ValueError("Wrong dataset action/time contract")
        self.episodes = []
        for p in sorted((self.root / "meta/episodes").glob("*/*.parquet")):
            names = pq.read_schema(p).names
            metadata = [n for n in names if not n.startswith('stats/')]
            self.episodes.extend(pq.read_table(p, columns=metadata).to_pylist())
        self.ends = [e["dataset_to_index"] for e in self.episodes]
        if len(self.episodes) != self.contract["episodes"] or self.info["total_frames"] != self.contract["frames"] or self.ends[-1] != self.info["total_frames"]:
            raise ValueError("Wrong registered EE20 population or episode metadata")
        for i, e in enumerate(self.episodes):
            if (e["episode_index"] != i or e["dataset_to_index"] - e["dataset_from_index"] != e["length"]
                    or e["dataset_from_index"] != (0 if i == 0 else self.ends[i-1])):
                raise ValueError("Episode index/exclusive boundary mismatch")
        tasks = pq.read_table(self.root / "meta/tasks.parquet").to_pylist()
        self.tasks = {int(t["task_index"]): t["task"] for t in tasks}
        self.processor = processor

    def __len__(self):
        return self.info["total_frames"]

    @lru_cache(maxsize=2)
    def table(self, episode):
        import pyarrow.parquet as pq

        e = self.episodes[episode]
        path = self.root / self.info["data_path"].format(
            chunk_index=e["data/chunk_index"], file_index=e["data/file_index"]
        )
        t = pq.read_table(path)
        # File may contain multiple episodes. Select only this episode, preserving row order.
        import pyarrow.compute as pc

        t = t.filter(pc.equal(t["episode_index"], episode))
        if len(t) != e["length"]:
            raise ValueError("Parquet length differs from episode metadata")
        return t

    def raw(self, index):
        episode = bisect.bisect_right(self.ends, index)
        e = self.episodes[episode]
        local = index - e["dataset_from_index"]
        table = self.table(episode)
        row = table.slice(local, 1).to_pylist()[0]
        if row["index"] != index:
            raise ValueError("Global index mismatch")
        action, mask = action_chunk(table, local, self.horizon, self.contract["valid_columns"],
                                    action_key=self.action_key, pad_columns=self.pad_columns)
        language = self.tasks[int(row["task_index"])]
        if language not in e["tasks"]:
            raise ValueError("Task table and episode language disagree")
        return row, action, mask, language, e

    def images(self, local, episode):
        # The vendored native LeRobot reader owns MP4 RGB decoding. Raw XPL
        # HDF5 image buffers never enter this prepared-data path.
        from g05.data.lerobot.datasets.video_utils import decode_video_frames
        images = {}
        for cam in CAMERAS:
            source_cam = self.contract["head_camera"] if cam == "cam_head" else cam
            key = "observation.images." + source_cam
            path = self.root / self.info["video_path"].format(
                video_key=key, chunk_index=episode[f"videos/{key}/chunk_index"],
                file_index=episode[f"videos/{key}/file_index"],
            )
            target = episode[f"videos/{key}/from_timestamp"] + local / 25
            image = decode_video_frames(str(path), [target], 1 / 25, backend="pyav")
            images[cam] = (image * 255).round().to(torch.uint8)
        return images

    def set_processor(self, processor):
        self.processor = processor

    def get_dataset_stats(self, processor=None):
        # Never recompute statistics or rewrite the frozen population.
        return json.loads(self.stats_path.read_text())

    def __getitem__(self, index):
        row, action, mask, language, episode = self.raw(index)
        if self.processor is None:
            raise RuntimeError("Attach native processor before requesting pixels")
        data = {
            "action": self.split(torch.from_numpy(action)),
            "state": self.split(torch.tensor(row[self.state_key], dtype=torch.float32)[None]),
            "action_is_pad": torch.from_numpy(~mask.all(-1)),
            "state_is_pad": torch.zeros(1, dtype=torch.bool),
            "image_is_pad": torch.zeros(1, dtype=torch.bool),
            "images": self.images(index - episode["dataset_from_index"], episode),
            "idx": index, "task": language, "frequency": 25., "embodiment": self.embodiment,
        }
        return self.processor.preprocess(data)


PARTS = {"left_ee_pose": (0, 9), "left_gripper": (9, 10),
         "right_ee_pose": (10, 19), "right_gripper": (19, 20)}


def split_parts(value):
    return {key: value[..., a:b] for key, (a, b) in PARTS.items()}


class FrozenAffine:
    def __init__(self, path, expected_sha=STATS_SHA):
        self.affine = EE20Normalizer(path, expected_sha)

    def _apply(self, data, inverse=False):
        for field, stat in (("action", "action"), ("state", "observation.state")):
            if field not in data:
                continue
            off, scale = self.affine.affine[stat]
            for key, (a, b) in PARTS.items():
                if key not in data[field]:
                    continue
                value = data[field][key]
                o = torch.as_tensor(off[a:b], device=value.device, dtype=value.dtype)
                s = torch.as_tensor(scale[a:b], device=value.device, dtype=value.dtype)
                data[field][key] = value * s + o if inverse else (value - o) / s
        return data

    def forward(self, data):
        return self._apply(data)

    def backward(self, data):
        return self._apply(data, True)


# Native image transforms, action/state merger, sample builder and tokenization
# are preserved. Only the frozen affine normalization and validity boundary change.
from g05.data_processor.processor.galaxea_cot_processor import GalaxeaCoTProcessor


class EE20Processor(GalaxeaCoTProcessor):
    def __init__(self, stats_path, stats_sha256=STATS_SHA, **kwargs):
        self.stats_path = str(stats_path)
        self.stats_sha256 = str(stats_sha256)
        super().__init__(**kwargs)
        self.set_normalizer_from_stats()
        self.train()

    def set_normalizer_from_stats(self, dataset_stats=None):
        self._normalizer = FrozenAffine(self.stats_path, self.stats_sha256)

    def preprocess(self, data):
        if "action" in data:
            valid = ~data["action_is_pad"]
            for key, value in data["action"].items():
                if not torch.isfinite(value[valid]).all():
                    raise ValueError("Nonfinite valid EE control target")
                data["action"][key] = torch.where(valid[:, None], value, 0.)
        sample = super().preprocess(data)
        if 'action' not in sample:
            # Observation-only requests still need the same inactive action
            # slots as training. This profile has identical state/action layout.
            sample['action_dim_is_pad'] = sample['proprio_dim_is_pad'].clone()
        if "action" in sample:
            valid = ~sample["action_is_pad"][:, None] & ~sample["action_dim_is_pad"][None]
            sample["action"] = torch.where(valid, sample["action"], 0.)
            sample["samples"]["action"]["value"] = sample["action"]
        return sample


def mask_ar_labels(labels, action_pad_masks):
    """ActionCodec mixes the32-step chunk: do not invent frame->token mapping.

    Any invalid frame masks the whole AR target for that sample. FM retains
    every valid frame. Input actions were sanitized before native tokenization.
    """
    return torch.where(action_pad_masks.any(-1)[:,None], -100, labels)
