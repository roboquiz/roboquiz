"""Read the frozen LeRobot v3 EE20 population without shifting targets again.

This is the OpenDM dataset/processor boundary, not another training loop.
MP4 pixels are already standard RGB; XPolicyLab HDF5 image buffers never enter it.
"""

from __future__ import annotations

import bisect
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

PHYSICAL_DIM = 20
INTERNAL_DIM = 32
HORIZON = 50
ROTATION = np.r_[3:9, 13:19]
CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
VALID_COLUMNS = ("supervision.ee_valid",)  # Authoritative repaired EE target validity, exactly as prior DM05
CURATED_DATASET_NAME = "pi05_ee20_curated25_clean100_control25hz_gripper01_20261010_v4"
DATASET = os.path.join((os.environ.get("ROBOQUIZ_DATA_ROOT") or os.environ.get("ROBOEXAM_DATA_ROOT", "./data")), CURATED_DATASET_NAME)
STATS_SHA = "5b6b714d1dd32bbaa8ffd603a8ff46f304c662c0bacd0ca0b506cbd7d1527155"
STATS_RELATIVE = "meta/stats.json"
EPISODES = 2500
STATE_GRIPPER = "past command normalized01"
DATASET = os.environ.get("DM05_DATASET_ROOT", DATASET)
MIX24 = (os.environ.get("ROBOQUIZ_TRAIN_DATA_ROOT") or os.environ.get("ROBOEXAM_TRAIN_DATA_ROOT", "./data/clean2400"))
if DATASET == MIX24:
    CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
    VALID_COLUMNS = ("action_valid",)
    STATS_RELATIVE = "meta/consumption_stats_ee20_affine.v1.json"
    STATS_SHA = "de359c963e7efc0773b6120bdff6c8173e0747a91eb9251f3732b58d87f626b4"
    EPISODES = 2400
    STATE_GRIPPER = "recorded current gripper normalized01"
elif Path(DATASET).name != CURATED_DATASET_NAME:
    raise ValueError("Unqualified DM05 dataset profile")



def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class EE20Normalizer:
    """The prior DM05 affine q01/q99 normalization; rot6D stays identity.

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


def action_chunk(table, start, horizon=HORIZON, valid_columns=None):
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
    for key in (VALID_COLUMNS if valid_columns is None else valid_columns):
        active &= np.asarray(rows[key], dtype=bool).reshape(-1)
    active &= ~np.asarray(rows["source.terminal_padding"], dtype=bool)
    raw = np.asarray(rows["action"], dtype=np.float32)
    mask = np.broadcast_to(active[:, None], raw.shape).copy()
    if "action.mask" in rows:
        dimensions = np.asarray(rows["action.mask"], dtype=bool)
        if dimensions.shape != raw.shape:
            raise ValueError("Physical action mask shape mismatch")
        mask &= dimensions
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


class EE20Processor:
    physical_dim = PHYSICAL_DIM

    def __init__(self, processor, normalizer, max_length=1024):
        from opendm.data.transforms import ChatTokenization

        self.processor = processor
        self.normalizer = normalizer
        self.tokenize = ChatTokenization(
            processor,
            image_keys=["images_1", "images_2", "images_3"],
            max_length=max_length,
            add_state=True,
            is_history=False,
        )

    def observation(self, images, state, instruction):
        # Same 448px letterbox as the confirmed LeRobot DM05 pipeline.
        from PIL import ImageOps

        sample = {
            "prompt": instruction,
            "state": self.normalizer.normalize(state, "observation.state"),
            "meta_data": {"dataset_meta": {"image_keys": ["observation.images." + c for c in CAMERAS]}},
        }
        for i, pixels in enumerate(images, 1):
            im = Image.fromarray(np.asarray(pixels, dtype=np.uint8))
            sample[f"images_{i}"] = ImageOps.pad(im, (448, 448), color=0)
        result = self.tokenize(sample)
        return {k: result[k] for k in ("input_ids", "attention_mask", "token_type_ids", "pixel_values")}

    def __call__(self, images, state, instruction, action, mask):
        result = self.observation(images, state, instruction)
        action = np.where(mask, self.normalizer.normalize(action, "action"), 0)
        if action.shape != mask.shape or action.shape[-1] != self.physical_dim:
            raise ValueError("Physical action/mask width differs from processor contract")
        result["action"] = torch.from_numpy(np.pad(action, ((0, 0), (0, INTERNAL_DIM - self.physical_dim))))[None]
        result["action_mask"] = torch.from_numpy(np.pad(mask, ((0, 0), (0, INTERNAL_DIM - self.physical_dim))))[None]
        return result

    def save_pretrained(self, directory):
        import shutil

        p = Path(directory)
        self.processor.save_pretrained(p)
        shutil.copy2(self.normalizer.path, p / "normalization_stats.json")
        contract = {
            "format": "EE20 absolute column-major rot6D",
            "physical_dim": PHYSICAL_DIM,
            "internal_dim": INTERNAL_DIM,
            "chunk_size": HORIZON,
            "fps": 25,
            "normalization_sha256": sha256(self.normalizer.path),
            "rot6d_identity": True,
            "quantile_clipping": False,
            "relative_actions": False,
            "history_enabled": False,
            "state_gripper": STATE_GRIPPER,
            "mask_columns": list(VALID_COLUMNS)
            + ["action.mask (when present)", "source.terminal_padding", "episode_boundary", "internal_dimension_padding"],
            "image_color": "RGB",
            "image_size": 448,
            "max_length": self.tokenize.max_length,
        }
        (p / "ee20_contract.json").write_text(json.dumps(contract, indent=2) + "\n")


class EE20Dataset(Dataset):
    state_key = "observation.state"
    action_key = "action"
    physical_dim = PHYSICAL_DIM
    chunk = staticmethod(action_chunk)

    def __init__(self, root=DATASET, processor=None):
        import pyarrow.parquet as pq

        self.root = Path(root)
        self.info = json.loads((self.root / "meta/info.json").read_text())
        if (self.info["fps"] != 25
            or self.info["features"][self.action_key]["shape"] != [self.physical_dim]
            or self.info["features"][self.state_key]["shape"] != [self.physical_dim]):
            raise ValueError("Wrong dataset action/time contract")
        self.episodes = []
        for p in sorted((self.root / "meta/episodes").glob("*/*.parquet")):
            self.episodes.extend(pq.read_table(p).to_pylist())
        self.ends = [e["dataset_to_index"] for e in self.episodes]
        if len(self.episodes) != getattr(self, "expected_episodes", EPISODES) or self.ends[-1] != self.info["total_frames"]:
            raise ValueError("Wrong frozen population or episode metadata")
        for i, e in enumerate(self.episodes):
            if e["episode_index"] != i or e["dataset_to_index"] - e["dataset_from_index"] != e["length"]:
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
        action, mask = self.chunk(table, local)
        language = self.tasks[int(row["task_index"])]
        if language not in e["tasks"]:
            raise ValueError("Task table and episode language disagree")
        return row, action, mask, language, e

    def images(self, local, episode):
        import av

        frames = []
        for cam in getattr(self, "cameras", CAMERAS):
            key = "observation.images." + cam
            path = self.root / self.info["video_path"].format(
                video_key=key,
                chunk_index=episode[f"videos/{key}/chunk_index"],
                file_index=episode[f"videos/{key}/file_index"],
            )
            target = episode[f"videos/{key}/from_timestamp"] + local / 25
            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                container.seek(max(0, int(target / stream.time_base)), stream=stream, backward=True)
                selected = None
                for frame in container.decode(stream):
                    if frame.time + 0.5 / 25 >= target:
                        selected = frame.to_ndarray(format="rgb24")
                        if abs(frame.time - target) > 1 / 25:
                            raise ValueError("Video frame timestamp mismatch")
                        break
                if selected is None:
                    raise ValueError("Referenced video frame is absent")
                frames.append(selected)
        return frames

    def __getitem__(self, index):
        row, action, mask, language, episode = self.raw(index)
        if self.processor is None:
            raise RuntimeError("Use raw() for metadata-only checks, or provide a real processor")
        return self.processor(
            self.images(index - episode["dataset_from_index"], episode),
            np.asarray(row[self.state_key]),
            language,
            action,
            mask,
        )


class EE20TrainingCollator:
    """Official collation plus physical-target continuity diagnostics, never a loss."""

    def __init__(self, processor_bridge):
        from opendm.data.collator import TrainingCollator

        self.native = TrainingCollator(processor_bridge.processor.tokenizer.pad_token_id, 1024)
        self.normalizer = processor_bridge.normalizer

    def __call__(self, samples):
        batch = self.native(samples)
        physical = self.normalizer.denormalize(batch["action"][..., :20].numpy())
        valid = batch["action_mask"][..., :20].all(-1).numpy()
        pairs = valid[:, 1:] & valid[:, :-1]
        count = int(pairs.sum())
        metrics = {
            "target_continuity_pairs": float(count),
            "target_xyz_adjacent_l1": 0.0,
            "target_gripper_adjacent_l1": 0.0,
            "target_left_rot_adjacent_rad": 0.0,
            "target_right_rot_adjacent_rad": 0.0,
        }
        if count:
            delta = np.abs(physical[:, 1:] - physical[:, :-1])[pairs]
            metrics["target_xyz_adjacent_l1"] = float(delta[:, [0, 1, 2, 10, 11, 12]].mean())
            metrics["target_gripper_adjacent_l1"] = float(delta[:, [9, 19]].mean())
            for start, key in [(3, "target_left_rot_adjacent_rad"), (13, "target_right_rot_adjacent_rad")]:
                before = rot6d_to_matrix(physical[:, :-1, start : start + 6][pairs])
                after = rot6d_to_matrix(physical[:, 1:, start : start + 6][pairs])
                cos = (np.einsum("...ij,...ij->...", before, after) - 1) / 2
                metrics[key] = float(np.arccos(np.clip(cos, -1, 1)).mean())
        batch["_target_continuity"] = metrics
        return batch
