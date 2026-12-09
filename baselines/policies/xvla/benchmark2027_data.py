"""Read the frozen LeRobot v3 EE20 population without shifting targets again.

X-VLA prepared-data boundary; read-only adaptation of the audited EE20 reader.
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
from PIL import Image
from torch.utils.data import Dataset

PHYSICAL_DIM = 20
INTERNAL_DIM = 20
HORIZON = 30
ROTATION = np.r_[3:9, 13:19]
CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
VALID_COLUMNS = ("supervision.ee_valid",)  # Authoritative repaired EE target validity, exactly as prior DM05
DATASET = (
    os.environ.get("ROBOQUIZ_TRAIN_DATA_ROOT")
    or os.environ.get("ROBOEXAM_TRAIN_DATA_ROOT")
    or os.path.join(os.environ.get("ROBOQUIZ_DATA_ROOT") or os.environ.get("ROBOEXAM_DATA_ROOT") or "./data", "dataset")
)
STATS_SHA = "5b6b714d1dd32bbaa8ffd603a8ff46f304c662c0bacd0ca0b506cbd7d1527155"
MODEL_ROTATION_LAYOUT = "xvla_interleaved_columns"
LEGACY_ROTATION_LAYOUT = "column_major_columns"
# External: [R00,R10,R20,R01,R11,R21]. Native: [R00,R01,R10,R11,R20,R21].
# Both encode the FIRST TWO COLUMNS; neither conversion transposes the matrix.
COLUMN_TO_MODEL = np.arange(PHYSICAL_DIM)
for _arm in (0, 10):
    COLUMN_TO_MODEL[_arm + 3 : _arm + 9] = _arm + 3 + np.array([0, 3, 1, 4, 2, 5])
MODEL_TO_COLUMN = np.argsort(COLUMN_TO_MODEL)


def rotation_layout_from_contract(contract):
    """Old artifacts keep their recorded column-major model-coordinate meaning."""
    version=contract.get("rotation_contract_version",1)
    if version not in (1,2):
        raise ValueError("Unsupported EE20 rotation contract version")
    layout=contract.get("model_rotation_layout",LEGACY_ROTATION_LAYOUT if version==1 else None)
    if layout not in (MODEL_ROTATION_LAYOUT,LEGACY_ROTATION_LAYOUT):
        raise ValueError("Missing or unsupported model rotation layout")
    if version==2:
        expected=COLUMN_TO_MODEL.tolist() if layout==MODEL_ROTATION_LAYOUT else list(range(20))
        if contract.get("external_rotation_layout")!=LEGACY_ROTATION_LAYOUT or contract.get("column_to_model_indices")!=expected:
            raise ValueError("Rotation contract metadata disagrees with coordinate packing")
    return layout


def to_model_layout(value, layout=MODEL_ROTATION_LAYOUT):
    array=np.asarray(value)
    if array.shape[-1:]!=(PHYSICAL_DIM,):
        raise ValueError("Expected EE20 final dimension for coordinate packing")
    if layout==MODEL_ROTATION_LAYOUT:return array[...,COLUMN_TO_MODEL].copy()
    if layout==LEGACY_ROTATION_LAYOUT:return array.copy()
    raise ValueError("Unsupported model rotation layout")


def from_model_layout(value, layout=MODEL_ROTATION_LAYOUT):
    array=np.asarray(value)
    if array.shape[-1:]!=(PHYSICAL_DIM,):
        raise ValueError("Expected EE20 final dimension for coordinate unpacking")
    if layout==MODEL_ROTATION_LAYOUT:return array[...,MODEL_TO_COLUMN].copy()
    if layout==LEGACY_ROTATION_LAYOUT:return array.copy()
    raise ValueError("Unsupported model rotation layout")


def sha256(path):
    with Path(path).open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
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


def action_chunk(table, start, horizon=HORIZON):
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
    valid_columns=("action_valid",) if "action_valid" in rows else VALID_COLUMNS
    for key in valid_columns:
        active &= np.asarray(rows[key], dtype=bool).reshape(-1)
    active &= ~np.asarray(rows["source.terminal_padding"], dtype=bool).reshape(-1)
    raw = np.asarray(rows["action"], dtype=np.float32)
    mask = np.broadcast_to(active[:, None], raw.shape).copy()
    if "action.mask" in rows:
        mask &= np.asarray(rows["action.mask"],dtype=bool)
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
    def __init__(self, root=DATASET, processor=None, horizon=HORIZON, deterministic_augmentation_seed=None):
        import pyarrow.parquet as pq

        self.root = Path(root)
        self.horizon = horizon
        self.info = json.loads((self.root / "meta/info.json").read_text())
        if self.info["fps"] != 25 or self.info["features"]["action"]["shape"] != [20]:
            raise ValueError("Wrong dataset action/time contract")
        self.cameras = ("cam_high", "cam_left_wrist", "cam_right_wrist") if "observation.images.cam_high" in self.info["features"] else CAMERAS
        self.episodes = []
        for p in sorted((self.root / "meta/episodes").glob("*/*.parquet")):
            self.episodes.extend(pq.read_table(p).to_pylist())
        self.episodes.sort(key=lambda e:e["episode_index"])
        self.ends = [e["dataset_to_index"] for e in self.episodes]
        if len(self.episodes) != self.info["total_episodes"] or self.ends[-1] != self.info["total_frames"]:
            raise ValueError("Wrong population or episode metadata")
        for i, e in enumerate(self.episodes):
            if e["episode_index"] != i or e["dataset_to_index"] - e["dataset_from_index"] != e["length"]:
                raise ValueError("Episode index/exclusive boundary mismatch")
        tasks = pq.read_table(self.root / "meta/tasks.parquet").to_pylist()
        self.tasks = {int(t["task_index"]): t["task"] for t in tasks}
        self.processor = processor
        self.deterministic_augmentation_seed = deterministic_augmentation_seed

    def __len__(self):
        return self.info["total_frames"]

    @lru_cache(maxsize=2)
    def table(self, episode):
        import pyarrow.parquet as pq

        e = self.episodes[episode]
        path = self.root / self.info["data_path"].format(
            chunk_index=e["data/chunk_index"], file_index=e["data/file_index"]
        )
        schema=pq.read_schema(path)
        columns=["observation.state","action","source.terminal_padding","index","task_index","episode_index"]
        columns += [k for k in ("action_valid","action.mask","supervision.ee_valid") if k in schema.names]
        t = pq.read_table(path,columns=columns)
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
        action, mask = action_chunk(table, local, self.horizon)
        language = self.tasks[int(row["task_index"])]
        if language not in e["tasks"]:
            raise ValueError("Task table and episode language disagree")
        return row, action, mask, language, e

    def images(self, local, episode):
        import av

        frames = []
        for cam in self.cameras:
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
        epoch = 0
        if isinstance(index, tuple):
            index, epoch = index
        row, action, mask, language, episode = self.raw(index)
        if self.processor is None:
            raise RuntimeError("Use raw() for metadata-only checks, or provide a real processor")
        images = self.images(index - episode["dataset_from_index"], episode)
        def process():
            return self.processor(images, np.asarray(row["observation.state"]), language, action, mask)
        if self.deterministic_augmentation_seed is None:
            return process()
        # Full-state resume must reproduce ColorJitter independently of worker
        # prefetch, worker count, and the checkpoint's position within an epoch.
        import random
        seed = (self.deterministic_augmentation_seed * 1000003 + epoch * 1000000007 + index) % (2**32)
        python_state, numpy_state = random.getstate(), np.random.get_state()
        try:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                random.seed(seed)
                np.random.seed(seed)
                return process()
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)




class EE20Processor:
    """Native X-VLA image/language processor plus the frozen physical affine.

    All20 coordinates use the shared affine. Native EE6D gripper BCE receives
    a separate physical01 target; generated sigmoid values already are physical01.
    """

    def __init__(self, processor, normalizer, training=False, domain_id=0,
                 model_rotation_layout=MODEL_ROTATION_LAYOUT):
        self.processor, self.normalizer = processor, normalizer
        self.domain_id = domain_id
        if model_rotation_layout not in (MODEL_ROTATION_LAYOUT,LEGACY_ROTATION_LAYOUT):
            raise ValueError("Unsupported model rotation layout")
        self.model_rotation_layout=model_rotation_layout
        from torchvision.transforms import ColorJitter
        self.jitter = ColorJitter(.2, .2, .2, 0.) if training else None

    def observation(self, images, state, instruction):
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Natural language instruction is required")
        state = np.asarray(state, dtype=np.float32)
        if state.shape != (20,) or not np.isfinite(state).all():
            raise ValueError("Expected finite current EE20 state")
        if ((state[[9,19]] < -1e-6) | (state[[9,19]] > 1+1e-6)).any():
            raise ValueError("Gripper state must be past-command normalized01")
        state=state.copy();state[[9,19]]=np.clip(state[[9,19]],0,1)
        pixels = [Image.fromarray(np.asarray(im, dtype=np.uint8)) for im in images]
        if len(pixels) != 3:
            raise ValueError("EE20 requires head/left-wrist/right-wrist RGB views")
        if self.jitter:
            from torchvision.transforms.functional import resize
            from torchvision.transforms import InterpolationMode
            # Match native X-VLA train ordering: resize -> jitter -> normalization.
            pixels = [self.jitter(resize(im, [224,224], interpolation=InterpolationMode.BICUBIC)) for im in pixels]
        result = self.processor(images=pixels, language_instruction=instruction)
        result["proprio"] = torch.from_numpy(to_model_layout(
            self.normalizer.normalize(state, "observation.state"),self.model_rotation_layout))[None]
        result["domain_id"] = torch.tensor([self.domain_id], dtype=torch.long)
        return result

    def __call__(self, images, state, instruction, action, mask):
        result = self.observation(images, state, instruction)
        physical = np.asarray(action, dtype=np.float32)
        grip = physical[..., [9,19]]
        if ((grip[mask[..., [9,19]]] < -1e-6) | (grip[mask[..., [9,19]]] > 1+1e-6)).any():
            raise ValueError("Gripper BCE target must be physical01")
        physical=physical.copy();physical[..., [9,19]]=np.clip(grip,0,1);grip=physical[..., [9,19]]
        clean = np.where(mask, physical, 0)
        normalized=np.where(mask, self.normalizer.normalize(clean, "action"), 0)
        result["action"] = torch.from_numpy(to_model_layout(normalized,self.model_rotation_layout))[None]
        result["action_mask"] = torch.from_numpy(to_model_layout(mask,self.model_rotation_layout))[None]
        result["action_gripper_target"] = torch.from_numpy(np.where(mask[..., [9,19]], grip, 0))[None]
        return {key: value.squeeze(0) for key, value in result.items()}

    def physical_actions(self, normalized):
        external=from_model_layout(normalized,self.model_rotation_layout)
        physical = self.normalizer.denormalize(external)
        physical[..., [9,19]] = external[..., [9,19]]
        return physical

    def save_pretrained(self, directory):
        import shutil
        p=Path(directory)
        self.processor.save_pretrained(p)
        shutil.copy2(self.normalizer.path, p / "normalization_stats.json")
        contract={
            "format":"EE20 absolute column-major rot6D", "physical_dim":20,
            "internal_dim":20, "fps":25, "domain_id":self.domain_id,
            "language_max_length":getattr(self.processor,"language_max_length",50),
            "rotation_contract_version":2,
            "external_rotation_layout":LEGACY_ROTATION_LAYOUT,
            "model_rotation_layout":self.model_rotation_layout,
            "column_to_model_indices":COLUMN_TO_MODEL.tolist() if self.model_rotation_layout==MODEL_ROTATION_LAYOUT else list(range(20)),
            "rotation_matrix_selection":"first two columns, not first two rows",
            "normalization_sha256":sha256(self.normalizer.path),
            "rot6d_identity":True, "relative_actions":False,
            "gripper_BCE_target":"physical01", "generated_gripper":"sigmoid physical01",
            "state_gripper":"past command normalized01", "quantile_clipping":False,
            "mask_columns":["action_valid (SDK mix) or supervision.ee_valid (legacy)","action.mask when present","source.terminal_padding","exclusive_episode_boundary"],
            "gripper_numeric_boundary_tolerance":1e-6,
            "image_color":"RGB", "image_preprocessing":"native XVLAProcessor",
            "train_color_jitter":[.2,.2,.2,0.], "inference_augmentation":False,
            "rotation_bridge":"column-major rot6D -> Gram-Schmidt -> matrix -> wxyz",
        }
        (p/"ee20_contract.json").write_text(json.dumps(contract,indent=2)+"\n")


def collate_ee20(samples):
    from torch.utils.data import default_collate
    return default_collate(samples)
