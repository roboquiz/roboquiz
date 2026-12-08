"""Timestamp-checked 25 Hz RoboDojo: 14D joint or official 16D EE -> 20D.

LeRobot action[t] is the command at observation[t], NOT observation[t+1].
A sample consumes action[t:t+32] and video ending at t+32. No episode wrapping,
tail duplication, or RoboTwin EEF normalization is permitted.  The legacy recipe
uses offsets {0,4,...,32}; frame density is independently configurable.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
ACTION_DIM = 14
ACTION_STEPS = 32
DEFAULT_VIDEO_FRAMES = 9
DEFAULT_VIDEO_FRAME_STRIDE = 4
FPS = 25
CONTRACT = "robodojo_arx_x5_joint_abs25_v1"


def read_json(path):
    return json.loads(Path(path).read_text())


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def joint_values(values):
    return np.asarray(values, np.float32)


def split_episode(episode: int, task: int, seed: int = 42) -> str:
    # Stable per-episode hash: independent of dataset enumeration and partial downloads.
    key = f"{seed}:{task}:{episode}".encode()
    return "val" if int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % 50 == 0 else "train"


def validate_info(info, source_action_dim=ACTION_DIM):
    if info.get("codebase_version") != "v3.0" or info.get("fps") != FPS:
        raise ValueError("Expected the official 25 Hz LeRobot v3 RoboDojo dataset")
    if info.get("total_episodes") != 3500 or info.get("total_tasks") != 35:
        raise ValueError("Expected the pinned 3500-episode / 35-directory training release")
    for key in ("action", "observation.state"):
        if info["features"][key]["shape"] != [source_action_dim]:
            raise ValueError(f"{key}: expected {source_action_dim}-D source actions/state")
    for name in CAMERAS:
        if info["features"][f"observation.images.{name}"]["dtype"] != "video":
            raise ValueError(f"Missing RGB video feature: {name}")


def normalize(x, stats, *, kind="action"):
    if stats.get("action_normalization", "quantile") == "none":
        return np.asarray(x, np.float32).copy()
    prefix = "state_" if kind == "state" and "state_q01" in stats else ""
    lo, hi = np.asarray(stats[prefix+"q01"], np.float32), np.asarray(stats[prefix+"q99"], np.float32)
    # Invertible affine, not label clipping. Static channels use a 1e-6 floor.
    return (np.asarray(x, np.float32) - (hi + lo) / 2) / np.maximum((hi - lo) / 2, 1e-6)


def denormalize(x, stats, *, kind="action"):
    if stats.get("action_normalization", "quantile") == "none":
        return np.asarray(x, np.float32).copy()
    prefix = "state_" if kind == "state" and "state_q01" in stats else ""
    lo, hi = np.asarray(stats[prefix+"q01"], np.float32), np.asarray(stats[prefix+"q99"], np.float32)
    return np.asarray(x, np.float32) * np.maximum((hi - lo) / 2, 1e-6) + (hi + lo) / 2


def validate_stats(stats):
    from ee_actions import EE_CONTRACT, EE_MODEL_DIM, EE_REPRESENTATION
    is_ee = stats.get("contract") == EE_CONTRACT
    if stats.get("contract") not in (CONTRACT, EE_CONTRACT) or stats.get("split") != "train":
        raise ValueError("Require train-only RoboDojo statistics with an explicit joint/EE contract")
    dim = EE_MODEL_DIM if is_ee else ACTION_DIM
    lo, hi = np.asarray(stats["q01"]), np.asarray(stats["q99"])
    if lo.shape != (dim,) or hi.shape != (dim,) or not np.isfinite([lo, hi]).all() or np.any(hi < lo):
        raise ValueError("Invalid normalization quantiles")
    if stats.get("action_normalization", "quantile") not in ("none", "quantile"):
        raise ValueError("Unsupported action normalization")
    if stats.get("training_protocol", "dev98") not in ("dev98", "full3500", "efficiency10", "task_diversity"):
        raise ValueError("Unsupported training protocol")
    if is_ee:
        if stats.get("action_representation") != EE_REPRESENTATION:
            raise ValueError("EE statistics must describe absolute xyz/rotation6D/gripper")
        for name in ("state_q01", "state_q99"):
            value = np.asarray(stats.get(name))
            if value.shape != (dim,) or not np.isfinite(value).all():
                raise ValueError("Separate finite 20D EE state statistics required")
        if np.any(np.asarray(stats["state_q99"]) < np.asarray(stats["state_q01"])):
            raise ValueError("Invalid EE state normalization range")


def resize_rgb(image, height, width):
    x = image if torch.is_tensor(image) else torch.as_tensor(np.array(image, copy=True)).permute(2, 0, 1)
    x = x.float() / 255 if x.dtype == torch.uint8 else x.float()
    return F.interpolate(x[None], (height, width), mode="bilinear",
                         align_corners=False, antialias=True)[0]


def _stable_u64(*parts):
    value = ":".join(map(str, parts)).encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:8], "big")


def nested_episode_ids(episodes, task_id, count, seed):
    """Return a deterministic prefix so every smaller efficiency split is nested."""
    ordered = sorted((int(ep["episode_index"]) for ep in episodes),
                     key=lambda episode_id: (_stable_u64(seed, task_id, episode_id), episode_id))
    if len(ordered) != 100:
        raise ValueError(f"Efficiency task {task_id} must contain exactly 100 episodes, got {len(ordered)}")
    if count not in (20, 40, 60, 80, 100):
        raise ValueError("episodes-per-task must be one of 20, 40, 60, 80 or 100")
    return ordered[:count]


def augment_droid_rgb(frames_by_camera, seed):
    """DROID crop/jitter with one transform shared by every time and view.

    Sharing the sampled crop and colour transform is essential: independently
    augmenting frames would manufacture motion that is absent from the robot data.
    Relative crop coordinates are shared so this remains valid if view sizes differ.
    """
    from torchvision.transforms import ColorJitter
    from torchvision.transforms import functional as TF

    tensors = {camera: [torch.as_tensor(np.array(frame, copy=True)).permute(2, 0, 1).float().div_(255)
                        for frame in frames]
               for camera, frames in frames_by_camera.items()}
    generator = torch.Generator().manual_seed(int(seed) % (2**63 - 1))
    top_fraction = float(torch.rand((), generator=generator))
    left_fraction = float(torch.rand((), generator=generator))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed) % (2**63 - 1))
        order, brightness, contrast, saturation, hue = ColorJitter.get_params(
            brightness=(0.7, 1.3), contrast=(0.6, 1.4),
            saturation=(0.5, 1.5), hue=(-0.08, 0.08))

    output = {}
    for camera, frames in tensors.items():
        transformed = []
        for image in frames:
            height, width = image.shape[-2:]
            crop_h, crop_w = max(1, int(0.95 * height)), max(1, int(0.95 * width))
            top = int(round(top_fraction * (height - crop_h)))
            left = int(round(left_fraction * (width - crop_w)))
            value = TF.resized_crop(image, top, left, crop_h, crop_w, [height, width],
                                    interpolation=TF.InterpolationMode.BILINEAR, antialias=True)
            for operation in order.tolist():
                if operation == 0 and brightness is not None:
                    value = TF.adjust_brightness(value, brightness)
                elif operation == 1 and contrast is not None:
                    value = TF.adjust_contrast(value, contrast)
                elif operation == 2 and saturation is not None:
                    value = TF.adjust_saturation(value, saturation)
                elif operation == 3 and hue is not None:
                    value = TF.adjust_hue(value, hue)
            transformed.append(value.clamp_(0, 1))
        output[camera] = transformed
    return output


def decode_frames(path: Path, times, tolerance=0.021):
    import av
    times = np.asarray(times, np.float64)
    candidates, stamps = [], []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        stream.codec_context.thread_count = 2
        container.seek(max(0, int((times[0] - 0.1) / stream.time_base)), stream=stream)
        for frame in container.decode(stream):
            stamp = float(frame.time)
            if stamp >= times[0] - tolerance:
                stamps.append(stamp)
                candidates.append(frame.to_ndarray(format="rgb24"))
            if stamp > times[-1] + tolerance:
                break
    if not stamps:
        raise ValueError(f"No frames decoded from {path}")
    distances = np.abs(times[:, None] - np.asarray(stamps)[None])
    nearest = distances.argmin(axis=1)
    if distances[np.arange(len(times)), nearest].max() > tolerance:
        raise ValueError(f"Video timestamp mismatch: {path}, requested={times.tolist()}")
    if len(set(nearest.tolist())) != len(times):
        raise ValueError(f"Duplicate decoded video frames: {path}")
    return [candidates[i] for i in nearest]


class RoboDojoDataset(Dataset):
    def __init__(self, root, stats=None, *, split="train", seed=42,
                 max_episodes=0, smoke=False, protocol=None, subset_manifest=None,
                 episodes_per_task=0, video_frames=DEFAULT_VIDEO_FRAMES,
                 video_frame_stride=DEFAULT_VIDEO_FRAME_STRIDE, image_augmentation="none",
                 action_representation=None):
        import pyarrow.parquet as pq
        self.root, self.seed = Path(root), seed
        self.info = read_json(self.root / "meta/info.json")
        self.stats = read_json(stats) if stats else None
        from ee_actions import EE_CONTRACT, EE_REPRESENTATION, EE_NAMES, ee16_to_ee20
        recorded_representation = self.stats.get("action_representation", "absolute_joint") if self.stats else None
        self.action_representation = action_representation or recorded_representation or "absolute_joint"
        if recorded_representation and recorded_representation != self.action_representation:
            raise ValueError("Statistics/action representation mismatch")
        if self.action_representation not in ("absolute_joint", EE_REPRESENTATION):
            raise ValueError("Unknown action representation")
        is_ee = self.action_representation == EE_REPRESENTATION
        self.action_dim = 20 if is_ee else ACTION_DIM
        self.source_action_dim = 16 if is_ee else ACTION_DIM
        self.contract = EE_CONTRACT if is_ee else CONTRACT
        self.convert_actions = ee16_to_ee20 if is_ee else joint_values
        validate_info(self.info, self.source_action_dim)
        if is_ee:
            for key in ("action", "observation.state"):
                if self.info["features"][key].get("names") != [EE_NAMES]:
                    raise ValueError("EE source must use official xyz/wxyz/gripper ordering")
        recorded_protocol = self.stats.get("training_protocol", "dev98") if self.stats else None
        self.protocol = protocol or recorded_protocol or "dev98"
        if self.protocol not in ("dev98", "full3500", "efficiency10", "task_diversity"):
            raise ValueError("Unknown dataset protocol")
        if recorded_protocol and recorded_protocol != self.protocol and not (
                self.protocol == "efficiency10" and recorded_protocol == "full3500"):
            raise ValueError("Statistics/data protocol mismatch")
        if self.protocol == "full3500" and split == "val":
            raise ValueError("full3500 uses every official train episode; it has no held-out validation split")
        if self.stats:
            validate_stats(self.stats)
            if self.stats.get("split_seed") != seed:
                raise ValueError("Statistics/data split seed mismatch")
            if self.stats.get("info_sha256") != fingerprint(self.root / "meta/info.json"):
                raise ValueError("Statistics/dataset metadata fingerprint mismatch")
            if self.stats.get("smoke_only") and not smoke:
                raise ValueError("Smoke statistics cannot be used for full SFT")
        self.video_frames = int(video_frames)
        self.video_frame_stride = int(video_frame_stride)
        if self.video_frames < 2 or (self.video_frames - 1) * self.video_frame_stride != ACTION_STEPS:
            raise ValueError("Video observations must start at t and end at t+32")
        self.video_offsets = np.arange(self.video_frames, dtype=np.int64) * self.video_frame_stride
        if image_augmentation not in ("none", "droid"):
            raise ValueError("image-augmentation must be none or droid")
        self.image_augmentation = image_augmentation
        self.subset_manifest_path = Path(subset_manifest).resolve() if subset_manifest else None
        self.subset_manifest_sha256 = fingerprint(self.subset_manifest_path) if self.subset_manifest_path else None
        task_table = pq.read_table(self.root / "meta/tasks.parquet").to_pandas()
        self.tasks = {int(row["task_index"]): str(idx) for idx, row in task_table.iterrows()}
        self.episodes = []
        for path in sorted((self.root / "meta/episodes").glob("chunk-*/file-*.parquet")):
            self.episodes.extend(pq.read_table(path).to_pylist())
        if not self.episodes:
            raise FileNotFoundError("Missing LeRobot episode metadata")
        self.episodes.sort(key=lambda x: int(x["episode_index"]))
        wanted_episode_ids = None
        self.efficiency_tasks = []
        self.evaluation_task_indices = []
        self.experiment = None
        if self.protocol in ("efficiency10", "task_diversity"):
            if split != "train":
                raise ValueError(f"{self.protocol} defines a training subset; evaluate with RoboDojo rollouts")
            if self.subset_manifest_path is None:
                raise ValueError(f"{self.protocol} requires --subset-manifest")
            manifest = read_json(self.subset_manifest_path)
            expected_protocol = "robodojo_efficiency10_v1" if self.protocol == "efficiency10" else "robodojo_ee_task_diversity_v1"
            if manifest.get("protocol") != expected_protocol or manifest.get("subset_seed") != seed:
                raise ValueError("Invalid efficiency manifest protocol or subset seed")
            entries = manifest.get("tasks", [])
            count = 10 if self.protocol == "efficiency10" else manifest.get("task_count")
            if count not in (2, 4, 6, 8, 10) or len(entries) != count or len({int(x["task_index"]) for x in entries}) != count:
                raise ValueError(f"Efficiency manifest must name exactly {count} unique tasks")
            if self.protocol == "task_diversity":
                if not is_ee or episodes_per_task != 100:
                    raise ValueError("task_diversity requires official EE and all 100 episodes/task")
                self.evaluation_task_indices = manifest.get("evaluation_task_indices", [])
                if self.evaluation_task_indices != [3, 21] or not set(self.evaluation_task_indices) <= {int(x["task_index"]) for x in entries}:
                    raise ValueError("Every task-diversity group must include Cover Blocks and Play Tic Tac Toe")
                self.experiment = manifest.get("experiment")
                if self.stats and (self.stats.get("subset_manifest_sha256") != self.subset_manifest_sha256
                                   or self.stats.get("data_revision") != manifest.get("data_revision")):
                    raise ValueError("Task-diversity statistics/manifest identity mismatch")
            episodes_by_task = {}
            for episode in self.episodes:
                names = episode["tasks"]
                task_ids = [i for i, name in self.tasks.items() if name in names]
                if len(task_ids) != 1:
                    raise ValueError(f"Expected one task per episode, got {names}")
                episodes_by_task.setdefault(task_ids[0], []).append(episode)
            wanted_episode_ids = set()
            for entry in entries:
                task_id = int(entry["task_index"])
                if self.tasks.get(task_id) != entry["task"]:
                    raise ValueError(f"Task manifest mismatch at task_index={task_id}")
                chosen = nested_episode_ids(episodes_by_task.get(task_id, []), task_id,
                                            episodes_per_task, seed)
                wanted_episode_ids.update(chosen)
                self.efficiency_tasks.append(dict(entry, selected_episode_ids=chosen))
        self.selected = []
        self.counts = []
        for episode in self.episodes:
            # Task names are stored in episode metadata, resolve canonical index once.
            names = episode["tasks"]
            task_ids = [i for i, name in self.tasks.items() if name in names]
            if len(task_ids) != 1:
                raise ValueError(f"Expected one task per episode, got {names}")
            episode = dict(episode, _task=task_ids[0])
            if wanted_episode_ids is not None and int(episode["episode_index"]) not in wanted_episode_ids:
                continue
            if self.protocol == "dev98" and split != "full" and split_episode(int(episode["episode_index"]), task_ids[0], seed) != split:
                continue
            required = [self.data_path(episode)] + [self.video_path(episode, c) for c in CAMERAS]
            missing = [str(p) for p in required if not p.is_file()]
            if missing:
                if smoke:
                    continue
                raise FileNotFoundError(f"Incomplete dataset: {missing[0]}")
            count = int(episode["length"]) - ACTION_STEPS
            if count > 0:
                self.selected.append(episode)
                self.counts.append(count)
            if max_episodes and len(self.selected) >= max_episodes:
                break
        if not self.selected:
            raise ValueError("No valid full-horizon episodes for this split")
        self.cumulative = np.cumsum(self.counts)
        self.selected_episode_ids = [int(ep["episode_index"]) for ep in self.selected]
        self.task_episode_ranges = {}
        for episode, end, count in zip(self.selected, self.cumulative, self.counts):
            self.task_episode_ranges.setdefault(int(episode["_task"]), []).append(
                (int(end)-int(count), int(count), int(episode["episode_index"])))
        if self.protocol == "full3500" and not smoke:
            selected_ids = [int(ep["episode_index"]) for ep in self.selected]
            if selected_ids != list(range(3500)):
                raise ValueError("full3500 requires all 3500 official training episodes, without missing/short episodes")
            if self.stats and self.stats.get("episodes") != selected_ids:
                raise ValueError("Full-training statistics must cover exactly the selected 3500 episodes")
        if self.protocol in ("efficiency10", "task_diversity") and not smoke:
            expected = episodes_per_task * len(self.efficiency_tasks)
            if len(self.selected) != expected or set(self.task_episode_ranges) != {
                    int(x["task_index"]) for x in self.efficiency_tasks}:
                raise ValueError(f"{self.protocol} expected {expected} complete episodes, got {len(self.selected)}")
            if is_ee and self.stats and self.stats.get("episodes") != self.selected_episode_ids:
                raise ValueError("EE normalization must use exactly this experiment's selected episodes")

    def data_path(self, ep):
        return self.root / self.info["data_path"].format(
            chunk_index=int(ep["data/chunk_index"]), file_index=int(ep["data/file_index"]))

    def video_path(self, ep, camera):
        key = f"observation.images.{camera}"
        return self.root / self.info["video_path"].format(video_key=key,
            chunk_index=int(ep[f"videos/{key}/chunk_index"]),
            file_index=int(ep[f"videos/{key}/file_index"]))

    @lru_cache(maxsize=2)
    def rows(self, path):
        import pyarrow.parquet as pq
        table = pq.read_table(path, columns=["index", "episode_index", "frame_index", "timestamp",
                                            "observation.state", "action"])
        return {key: np.asarray(table[key].to_pylist()) for key in table.column_names}

    def episode_rows(self, ep):
        data = self.rows(self.data_path(ep))
        mask = data["episode_index"] == ep["episode_index"]
        result = {k: v[mask] for k, v in data.items()}
        order = np.argsort(result["frame_index"])
        result = {k: v[order] for k, v in result.items()}
        if not np.array_equal(result["frame_index"], np.arange(ep["length"])):
            raise ValueError("Episode rows missing or shuffled incorrectly")
        if not np.allclose(np.diff(result["timestamp"]), 1/FPS, atol=1e-4):
            raise ValueError("Non-25Hz episode timestamps")
        return result

    def __len__(self):
        return int(self.cumulative[-1])

    def __getitem__(self, index):
        augmentation_seed = None
        if isinstance(index, (tuple, list)):
            index, augmentation_seed = index
        index = int(index)
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode_index = int(np.searchsorted(self.cumulative, index, side="right"))
        start = index - (int(self.cumulative[episode_index - 1]) if episode_index else 0)
        ep = self.selected[episode_index]
        rows = self.episode_rows(ep)
        if self.stats is None:
            raise ValueError("Statistics required for model samples")
        actions = self.convert_actions(rows["action"][start:start+32])
        state = self.convert_actions(rows["observation.state"][start])
        if not np.isfinite(actions).all() or not np.isfinite(state).all():
            raise ValueError("Non-finite action/state")
        output = {"actions": torch.from_numpy(normalize(actions, self.stats)),
                  "state": torch.from_numpy(normalize(state, self.stats, kind="state")),
                  "prompts": self.tasks[ep["_task"]],
                  "action_valid_mask": torch.ones(self.action_dim, dtype=torch.bool),
                  "state_valid_mask": torch.tensor(True),
                  "camera_valid_mask": torch.ones(3, dtype=torch.bool)}
        decoded = {}
        for camera in CAMERAS:
            key = f"observation.images.{camera}"
            times = rows["timestamp"][start+self.video_offsets] + float(ep[f"videos/{key}/from_timestamp"])
            decoded[camera] = decode_frames(self.video_path(ep, camera), times)
        if self.image_augmentation == "droid":
            if augmentation_seed is None:
                augmentation_seed = _stable_u64(self.seed, ep["episode_index"], start)
            decoded = augment_droid_rgb(decoded, augmentation_seed)
        for camera in CAMERAS:
            size = (256, 320) if camera == "cam_high" else (128, 160)
            output[f"video_{camera}"] = torch.stack([resize_rgb(x, *size) for x in decoded[camera]])
        output["task_index"] = int(ep["_task"])
        output["episode_index"] = int(ep["episode_index"])
        return output


def make_stats(dataset, output, *, action_normalization="quantile"):
    if dataset.action_representation != "absolute_joint":
        raise ValueError("Use prepare_ee_efficiency10.py for separate EE state/action statistics")
    actions = np.concatenate([dataset.episode_rows(ep)["action"] for ep in dataset.selected]).astype(np.float32)
    if not np.isfinite(actions).all():
        raise ValueError("Non-finite training actions")
    lo, hi = np.quantile(actions, [0.01, 0.99], axis=0)
    stats = {"contract": CONTRACT, "split": "train", "split_seed": dataset.seed,
             "training_protocol": dataset.protocol, "action_normalization": action_normalization,
             "q01": lo.tolist(), "q99": hi.tolist(), "frames": len(actions),
             "episodes": [int(x["episode_index"]) for x in dataset.selected],
             "smoke_only": len(dataset.episodes) != dataset.info["total_episodes"] or
                           len(dataset.selected) < dataset.info["total_episodes"] * 0.9,
             "info_sha256": fingerprint(dataset.root / "meta/info.json")}
    validate_stats(stats)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with Path(output).open("x") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps({k: v for k, v in stats.items() if k != "episodes"}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True)
    p.add_argument("--write-stats", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--max-episodes", type=int, default=0)
    a = p.parse_args()
    make_stats(RoboDojoDataset(a.root, seed=a.seed, smoke=a.smoke,
                              max_episodes=a.max_episodes), a.write_stats)
