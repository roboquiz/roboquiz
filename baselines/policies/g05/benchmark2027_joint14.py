"""G05 absolute joint14 boundary; native 27D pretrained head remains intact.

The EE20 columns in mix24 are NOT sliced or converted. Joint controls come from
independent applied/recorded targets, with no extra shift and no delta transform.
"""
from pathlib import Path
import json
import numpy as np
import torch
from benchmark2027_data import EE20Dataset, EE20Processor, MIX24_DATASET, sha256

PHYSICAL_DIM = 14
INTERNAL_DIM = 27
ACTIVE_INTERNAL_DIMS = (0, 1, 2, 3, 4, 5, 9, 10, 11, 12, 13, 14, 15, 19)
PARTS = {"left_arm": (0, 6), "left_gripper": (6, 7),
         "right_arm": (7, 13), "right_gripper": (13, 14)}
VALID_COLUMNS = ("action_valid", "action.joint_valid")
PAD_COLUMNS = ("action.joint_is_pad",)
STATS_PATH = "./runs"
STATS_SHA = "aa826fdcc2f68e55f55bef370abbb4889e8975f8f344c098d8ed5db4b5cfbb79"


def action_contract(stats_sha=STATS_SHA):
    return dict(action="joint14_absolute", physical_dim=14, internal_dim=27,
        physical_order="left_joint1..6,left_gripper01,right_joint1..6,right_gripper01",
        active_internal_dims=list(ACTIVE_INTERNAL_DIMS), inactive_dimensions=13,
        action_key="action.joint", state_key="observation.joint", relative_actions=False,
        chunk_size=32, fps=25, additional_target_shift=0,
        validity="action_valid AND action.joint_valid AND NOT source.terminal_padding AND episode_boundary AND NOT action.joint_is_pad(if present)",
        normalization_sha256=stats_sha, normalization="pooled q01/q99 frozen affine; no clipping",
        state_gripper="recorded normalized01", image_color="RGB",
        bridge="absolute joint14 directly; no IK, rot6D, quaternion or delta transform")


def split_parts(value):
    if value.shape[-1] != PHYSICAL_DIM:
        raise ValueError("Expected physical absolute joint14, never EE20[:14] or internal27[:14]")
    return {key: value[..., a:b] for key, (a, b) in PARTS.items()}


class Joint14Normalizer:
    def __init__(self, path, expected_sha=STATS_SHA):
        if not expected_sha or sha256(path) != expected_sha:
            raise ValueError("Absolute-joint normalization identity mismatch")
        self.stats = json.loads(Path(path).read_text())
        if self.stats.get("action_representation") != "joint14_absolute":
            raise ValueError("Reject EE20/delta joint statistics")
        if self.stats.get("dataset") != MIX24_DATASET:
            raise ValueError("Wrong normalization population")
        self.affine = {}
        for key in ("action.joint", "observation.joint"):
            item = self.stats[key]
            offset = np.asarray(item["offset"], dtype=np.float32)
            scale = np.asarray(item["scale"], dtype=np.float32)
            if (offset.shape != (14,) or scale.shape != (14,) or
                    not np.isfinite([offset, scale]).all() or (scale <= 0).any()):
                raise ValueError("Expected finite physical14 affine")
            self.affine[key] = offset, scale

    def normalize(self, value, key="action.joint"):
        value = np.asarray(value, dtype=np.float32)
        if value.shape[-1] != 14:
            raise ValueError("Normalize physical14 only; native merger owns padding")
        offset, scale = self.affine[key]
        return (value - offset) / scale

    def denormalize(self, value, key="action.joint"):
        value = np.asarray(value, dtype=np.float32)
        if value.shape[-1] != 14:
            raise ValueError("Unmerge native27 before denormalizing physical14")
        offset, scale = self.affine[key]
        return value * scale + offset


def population_contract(root):
    # Canonicalize symlink or mount aliases before verifying metadata identity.
    # Compare both canonical targets, then verify frozen metadata identity.
    if Path(root).resolve() != Path(MIX24_DATASET).resolve():
        raise ValueError("Unaudited joint14 population")
    if sha256(STATS_PATH) != STATS_SHA:
        raise ValueError("Population normalization identity mismatch")
    expected = json.loads(Path(STATS_PATH).read_text())["source_identity"]["meta/info.json"]
    if sha256(Path(root) / "meta/info.json") != expected:
        raise ValueError("Registered joint14 metadata changed")
    return dict(episodes=2400, frames=1437987, valid_columns=VALID_COLUMNS,
                head_camera="cam_high", stats=STATS_PATH, stats_sha256=STATS_SHA)


class Joint14Dataset(EE20Dataset):
    action_key = "action.joint"
    state_key = "observation.joint"
    physical_dim = 14
    embodiment = "robodojo_joint14"
    pad_columns = PAD_COLUMNS
    population = staticmethod(population_contract)
    split = staticmethod(split_parts)

    def __init__(self, root=MIX24_DATASET, processor=None, **kwargs):
        # Match the native/base Dataset(root, processor) interface used by both
        # training qualification and independent cold-reload inference.
        super().__init__(root=root, processor=processor, **kwargs)

    def raw(self, index):
        result = super().raw(index)
        state = np.asarray(result[0][self.state_key], dtype=np.float32)
        if state.shape != (14,) or not np.isfinite(state).all():
            raise ValueError("Expected finite joint14 observation")
        return result


class FrozenJointAffine:
    def __init__(self, path, expected_sha):
        self.affine = Joint14Normalizer(path, expected_sha)

    def _apply(self, data, inverse=False):
        for field, stat in (("action", "action.joint"), ("state", "observation.joint")):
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


class Joint14Processor(EE20Processor):
    def __init__(self, stats_path=STATS_PATH, stats_sha256=STATS_SHA, **kwargs):
        if kwargs.get("action_state_transforms") is not None:
            raise ValueError("Absolute joint14 forbids action/state delta transforms")
        super().__init__(stats_path=stats_path, stats_sha256=stats_sha256, **kwargs)

    def set_normalizer_from_stats(self, dataset_stats=None):
        self._normalizer = FrozenJointAffine(self.stats_path, self.stats_sha256)
