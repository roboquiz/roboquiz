"""Joint14 absolute boundary for native OpenDM; source trajectories are read-only."""
from pathlib import Path
import json
import shutil

import numpy as np
import torch

from benchmark2027_data import EE20Dataset, EE20Processor, HORIZON, INTERNAL_DIM, MIX24, sha256

PHYSICAL_DIM = 14
STATE_KEY = "observation.joint"
ACTION_KEY = "action.joint"
VALID_KEY = "action.joint_valid"
STATS_RELATIVE = "meta/stats.json"
STATS_SHA = "3388ea7b027fbd1a60fd2a5bb5f0933a8cd79fdaef81fee2017b456fc35a615a"
GRIPPERS = np.array([6, 13])
JOINTS = np.r_[0:6, 7:13]


class Joint14Normalizer:
    """Use native OpenDM q01/q99 arithmetic on the two selected Joint14 fields."""
    physical_dim = PHYSICAL_DIM
    use_quantiles = True
    pad_to_stats = False
    clip_to_bounds = False  # Preserve the approved no-clipping training contract.

    def __init__(self, path, expected_sha=None):
        self.path = Path(path)
        if expected_sha and sha256(self.path) != expected_sha:
            raise ValueError("Wrong Joint14 training-population normalization SHA")
        self.stats = json.loads(self.path.read_text())
        for key in (STATE_KEY, ACTION_KEY):
            low = np.asarray(self.stats[key]["q01"], np.float32)
            high = np.asarray(self.stats[key]["q99"], np.float32)
            if low.shape != (14,) or high.shape != (14,) or not np.isfinite([low, high]).all() or (high <= low).any():
                raise ValueError("Joint14 requires finite, nondegenerate pooled 14D statistics")

    @staticmethod
    def _key(key):
        return {"observation.state": STATE_KEY, "state": STATE_KEY, "action": ACTION_KEY}.get(key, key)

    def normalize(self, value, key):
        from opendm.data.transforms import Normalize
        value = np.asarray(value, np.float32)
        if value.shape[-1] != PHYSICAL_DIM:
            raise ValueError("Joint14 normalization input must have physical width14")
        return Normalize._normalize(self, value, self.stats[self._key(key)])

    def denormalize(self, value, key="action"):
        from opendm.data.transforms import Denormalize
        value = np.asarray(value, np.float32)
        if value.shape[-1] not in (PHYSICAL_DIM, INTERNAL_DIM):
            raise ValueError("Joint14 output must be physical14 or padded32")
        return Denormalize._denormalize(self, value[..., :PHYSICAL_DIM], self.stats[self._key(key)])


def joint14_action_chunk(table, start, horizon=HORIZON):
    """Read recorded applied targets at this row; never shift or slice EE20."""
    if not 0 <= start < table.num_rows or horizon <= 0:
        raise ValueError("Invalid Joint14 chunk bounds")
    indices = np.arange(start, start + horizon)
    rows = table.take(np.minimum(indices, table.num_rows-1).tolist()).to_pydict()
    active = indices < table.num_rows
    active &= np.asarray(rows[VALID_KEY], bool).reshape(-1)
    active &= ~np.asarray(rows["source.terminal_padding"], bool).reshape(-1)
    raw = np.asarray(rows[ACTION_KEY], np.float32)
    if raw.shape != (horizon, PHYSICAL_DIM):
        raise ValueError("Joint14 target width mismatch")
    mask = np.broadcast_to(active[:, None], raw.shape).copy()
    # action.mask has EE20 semantics and must never be truncated into a joint mask.
    if "action.joint_mask" in rows:
        dimensions = np.asarray(rows["action.joint_mask"], bool)
        if dimensions.shape != raw.shape:
            raise ValueError("Joint14 dimension mask shape mismatch")
        mask &= dimensions
    if not np.isfinite(raw[mask]).all():
        raise ValueError("Nonfinite supervised Joint14 target")
    return np.where(mask, raw, 0), mask


def validate_contract(contract):
    expected = {"format": "joint14_abs", "physical_dim": 14, "internal_dim": 32,
                "chunk_size": 50, "state_key": STATE_KEY, "action_key": ACTION_KEY,
                "relative_actions": False, "history_enabled": False,
                "quantile_clipping": False}
    if any(contract.get(key) != value for key, value in expected.items()):
        raise ValueError("Checkpoint has another action/MEM/normalization contract")


class Joint14Processor(EE20Processor):
    physical_dim = PHYSICAL_DIM

    def observation(self, images, state, instruction):
        state = np.asarray(state, np.float32)
        if state.shape != (14,) or not np.isfinite(state).all():
            raise ValueError("Expected finite 14D joint observation")
        if ((state[GRIPPERS] < -1e-5) | (state[GRIPPERS] > 1.00001)).any():
            raise ValueError("Joint14 grippers must be normalized01")
        return super().observation(images, state, instruction)

    def save_pretrained(self, directory):
        p = Path(directory)
        p.mkdir(parents=True, exist_ok=True)
        self.processor.save_pretrained(p)
        shutil.copy2(self.normalizer.path, p / "normalization_stats.json")
        contract = dict(format="joint14_abs", physical_dim=14, internal_dim=32,
                        chunk_size=50, fps=25, state_key=STATE_KEY, action_key=ACTION_KEY,
                        normalization_sha256=sha256(self.normalizer.path),
                        normalization="native OpenDM q01/q99; selected Joint14 keys",
                        quantile_clipping=False, relative_actions=False, history_enabled=False,
                        state_gripper="recorded current gripper normalized01",
                        joint_units="radians", gripper_indices=[6,13],
                        mask_columns=[VALID_KEY, "source.terminal_padding", "episode_boundary",
                                      "action.joint_mask (when present)", "internal_dimension_padding"],
                        image_color="RGB", image_size=448, max_length=self.tokenize.max_length)
        (p / "joint14_contract.json").write_text(json.dumps(contract, indent=2)+"\n")

    @classmethod
    def from_pretrained(cls, processor, directory):
        p = Path(directory)
        contract = json.loads((p / "joint14_contract.json").read_text())
        validate_contract(contract)
        return cls(processor, Joint14Normalizer(p / "normalization_stats.json",
                                                contract["normalization_sha256"]),
                   max_length=contract["max_length"])


class Joint14Dataset(EE20Dataset):
    state_key = STATE_KEY
    action_key = ACTION_KEY
    physical_dim = PHYSICAL_DIM
    expected_episodes = 2400
    cameras = ("cam_high", "cam_left_wrist", "cam_right_wrist")
    chunk = staticmethod(joint14_action_chunk)

    def __init__(self, root=MIX24, processor=None):
        if Path(root).resolve() != Path(MIX24).resolve():
            raise ValueError("Joint14 profile is qualified only for the selected mix24 population")
        super().__init__(root, processor)


class Joint14TrainingCollator:
    """Native collation with joint/gripper continuity diagnostics; no new loss."""
    def __init__(self, processor_bridge):
        from opendm.data.collator import TrainingCollator
        self.native = TrainingCollator(processor_bridge.processor.tokenizer.pad_token_id, 1024)
        self.normalizer = processor_bridge.normalizer

    def __call__(self, samples):
        batch = self.native(samples)
        if batch["action_mask"][..., 14:].any():
            raise ValueError("Joint14 padding dimensions must not enter loss")
        physical = self.normalizer.denormalize(batch["action"].numpy())
        valid = batch["action_mask"][..., :14].all(-1).numpy()
        pairs = valid[:, 1:] & valid[:, :-1]
        count = int(pairs.sum())
        metrics = dict(target_continuity_pairs=float(count), target_joint_adjacent_rad_l1=0.0,
                       target_joint_adjacent_rad_max=0.0, target_gripper_adjacent_l1=0.0)
        if count:
            delta = (physical[:, 1:] - physical[:, :-1])[pairs]
            joints = np.abs(np.arctan2(np.sin(delta[:, JOINTS]), np.cos(delta[:, JOINTS])))
            metrics.update(target_joint_adjacent_rad_l1=float(joints.mean()),
                           target_joint_adjacent_rad_max=float(joints.max()),
                           target_gripper_adjacent_l1=float(np.abs(delta[:, GRIPPERS]).mean()))
        batch["_target_continuity"] = metrics
        return batch
