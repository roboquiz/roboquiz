"""Replayable task -> episode -> window sampling for RoboDojo efficiency runs."""
from __future__ import annotations

import math

from torch.utils.data import Sampler


MASK64 = (1 << 64) - 1


def splitmix64(value):
    value = (int(value) + 0x9E3779B97F4A7C15) & MASK64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK64
    return value ^ (value >> 31)


class TaskEpisodeBalancedSampler(Sampler):
    """Balance task exposure independently of trajectory duration.

    Every consecutive group of ``num_tasks`` global samples contains each task
    once. Episode and window are then sampled uniformly with replacement.  An
    item also carries a deterministic augmentation seed to dataset workers.
    """

    def __init__(self, dataset, *, num_replicas, rank, seed=42, drop_last=True):
        if not 0 <= rank < num_replicas:
            raise ValueError("Invalid distributed rank")
        if not dataset.task_episode_ranges:
            raise ValueError("Dataset exposes no task/episode ranges")
        self.dataset = dataset
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.seed = int(seed)
        self.epoch = 0
        self.start_offset = 0
        if drop_last:
            self.num_samples = len(dataset) // self.num_replicas
        else:
            self.num_samples = math.ceil(len(dataset) / self.num_replicas)
        self.task_ids = tuple(sorted(dataset.task_episode_ranges))

    def set_epoch(self, epoch):
        self.epoch = int(epoch)
        self.start_offset = 0

    def seek(self, samples_seen):
        epoch, offset = divmod(int(samples_seen), self.num_samples)
        self.set_epoch(epoch)
        self.start_offset = offset
        return epoch, offset

    def _item(self, local_position):
        global_position = local_position * self.num_replicas + self.rank
        task_count = len(self.task_ids)
        round_index, slot = divmod(global_position, task_count)
        # Rotate rather than reshuffle to preserve one occurrence per task/round.
        rotation = splitmix64(self.seed ^ self.epoch ^ round_index) % task_count
        task_id = self.task_ids[(slot + rotation) % task_count]
        episodes = self.dataset.task_episode_ranges[task_id]
        episode_key = splitmix64(self.seed ^ (self.epoch << 32) ^ global_position ^ (task_id << 8))
        base, count, _ = episodes[episode_key % len(episodes)]
        window_key = splitmix64(episode_key ^ 0xD1B54A32D192ED03)
        flat_index = base + window_key % count
        augmentation_seed = splitmix64(window_key ^ 0x94D049BB133111EB) % (2**63 - 1)
        return int(flat_index), int(augmentation_seed)

    def __iter__(self):
        return (self._item(position) for position in range(self.start_offset, self.num_samples))

    def __len__(self):
        return self.num_samples - self.start_offset


class TaskEpisodeBalancedBatchSampler(Sampler):
    """Yield task-homogeneous local batches for dense packed attention.

    A local batch shares one task prompt, hence one tokenized causal length.
    Across rank-batches, tasks still follow the same replayable balanced cycle.
    """

    def __init__(self, dataset, *, batch_size, num_replicas, rank, seed=42, drop_last=True):
        if batch_size <= 0 or not 0 <= rank < num_replicas:
            raise ValueError("Invalid batch size or distributed rank")
        if not dataset.task_episode_ranges:
            raise ValueError("Dataset exposes no task/episode ranges")
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.seed = int(seed)
        self.epoch = 0
        self.start_offset = 0
        denominator = self.num_replicas * self.batch_size
        self.num_batches = (len(dataset) // denominator if drop_last
                            else math.ceil(len(dataset) / denominator))
        self.task_ids = tuple(sorted(dataset.task_episode_ranges))

    def set_epoch(self, epoch):
        self.epoch = int(epoch)
        self.start_offset = 0

    def seek(self, batches_seen):
        epoch, offset = divmod(int(batches_seen), self.num_batches)
        self.set_epoch(epoch)
        self.start_offset = offset
        return epoch, offset

    def _item(self, global_group, item_offset, task_id):
        sample_position = global_group * self.batch_size + item_offset
        episodes = self.dataset.task_episode_ranges[task_id]
        episode_key = splitmix64(
            self.seed ^ (self.epoch << 32) ^ sample_position ^ (task_id << 8)
        )
        base, count, _ = episodes[episode_key % len(episodes)]
        window_key = splitmix64(episode_key ^ 0xD1B54A32D192ED03)
        flat_index = base + window_key % count
        augmentation_seed = splitmix64(window_key ^ 0x94D049BB133111EB) % (2**63 - 1)
        return int(flat_index), int(augmentation_seed)

    def _batch(self, local_batch_position):
        global_group = local_batch_position * self.num_replicas + self.rank
        task_count = len(self.task_ids)
        round_index, slot = divmod(global_group, task_count)
        rotation = splitmix64(self.seed ^ self.epoch ^ round_index) % task_count
        task_id = self.task_ids[(slot + rotation) % task_count]
        return [self._item(global_group, offset, task_id) for offset in range(self.batch_size)]

    def __iter__(self):
        return (self._batch(position) for position in range(self.start_offset, self.num_batches))

    def __len__(self):
        return self.num_batches - self.start_offset


class TaskEpisodeBalancedGroupedSampler(Sampler):
    """Flatten homogeneous groups so DataLoader workers decode samples in parallel."""

    def __init__(self, dataset, *, group_size, num_replicas, rank, seed=42, drop_last=True):
        self.group_size = int(group_size)
        self.groups = TaskEpisodeBalancedBatchSampler(
            dataset, batch_size=group_size, num_replicas=num_replicas,
            rank=rank, seed=seed, drop_last=drop_last)

    def set_epoch(self, epoch):
        self.groups.set_epoch(epoch)

    def seek(self, samples_seen):
        if int(samples_seen) % self.group_size:
            raise ValueError("Grouped sampler resume must align to a complete local micro batch")
        return self.groups.seek(int(samples_seen) // self.group_size)

    def __iter__(self):
        return (item for group in self.groups for item in group)

    def __len__(self):
        return len(self.groups) * self.group_size
