"""Skip consumed indices, not decoded dataset items, when restoring a run."""
from itertools import islice
from torch.utils.data import DistributedSampler


class ResumeDistributedSampler(DistributedSampler):
    start_offset = 0

    def set_epoch(self, epoch):
        super().set_epoch(epoch)
        self.start_offset = 0

    def seek(self, samples_seen):
        epoch, offset = divmod(samples_seen, self.num_samples)
        self.set_epoch(epoch)
        self.start_offset = offset
        return epoch, offset

    def __iter__(self):
        return islice(super().__iter__(), self.start_offset, None)

    def __len__(self):
        return self.num_samples-self.start_offset
