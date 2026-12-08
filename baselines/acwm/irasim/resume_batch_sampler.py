"""Skip restored batches in the index stream, without reading their data."""
from itertools import islice


class ResumeBatchSampler:
    def __init__(self, sampler, batch_size, drop_last=True):
        if not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError('batch_size must be a positive integer')
        self.sampler = sampler
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.start_batch = 0

    def __iter__(self):
        if not isinstance(self.start_batch, int) or self.start_batch < 0:
            raise ValueError('start_batch must be a nonnegative integer')
        indices = islice(iter(self.sampler), self.start_batch * self.batch_size, None)
        while True:
            batch = list(islice(indices, self.batch_size))
            if not batch or (self.drop_last and len(batch) < self.batch_size):
                return
            yield batch

    def __len__(self):
        count = len(self.sampler)
        batches = count // self.batch_size if self.drop_last else (count + self.batch_size - 1) // self.batch_size
        return max(0, batches - self.start_batch)
