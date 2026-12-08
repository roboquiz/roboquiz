"""Real eight-GPU training, replaying one node's original 24-rank data streams."""
import functools
import multiprocessing as mp
import os
from pathlib import Path
import sys
import traceback

from mix24_train import MixDataset, trainer, dist
from balanced_sampler import TaskEpisodeBalancedSampler
from native_worker_capture import allow_capture, start_monitor
from torch.utils.data import DataLoader, get_worker_info

_slots = None


def validate_native_diagnostic(args):
    if (not args.diagnostic_no_checkpoints or not 1 <= args.max_steps <= 1000
            or args.resume or args.sample_after or args.workers != 2
            or args.global_batch != 48 or args.micro_batch_per_gpu != 1):
        raise ValueError('Native diagnostic requires 1..1000 fresh steps, GB48/micro1, '
                         'two workers, no checkpoints, no resume and no sampling')


def worker_init(worker_id, slots):
    global _slots
    allow_capture()
    _slots = slots
    import av
    print(f'[WORKER ENV] rank={os.environ["RANK"]} worker={worker_id} '
          f'pid={os.getpid()} av={av.__version__} av_log_level={av.logging.get_level()}', flush=True)


class ObservedDataset(MixDataset):
    def __getitem__(self, index):
        import time
        slot = _slots[get_worker_info().id]
        flat = index[0] if isinstance(index, (tuple, list)) else index
        slot[0], slot[2] = os.getpid(), int(flat)
        slot[1] = time.monotonic()
        try:
            return super().__getitem__(index)
        finally:
            slot[1] = 0


class ReplaySampler(TaskEpisodeBalancedSampler):
    def __init__(self, dataset, *, num_replicas, rank, **kwargs):
        base = int(os.environ.get('DEBUG_REPLAY_RANK_BASE', '16'))
        if num_replicas != 8 or base not in (0, 8, 16):
            raise ValueError('Expected 8 real ranks and replay base 0, 8 or 16')
        super().__init__(dataset, num_replicas=24, rank=base+rank, **kwargs)
        print(f'[REPLAY] real_rank={rank} original_rank={base+rank} sampler_world=24', flush=True)


class ObservedLoader(DataLoader):
    def __init__(self, *args, **kwargs):
        if kwargs['num_workers'] != 2:
            raise ValueError('Replay requires the original two workers per GPU')
        slots = [mp.get_context('fork').RawArray('d', 3) for _ in range(2)]
        kwargs['worker_init_fn'] = functools.partial(worker_init, slots=slots)
        kwargs['multiprocessing_context'] = 'fork'
        super().__init__(*args, **kwargs)
        self.observer_slots = slots
        self.observer_started = False

    def __iter__(self):
        iterator = super().__iter__()  # Fork workers before adding observer thread.
        if not self.observer_started:
            self.observer_started = True
            start_monitor(self.observer_slots,
                          Path(os.environ['MIX_OUTPUT'])/'_diagnostics'/'native'/f'rank{os.environ["RANK"]}',
                          (45, 90))
        return iterator


if __name__ == '__main__':
    trainer.RoboDojoDataset = ObservedDataset
    trainer.TaskEpisodeBalancedSampler = ReplaySampler
    trainer.DataLoader = ObservedLoader
    # Extend only this diagnostic entry; the ordinary trainer keeps its 100-step guard.
    trainer.validate_diagnostic_mode = validate_native_diagnostic
    original_arguments = trainer.arguments
    def arguments():
        args = original_arguments()
        validate_native_diagnostic(args)
        args.debug_sampler_world = 24
        args.debug_replay_rank_base = int(os.environ.get('DEBUG_REPLAY_RANK_BASE', '16'))
        args.debug_native_capture_seconds = [45, 90]
        args.wandb_group = 'debug-8gpu-native'
        args.wandb_name = f'replay24-ranks{args.debug_replay_rank_base}-{args.debug_replay_rank_base+7}'
        return args
    trainer.arguments = arguments
    try:
        trainer.main()
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        # Do not let failed rank cleanup wait another NCCL timeout for its peers.
        os._exit(1)
    finally:
        if trainer.DIAGNOSTIC: trainer.DIAGNOSTIC.close()
        if trainer.PROGRESS: trainer.PROGRESS.close()
    if trainer.TRACKER: trainer.TRACKER.finish(exit_code=0)
    if dist.is_initialized(): dist.destroy_process_group()
