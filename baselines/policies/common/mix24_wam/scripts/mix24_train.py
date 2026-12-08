"""Train native Edge on the SDK EE20 dataset using the existing Cosmos trainer.

Full-horizon sampling excludes the final 32 anchor positions per episode, so
no padded or invalid action/video ever reaches the model or its loss.
"""
from pathlib import Path
import json
import os
import sys
import traceback
from functools import lru_cache

LEGACY = Path(os.environ.get('COSMOS_LEGACY_TRAIN', str(Path(__file__).resolve().parent/'legacy')))
sys.path.insert(0, str(LEGACY))
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import data as old_data
import train as trainer
from balanced_sampler import TaskEpisodeBalancedBatchSampler, splitmix64
from worker_diagnostics import get_worker_trace


class MixDataset(old_data.RoboDojoDataset):
    def __init__(self, root, stats, *, seed=42, smoke=False, max_episodes=0,
                 video_frames=9, video_frame_stride=4, image_augmentation='none', **kwargs):
        self.root, self.seed = Path(root), seed
        self.info = old_data.read_json(self.root / 'meta/info.json')
        if (self.info['total_episodes'], self.info['fps'], self.info['features']['action']['shape']) != (2400, 25, [20]):
            raise ValueError('Not the expected full 2400 EE20/25Hz release')
        raw = old_data.read_json(stats)
        self.stats = {'action_normalization': 'quantile', 'data_revision': 'mix24-sdk-ee20-instruction-v2'}
        for feature, prefix in [('action', ''), ('observation.state', 'state_')]:
            for k in ('q01', 'q99'):
                arr = np.array(raw[feature][k], dtype=np.float32)
                for i in (3, 4, 5, 6, 7, 8, 13, 14, 15, 16, 17, 18):
                    arr[i] = -1 if k == 'q01' else 1
                for i in (9, 19):
                    arr[i] = 0 if k == 'q01' else 1
                self.stats[prefix+k] = arr.tolist()
        self.stats['q99'] = np.maximum(np.array(self.stats['q99']), np.array(self.stats['q01']) + .002).tolist()
        self.stats['state_q99'] = np.maximum(np.array(self.stats['state_q99']), np.array(self.stats['state_q01']) + .002).tolist()
        self.protocol = 'mix24_full2400'
        self.contract = 'mix24_sdk_ee20_absolute_25hz_full2400_v1'
        self.action_representation, self.action_dim, self.source_action_dim = 'absolute_ee_rot6d', 20, 20
        self.subset_manifest_path = None
        self.subset_manifest_sha256 = None
        self.efficiency_tasks, self.evaluation_task_indices, self.experiment = [], [], None
        if (video_frames, video_frame_stride) != (9, 4):
            raise ValueError('This entry is pinned to 9 frames, stride 4')
        self.video_offsets = np.arange(9) * 4
        self.image_augmentation = image_augmentation
        self.tasks = {int(r['task_index']): r['task'] for r in pq.read_table(self.root/'meta/tasks.parquet').to_pylist()}
        inverse = {v: k for k, v in self.tasks.items()}
        inventory = old_data.read_json(self.root/'provenance/INVENTORY2400.v1.json')['records']
        scenes = {int(x['mix_episode_index']): x['task'] for x in inventory}
        episodes = pq.read_table(self.root/'meta/episodes/chunk-000/file-000.parquet', columns=[
            'episode_index','length','tasks','data/chunk_index','data/file_index',
            *[f'videos/observation.images.{cam}/{field}' for cam in old_data.CAMERAS
              for field in ('chunk_index','file_index','from_timestamp')]]).to_pylist()
        self.selected, self.counts = [], []
        self.scene_texts = {}
        for ep in sorted(episodes, key=lambda r: r['episode_index']):
            idx = int(ep['episode_index'])
            task = inverse[ep['tasks'][0]]
            ep['_task'], ep['_scene'] = task, scenes[idx]
            count = int(ep['length']) - 32
            if count <= 0:
                raise ValueError(f'Episode {idx} is shorter than one full window')
            for path in [self.data_path(ep), *[self.video_path(ep,c) for c in old_data.CAMERAS]]:
                if not path.is_file(): raise FileNotFoundError(path)
            self.selected.append(ep); self.counts.append(count)
            self.scene_texts.setdefault(ep['_scene'], set()).add(task)
            if max_episodes and len(self.selected) >= max_episodes: break
        if not smoke and (len(self.selected) != 2400 or len(self.scene_texts) != 24):
            raise ValueError('Expected all 2400 episodes and 24 scenes')
        self.cumulative = np.cumsum(self.counts)
        self.selected_episode_ids = [int(e['episode_index']) for e in self.selected]
        self.task_episode_ranges = {}
        self.scene_episode_ranges = {}
        self.prompt_ranges = {}
        scene_ids = {name: i for i,name in enumerate(sorted(self.scene_texts))}
        for ep, end, count in zip(self.selected, self.cumulative, self.counts):
            entry = (int(end)-count, count, int(ep['episode_index']))
            self.task_episode_ranges.setdefault(scene_ids[ep['_scene']], []).append(entry)
            self.scene_episode_ranges.setdefault(ep['_scene'], []).append((ep['_task'], entry))
            self.prompt_ranges.setdefault((ep['_scene'],ep['_task']), []).append(entry)

    @lru_cache(maxsize=8)
    def rows(self, path):
        table = pq.read_table(path, columns=['index','episode_index','frame_index','timestamp',
                              'observation.state','action','action_valid','action.mask'])
        return {key: np.asarray(table[key].to_pylist()) for key in table.column_names}

    def __getitem__(self, index):
        aug = None
        if isinstance(index, (tuple, list)): index, aug = index
        i = int(index)
        if i < 0 or i >= len(self): raise IndexError(i)
        j = int(np.searchsorted(self.cumulative, i, side='right'))
        start = i - (int(self.cumulative[j-1]) if j else 0)
        ep = self.selected[j]
        trace = get_worker_trace()
        if trace:
            trace.begin(index=i, episode=ep['episode_index'], scene=ep['_scene'], start=start)
        try:
            return self._load_sample(ep, i, start, aug, trace)
        except BaseException:
            if trace: trace.failed()
            raise
        finally:
            if trace: trace.finish()

    def _load_sample(self, ep, i, start, aug, trace):
        if trace: trace.mark('parquet', path=str(self.data_path(ep)))
        rows = self.episode_rows(ep)
        actions = np.asarray(rows['action'][start:start+32], np.float32)
        state = np.asarray(rows['observation.state'][start], np.float32)
        if not (rows['action_valid'][start:start+32].all() and rows['action.mask'][start:start+32].all()):
            raise ValueError(f'Invalid action inside selected full window: episode={ep["episode_index"]} start={start}')
        if actions.shape != (32,20) or not np.isfinite(actions).all() or not np.isfinite(state).all():
            raise ValueError('Invalid EE20 values')
        out = {'actions': torch.from_numpy(old_data.normalize(actions,self.stats)),
               'state': torch.from_numpy(old_data.normalize(state,self.stats,kind='state')),
               'prompts': self.tasks[ep['_task']], 'action_valid_mask': torch.ones(20,dtype=torch.bool),
               'state_valid_mask': torch.tensor(True), 'camera_valid_mask': torch.ones(3,dtype=torch.bool)}
        decoded = {}
        for cam in old_data.CAMERAS:
            key=f'observation.images.{cam}'
            times=rows['timestamp'][start+self.video_offsets]+float(ep[f'videos/{key}/from_timestamp'])
            if trace: trace.mark('video_decode', camera=cam, path=str(self.video_path(ep,cam)))
            decoded[cam]=old_data.decode_frames(self.video_path(ep,cam),times)
        if trace: trace.mark('augment_and_resize')
        if self.image_augmentation == 'droid':
            decoded=old_data.augment_droid_rgb(decoded, aug if aug is not None else old_data._stable_u64(self.seed, ep['episode_index'], start))
        for cam in old_data.CAMERAS:
            size=(256,320) if cam=='cam_high' else (128,160)
            out['video_'+cam]=torch.stack([old_data.resize_rgb(x,*size) for x in decoded[cam]])
        out['task_index'],out['episode_index']=ep['_task'],int(ep['episode_index'])
        if trace: trace.mark('sample_ready')
        return out


class MixGroupedSampler(trainer.TaskEpisodeBalancedGroupedSampler):
    def __init__(self, dataset, **kwargs):
        super().__init__(dataset, **kwargs)
        self.groups = MixGroups(dataset, batch_size=kwargs['group_size'],
            num_replicas=kwargs['num_replicas'],rank=kwargs['rank'],seed=kwargs['seed'],drop_last=kwargs['drop_last'])


class MixGroups(TaskEpisodeBalancedBatchSampler):
    def _batch(self, local_batch_position):
        group = local_batch_position*self.num_replicas+self.rank
        scene_names=tuple(sorted(self.dataset.scene_episode_ranges))
        round_index,slot=divmod(group,len(scene_names))
        scene=scene_names[(slot+splitmix64(self.seed ^ self.epoch ^ round_index))%len(scene_names)]
        members=self.dataset.scene_episode_ranges[scene]
        prompt=members[splitmix64(self.seed ^ (self.epoch << 32) ^ group)%len(members)][0]
        # Group by the exact instruction, not merely scene: dense text packs need equal lengths.
        choices=self.dataset.prompt_ranges[(scene,prompt)]
        out=[]
        for offset in range(self.batch_size):
            position=group*self.batch_size+offset
            key=splitmix64(self.seed ^ (self.epoch << 32) ^ position ^ (prompt << 8))
            base,count,_=choices[key%len(choices)]
            window=splitmix64(key ^ 0xD1B54A32D192ED03)
            aug=splitmix64(window ^ 0x94D049BB133111EB)%(2**63)
            out.append((int(base+window%count),int(aug)))
        return out


if __name__ == '__main__':
    trainer.RoboDojoDataset = MixDataset
    trainer.TaskEpisodeBalancedGroupedSampler = MixGroupedSampler
    code=1
    try:
        trainer.main(); code=0
    except BaseException:
        print(f'[TRAIN ERROR] rank={os.environ.get("RANK", "unknown")} '
              'original exception before distributed cleanup:', file=sys.stderr, flush=True)
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        raise
    finally:
        if trainer.DIAGNOSTIC: trainer.DIAGNOSTIC.close()
        if trainer.PROGRESS: trainer.PROGRESS.close()
        if trainer.TRACKER: trainer.TRACKER.finish(exit_code=code)
        # On failure, destroying NCCL here can hang while peers are still in a
        # collective, hiding the originating traceback. Let torchrun terminate
        # the remaining processes instead; normal completion still cleans up.
        if code == 0 and dist.is_initialized(): dist.destroy_process_group()
