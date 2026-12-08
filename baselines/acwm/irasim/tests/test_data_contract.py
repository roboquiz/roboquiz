import json
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import av
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import CAMERAS, AFFINE_DIMS, align_actions, decode_frames, sha256
from prepare import prepare

class ContractTests(unittest.TestCase):
    def test_alignment_and_invalid_controls(self):
        raw=np.arange(40*20,dtype=np.float32).reshape(40,20)/100
        valid=np.ones(40,bool);valid[8]=False;valid[-1]=False
        aligned,starts=align_actions(raw,valid,np.zeros(20),np.ones(20)*2)
        np.testing.assert_allclose(aligned[1,AFFINE_DIMS],raw[0,AFFINE_DIMS]-1)
        rotation=[i for i in range(20) if i not in AFFINE_DIMS]
        np.testing.assert_array_equal(aligned[1:,rotation],raw[:-1,rotation])
        self.assertTrue(all(not (s<=8<s+15) for s in starts))
        self.assertIn(24,starts)

    def test_three_cameras_split_and_carrier_pts(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);data=base/'data';split=base/'split';output=base/'prepared'
            split.mkdir();(data/'meta/episodes/chunk-000').mkdir(parents=True)
            info=dict(fps=25,data_path='data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet',
                      video_path='videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4')
            (data/'meta/info.json').write_text(json.dumps(info));rows=[];members=[];n=40
            for ep in range(2):
                row={'episode_index':ep,'length':n,'tasks':['task instruction'], 'data/chunk_index':0,'data/file_index':ep}
                for key in CAMERAS.values():
                    for field,value in [('chunk_index',0),('file_index',0),('from_timestamp',ep*n/25),('to_timestamp',(ep+1)*n/25)]:
                        row[f'videos/{key}/{field}']=value
                rows.append(row)
                path=data/info['data_path'].format(chunk_index=0,file_index=ep);path.parent.mkdir(parents=True,exist_ok=True)
                table=pa.table({'episode_index':[ep]*n,'frame_index':list(range(n)), 'timestamp':np.arange(n)/25,
                    'action':np.tile(np.linspace(0,1,20,dtype=np.float32),(n,1)).tolist(),
                    'action_valid':[True]*(n-1)+[False],'action.mask':[[True]*20]*(n-1)+[[False]*20],
                    'source.terminal_padding':[False]*(n-1)+[True], 'source.diagnostic_only':[False]*n})
                pq.write_table(table,path)
                members.append(dict(episode_index=ep,physical_group=f'physical_{ep}',frames=n,task='task',parquet_sha256=sha256(path)))
            pq.write_table(pa.Table.from_pylist(rows),data/'meta/episodes/chunk-000/file-000.parquet')
            for camera,key in CAMERAS.items():
                video=data/info['video_path'].format(video_key=key,chunk_index=0,file_index=0)
                video.parent.mkdir(parents=True,exist_ok=True)
                with av.open(str(video),'w') as container:
                    stream=container.add_stream('libx264',rate=25);stream.width=64;stream.height=48;stream.pix_fmt='yuv420p'
                    for i in range(n*2):
                        image=np.full((48,64,3),20+i,dtype=np.uint8)
                        for packet in stream.encode(av.VideoFrame.from_ndarray(image,format='rgb24')):container.mux(packet)
                    for packet in stream.encode():container.mux(packet)
            for name,member in zip(['train','val'],members):
                (split/f'{name}_members.jsonl').write_text(json.dumps(member)+'\n')
            stats=dict(features={'action':{'q01':[0.]*20,'q99':[1.]*20}},training_members_sha256=sha256(split/'train_members.jsonl'))
            stats_file=split/'normalization_stats.json';stats_file.write_text(json.dumps(stats))
            prepare(data,split,stats_file,output)
            manifest=json.loads((output/'manifest.json').read_text())
            self.assertEqual(len(manifest['records']),6)
            self.assertEqual({r['camera'] for r in manifest['records']},set(CAMERAS))
            self.assertEqual(sum(r['split']=='val' for r in manifest['records']),3)
            record=next(r for r in manifest['records'] if r['episode_index']==1)
            frames=list(decode_frames(record['video'],record['from_timestamp'],3,16))
            self.assertEqual(len(frames),16)
            self.assertLess(abs(float(frames[0].mean())-63),5)
            self.assertLess(abs(float(frames[-1].mean())-78),5)
            # Camera-specific cache paths must never alias the head latent.
            try:
                import torch
            except ImportError:
                torch=None
            if torch is not None:
                from data import ThreeViewDataset
                cache=base/'latents';cache.mkdir()
                (cache/'signature.json').write_text(json.dumps({'manifest_sha256':sha256(output/'manifest.json')}))
                for r in manifest['records']:
                    dest=cache/(r['key']+'.pt');dest.parent.mkdir(parents=True,exist_ok=True)
                    value=list(CAMERAS).index(r['camera'])
                    torch.save(torch.full((n,4,32,40),float(value)),dest)
                dataset=ThreeViewDataset(output,cache,'train')
                self.assertEqual({r['camera'] for r in dataset.records},set(CAMERAS))
                for i,r in enumerate(dataset.records):
                    sample_index=next(j for j,(record_index,_) in enumerate(dataset.samples) if record_index==i)
                    item=dataset[sample_index]
                    self.assertEqual(item['action'].shape,(15,20))
                    self.assertEqual(float(item['latent'].mean()),list(CAMERAS).index(r['camera']))
            eval_root=base/'evaluation';eval_root.mkdir();(eval_root/'task').symlink_to(data,target_is_directory=True)
            (eval_root/'EVALUATION_INDEX.json').write_text(json.dumps({'episodes':2,'groups':[{'path':'task','task':'task','family':'ID'}]}))
            prepare(eval_root,None,stats_file,base/'prepared_eval',evaluation=True)
            evaluation=json.loads((base/'prepared_eval/manifest.json').read_text())
            self.assertEqual(len(evaluation['records']),6)
            self.assertEqual({r['split'] for r in evaluation['records']},{'evaluation'})
            with self.assertRaises(FileExistsError):prepare(data,split,stats_file,output)
            # A changed normalization reference must fail before creating a valid manifest.
            stats['training_members_sha256']='wrong';stats_file.write_text(json.dumps(stats))
            with self.assertRaises(AssertionError):prepare(data,split,stats_file,base/'bad')

if __name__=='__main__':unittest.main()
