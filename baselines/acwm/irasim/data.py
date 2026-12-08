import functools
import json
from pathlib import Path
import numpy as np
import torch
from common import sha256

class ThreeViewDataset(torch.utils.data.Dataset):
    def __init__(self, prepared, cache, split, interval=1):
        self.root=Path(prepared); self.cache=Path(cache)
        manifest_path=self.root/'manifest.json'
        self.manifest=json.loads(manifest_path.read_text())
        signature=json.loads((self.cache/'signature.json').read_text())
        assert signature['manifest_sha256']==sha256(manifest_path), 'Stale latent cache'
        self.records=[r for r in self.manifest['records'] if r['split']==split]
        self.samples=[]
        for i,r in enumerate(self.records):
            assert (self.cache/(r['key']+'.pt')).is_file(), r['key']
            with np.load(self.root/r['arrays']) as arrays:
                starts=arrays['valid_starts']
                self.samples.extend((i,int(s)) for s in starts if int(s)%interval==0)
        assert self.samples, f'No samples for {split}'
    def __len__(self):return len(self.samples)
    @functools.lru_cache(maxsize=2)
    def latent(self,i):
        r=self.records[i]
        x=torch.load(self.cache/(r['key']+'.pt'),map_location='cpu',mmap=True,weights_only=True)
        assert x.shape==(r['frames'],4,32,40)
        return x
    @functools.lru_cache(maxsize=8)
    def actions(self,i):
        with np.load(self.root/self.records[i]['arrays']) as arrays:return arrays['actions'].copy()
    def __getitem__(self,index):
        i,s=self.samples[index]
        return {'latent':self.latent(i)[s:s+16].clone(),
                'action':torch.from_numpy(self.actions(i)[s+1:s+16].copy()),
                'camera':self.records[i]['camera']}
