from pathlib import Path
import datetime,json,hashlib,torch,sys
from omegaconf import OmegaConf
p=Path(__file__).resolve().parent;b=(p/'assets').resolve();run=b/'runs/frame_ada_policy_mix24_20261105'
sys.path.insert(0,str(b/'IRASim'))
from models import get_models
cfg=OmegaConf.load(p/'config.yaml')
manifest=dict(created_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),format='irasim_inference_model_ema.v1',assets=str(b),weights=[],checks=[])
for step in [240000,300000]:
 source=run/f'checkpoints/{step:07d}.pt';dest=p/f'weights/{step:07d}.pt'
 original=torch.load(source,map_location='cpu',mmap=True)
 assert original['step']==step
 payload=dict(model=original['model'],ema=original['ema'],step=step,args=original['args'],format='irasim_inference_model_ema.v1')
 temporary=dest.with_suffix('.tmp');torch.save(payload,temporary);temporary.replace(dest)
 exported=torch.load(dest,map_location='cpu',mmap=True,weights_only=True)
 assert set(exported)==set(payload) and exported['step']==step
 model=get_models(cfg)
 for key in ['model','ema']:
  assert set(original[key])==set(exported[key])
  for name,tensor in original[key].items():
   assert torch.equal(tensor,exported[key][name]),(step,key,name)
  model.load_state_dict(exported[key],strict=True)
 del model
 digest=hashlib.sha256()
 with dest.open('rb') as stream:
  for block in iter(lambda:stream.read(8*1024*1024),b''):digest.update(block)
 manifest['weights'].append(dict(step=step,path=str(dest.relative_to(p)),bytes=dest.stat().st_size,sha256=digest.hexdigest(),source_training_checkpoint=str(source),tensor_exact_match=True,strict_model_load=True))
 print('EXPORTED',step,dest.stat().st_size,digest.hexdigest(),flush=True)
 del original,payload,exported
for name in ['infer.py','run_inference.sh','config.yaml','environment.lock.txt']:
 file=p/name;manifest['checks'].append(dict(path=name,bytes=file.stat().st_size,sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
manifest['complete']=True
(p/'MANIFEST.json').write_text(json.dumps(manifest,indent=2))
print('EXPORT_COMPLETE',p,flush=True)
