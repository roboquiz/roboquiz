"""Strict native Ctrl-World causal32 forecasts; full RGB outputs and all cases retained."""
import argparse,sys,time,subprocess,traceback
from pathlib import Path
from .common import read,write,sha,ref,checked,case_rows

def video(frames,path):
 n,h,w,_=frames.shape;log=path.with_suffix('.ffmpeg.log').open('w')
 p=subprocess.Popen(['ffmpeg','-v','warning','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r','25','-i','pipe:0','-an','-c:v','libx264','-threads','2','-preset','fast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=log)
 import numpy as np
 for frame in frames:p.stdin.write(np.ascontiguousarray(frame).tobytes())
 p.stdin.close();assert p.wait()==0;log.close()
 d=read_video(path);assert int(d['nb_read_frames'])==n and d['r_frame_rate']=='25/1'
 return {**ref(path),**d}
def read_video(path):
 import json
 return json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames,r_frame_rate,width,height','-of','json',str(path)],text=True))['streams'][0]

def run(c,inputs,ids,output):
 import numpy as np,torch
 from PIL import Image,ImageDraw
 sys.path.insert(0,c['policy_source_root'])
 from ctrlworld_ee20.data import V4EE20Dataset
 from ctrlworld_ee20.policy import EE20CtrlWorld
 from ctrlworld_ee20.checkpoint import materialize_nonpersistent_buffers
 from ctrlworld_ee20.latent_cache import EpisodeDecoder
 from transformers import CLIPTokenizer
 assert torch.cuda.device_count()==1
 torch.set_num_threads(2);torch.manual_seed(0)
 p=read(inputs);assert p['pipeline_execution']=='PASS' and p['N_valid']==len(c['cases'])
 for path,h in p['sources_sha256'].items():assert sha(path)==h,path
 cp=Path(c['checkpoint']);cfg=read(cp/'config.json');norm=read(cp/'normalization.json')
 assert read(cp/'manifest.json')['files']['model.pt']['sha256']==c['checkpoint_model_sha256']
 ds=V4EE20Dataset(cfg['dataset_root'],'test',norm,32,config=cfg,use_cache=True)
 base={w['episode_key']:w for w in ds.windows};ds.windows.append(None);index=len(ds.windows)-1
 model=EE20CtrlWorld(cfg);state=torch.load(cp/'model.pt',map_location='cpu',weights_only=True,mmap=True)
 result=model.load_state_dict(state,strict=True,assign=True);assert not result.missing_keys and not result.unexpected_keys
 materialize_nonpersistent_buffers(model);model.tokenizer=CLIPTokenizer.from_pretrained(str(cp/'tokenizer'),local_files_only=True)
 model=model.to('cuda').eval().requires_grad_(False);del state
 model.pipeline.set_progress_bar_config(disable=True)
 out=Path(output);out.mkdir();write(out/'load.json',{'strict':True,'torch':torch.__version__,'source':c['policy_source_root'],'checkpoint_sha256':c['checkpoint_model_sha256'],'gpu':torch.cuda.get_device_name(0)})
 outcomes=[]
 for item in p['rows']:
  if item['id'] not in ids:continue
  sid=item['id'];r=item['record'];n=r['frames'];dest=Path(c['output_root'])/'predictions'/sid;dest.mkdir(parents=True,exist_ok=False);begin=time.time()
  try:
   decoder=EpisodeDecoder(r,c['dataset_root'],n)
   gt=np.lib.format.open_memmap(dest/'gt_tshape.npy',mode='w+',dtype=np.uint8,shape=(n,384,320,3))
   pred=np.lib.format.open_memmap(dest/'pred_tshape.npy',mode='w+',dtype=np.uint8,shape=gt.shape)
   available=np.load(checked(item['availability']));written=np.zeros(n,bool);written[0]=True;pred[:]=0
   first=((decoder.read([0])[0]+1)*127.5).round().clamp(0,255).byte().permute(1,2,0).numpy();pred[0]=first;segments=[];covered=0
   for j,start in enumerate(item['forecast_starts']):
    ds.windows[index]=dict(base[r['episode_key']],start_frame=start)
    record,rows,condition,details=ds.numeric(index)
    assert max(rows[:7])==start and min(rows[7:])==start+1 and len(rows)==39
    hist,identity=ds.cache.read(record,rows[:7],n);assert hist.shape==(7,4,48,40)
    batch={'latent':hist[None].to('cuda'),'condition':torch.from_numpy(condition)[None].to('cuda'),'roles':torch.tensor(details['condition_roles'],device='cuda')[None],'command_valid':torch.ones((1,32),device='cuda',dtype=torch.bool),'texts':[record['instruction']]}
    now=time.time()
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):latent=model.infer(batch,seed=0,denoise_steps=25)
    assert latent.shape==(1,32,4,48,40) and torch.isfinite(latent).all()
    with torch.inference_mode(),torch.autocast('cuda',enabled=False):rgb=model.pipeline.decode_latents(latent.float(),32,decode_chunk_size=8)[0].permute(1,2,3,0)
    assert rgb.shape==(32,384,320,3) and torch.isfinite(rgb).all()
    rgb=((rgb+1)*127.5).round().clamp(0,255).byte().cpu().numpy();skip=max(0,covered-start)
    pred[start+1+skip:start+33]=rgb[skip:];written[start+1+skip:start+33]=True;covered=start+32
    segments.append({'start':start,'history_rows':rows[:7],'command_rows':details['command_rows'],'target_rows':rows[7:],'kept_target_rows':rows[7+skip:],'history_cache_identity':identity,'seconds':time.time()-now,'GT_reconditioned':True,'future_GT_in_model_input':False,'seed':0,'denoise_steps':25,'guidance':[1.,1.]})
    write(dest/'progress.json',{'chunk':j+1,'chunks':len(item['forecast_starts']),'covered':covered,'expected':n-1})
    print('FORECAST',sid,j+1,len(item['forecast_starts']),flush=True);del latent,rgb,batch,hist
   np.testing.assert_array_equal(written,available)
   for start in range(0,n,32):
    gt[start:start+32]=((decoder.read(list(range(start,min(start+32,n))))+1)*127.5).round().clamp(0,255).byte().permute(0,2,3,1).numpy()
   gt.flush();pred.flush();np.testing.assert_array_equal(gt[0],pred[0])
   assert sum(len(s['kept_target_rows']) for s in segments)==int(available[1:].sum())
   assert [t for s in segments for t in s['kept_target_rows']]==np.flatnonzero(available[1:]).__add__(1).tolist()
   pages=[];snapshots=sorted(set([0,n//4,n//2,3*n//4,n-1]))
   for t in snapshots:
    im=Image.new('RGB',(640,410));im.paste(Image.fromarray(gt[t]),(0,26));im.paste(Image.fromarray(pred[t]),(320,26));ImageDraw.Draw(im).text((330,100),'NOT PREDICTED: invalid command' if not available[t] else '',fill='red');ImageDraw.Draw(im).text((4,4),f'{sid} GT | CtrlWorld50000 t={t/25:.2f}s; GT history/32',fill='white');pages.append(np.asarray(im))
   Image.fromarray(np.concatenate(pages)).save(dest/'overview.jpg',quality=92)
   vids={}
   for label,arr in [('gt',gt),('prediction',pred)]:vids[label]=video(arr,dest/(label+'.mp4'))
   # Stream the side-by-side without allocating a second episode-sized array.
   vpath=dest/'comparison.mp4';log=(dest/'comparison.ffmpeg.log').open('w')
   proc=subprocess.Popen(['ffmpeg','-v','warning','-f','rawvideo','-pix_fmt','rgb24','-s','640x410','-r','25','-i','pipe:0','-an','-c:v','libx264','-threads','2','-preset','fast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(vpath)],stdin=subprocess.PIPE,stderr=log)
   for t in range(n):
    im=Image.new('RGB',(640,410));im.paste(Image.fromarray(gt[t]),(0,26));im.paste(Image.fromarray(pred[t]),(320,26));ImageDraw.Draw(im).text((330,100),'NOT PREDICTED: invalid command' if not available[t] else '',fill='red');ImageDraw.Draw(im).text((4,4),f'GT | CtrlWorld50000 {sid} {t/25:.2f}s | GT reset32f',fill='white');proc.stdin.write(np.asarray(im).tobytes())
   proc.stdin.close();assert proc.wait()==0;log.close();assert int(read_video(vpath)['nb_read_frames'])==n
   result={'pipeline_execution':'PASS','id':sid,'task':item['task'],'N_frames':n,'N_future_frames':n-1,'GT':ref(dest/'gt_tshape.npy'),'prediction':ref(dest/'pred_tshape.npy'),'actual_ee':item['actual_ee'],'availability':item['availability'],'N_available_future':item['N_available_future'],'input_status':item['input_status'],'videos':vids,'comparison':ref(vpath),'overview':ref(dest/'overview.jpg'),'segments':segments,'checkpoint_sha256':c['checkpoint_model_sha256'],'no_future_GT_condition':True,'GT_reconditioned':True,'seconds':time.time()-begin,'peak_allocated_GiB':torch.cuda.max_memory_allocated()/2**30,'source_input':ref(Path(inputs).parent/sid/'input.json')}
   write(dest/'result.json',result);outcomes.append({'id':sid,'result':ref(dest/'result.json'),'pipeline_execution':'PASS'});print('CASE_PASS',sid,flush=True)
   del gt,pred,decoder
  except Exception as e:
   write(dest/'failure.json',{'error':repr(e),'traceback':traceback.format_exc()});outcomes.append({'id':sid,'pipeline_execution':'FAIL','reason':repr(e)});print('CASE_FAIL',sid,repr(e),flush=True)
 ok=len(outcomes)==len(ids) and all(r['pipeline_execution']=='PASS' for r in outcomes)
 write(out/'result.json',{'pipeline_execution':'PASS' if ok else 'FAIL','rows':outcomes,'registered_ids':ids,'N_registered':len(ids),'N_pass':sum(r['pipeline_execution']=='PASS' for r in outcomes)})
 assert ok
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--inputs',required=True);p.add_argument('--ids',nargs='+',required=True);p.add_argument('--output',required=True);a=p.parse_args();run(read(a.config),a.inputs,a.ids,a.output)
