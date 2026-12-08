"""Verify actual replay artifacts: only future RGB tiles may differ."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image
from .config import RUN
from .openai_transport import save
from pyrualean.hosts import robodojo_kinematics as kin


def read(p):return json.loads(p.read_text())


def structure(x):
    if isinstance(x,dict):
        if x.get('type')=='image_ref':return dict(type='image_ref',detail=x.get('detail'))
        return {k:structure(v) for k,v in x.items()}
    return [structure(v) for v in x] if isinstance(x,list) else x


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--episode',required=True);args=parser.parse_args()
    root=RUN/'openai_episode_interventions'/args.episode;source=read(root/'source.json')
    actual=read(RUN/'episodes'/args.episode/'requests'/f'request_{source["request_id"]:05d}.json')
    bundle=read(Path(source['decision'])/'bundle.json');review=bundle['image_hashes'];rows=[]
    for mode in ('proper','proper_repeat','current_pixels','cyclic_misbound'):
        files=[p for p in (root/mode/'requests').glob('request_*.json') if read(p).get('kind')=='generation']
        if len(files)!=1:raise ValueError('Require exactly one preserved generation per intervention')
        request=read(files[0]);identical_nonimage=structure(actual['request'])==structure(request['request'])
        if len(actual['images'])!=len(request['images']):raise ValueError('Image count changed')
        reviews=[];outside_review_unchanged=True
        for a,b in zip(actual['images'],request['images']):
            if a['sha256'] not in review:
                outside_review_unchanged &= a['sha256']==b['sha256'];continue
            j=review.index(a['sha256'])%3;x=np.asarray(Image.open(a['path']).convert('RGB'));y=np.asarray(Image.open(b['path']).convert('RGB'))
            if x.shape!=y.shape:raise ValueError('Panel dimensions changed')
            allowed=np.zeros(x.shape[:2],bool)
            height=128 if j==1 else 256;stride=156 if j==1 else 284
            for i in (1,2,3):
                cx=(i%2)*320;cy=(i//2)*stride+26;allowed[cy:cy+height,cx:cx+320]=True
            changed=np.any(x!=y,axis=2)
            reviews.append(dict(shape=list(x.shape),first_rgb_tile_unchanged=bool(np.array_equal(x[26:26+height,:320],y[26:26+height,:320])),
                changed_pixels=int(changed.sum()),changed_outside_future_rgb=int(changed[~allowed].sum())))
        valid=identical_nonimage and outside_review_unchanged and len(reviews)==9 and all(x['first_rgb_tile_unchanged'] and x['changed_outside_future_rgb']==0 for x in reviews)
        if mode.startswith('proper'):valid &= request['request_sha256']==actual['request_sha256']
        rows.append(dict(mode=mode,pass_all=bool(valid),identical_text_tools_labels_processing_encrypted_reasoning=identical_nonimage,
            other_real_images_byte_identical=bool(outside_review_unchanged),panels=reviews,request_file=str(files[0])))
    decision=Path(source['decision']);selection=source['actual']
    trace=[json.loads(x) for x in (decision/'execution.jsonl').read_text().splitlines()]
    observed=[x for x in trace if x.get('post_observation_available')]
    if [x['action_index'] for x in observed]!=list(range(len(observed))):raise ValueError('Noncontiguous actual prefix')
    n=len(observed);outcomes=read(root/'result.json');magnitudes={}
    with np.load(decision/('plan_'+str(bundle['mapping'][selection['candidate_id']]))/'actions.npz') as a:actual=a['joint14'].copy()
    for mode,result in outcomes['variants'].items():
        if not result.get('assessment'):continue
        choice=result['assessment']['candidate_id']
        with np.load(decision/('plan_'+str(bundle['mapping'][choice]))/'actions.npz') as a:other=a['joint14'].copy()
        distances={}
        for arm,off in (('left',0),('right',7)):
            distances[arm]=max((float(np.linalg.norm(kin.tcp(kin.fk(arm,x[off:off+6]))-kin.tcp(kin.fk(arm,y[off:off+6])))) for x,y in zip(actual[:n],other[:n])),default=0.)
        magnitudes[mode]=dict(candidate_id=choice,actual_observed_prefix_controls=n,max_fk_tcp_target_difference_m=distances,
            max_joint_target_difference_rad=float(np.abs(actual[:n]-other[:n])[:,[0,1,2,3,4,5,7,8,9,10,11,12]].max()) if n else None,
            counterfactual_executed=False)
    report=dict(status='PASS' if all(x['pass_all'] for x in rows) else 'FAIL',source_request_id=source['request_id'],variants=rows,control_target_divergence=magnitudes,
        scope='Artifact verification only; no API call or physical execution. Labels and timestamps outside future RGB regions remain identical.')
    save(root/'integrity.json',report);print(json.dumps(dict(status=report['status'],episode=args.episode)))
    if report['status']!='PASS':raise ValueError('Actual pixel-intervention integrity failed')


if __name__=='__main__':main()
