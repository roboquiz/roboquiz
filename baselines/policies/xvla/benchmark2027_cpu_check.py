"""Bounded actual prepared-data/processor check. Explicitly CPU only."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
from benchmark2027 import profile,make_bridge,DEFAULT_BASE
from benchmark2027_data import EE20Dataset,ee20_to_robodojo,sha256,to_model_layout,rotation_layout_from_contract


def main():
    p=argparse.ArgumentParser();p.add_argument('--profiles',nargs='+',default=['curated25_v4','official26']);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    result={'execution_device':'cpu','gpu_qualification':False,'formal_training_started':False,'populations':[]}
    for name in a.profiles:
        pop=profile(name);print('population',name,flush=True)
        bridge=make_bridge(DEFAULT_BASE,pop,False)
        data=EE20Dataset(pop['root'],bridge,30)
        samples=[]
        lengths=[len(bridge.processor.tokenizer(text,add_special_tokens=True)['input_ids']) for text in data.tasks.values()]
        if name=='mix24_sdk2400':assert max(lengths)<=bridge.processor.language_max_length
        print('max_tokens',max(lengths),'capacity',bridge.processor.language_max_length,flush=True)
        # Bounded first/last windows from three separated episodes, no all-video decode.
        selected=sorted(set([0,len(data.episodes)//2,len(data.episodes)-1]+list(range(0,len(data.episodes),100))))
        for ep in selected:
            e=data.episodes[ep]
            for index in [e['dataset_from_index'],e['dataset_to_index']-1]:
                row,action,mask,lang,_=data.raw(index)
                sample=data[index]
                assert sample['action'].shape==(30,20) and sample['action_mask'].dtype==torch.bool
                assert sample['proprio'].shape==(20,) and sample['input_ids'].shape==(bridge.processor.language_max_length,)
                assert sample['image_input'].shape==(3,3,224,224) and sample['image_mask'].all()
                expected=to_model_layout(np.where(mask,bridge.normalizer.normalize(action,'action'),0))
                np.testing.assert_array_equal(sample['action'].numpy(),expected)
                np.testing.assert_array_equal(sample['action_mask'].numpy(),to_model_layout(mask))
                np.testing.assert_allclose(sample['proprio'],to_model_layout(bridge.normalizer.normalize(row['observation.state'],'observation.state')))
                assert torch.isfinite(sample['action']).all() and torch.isfinite(sample['image_input']).all()
                if index==e['dataset_to_index']-1:assert not mask[1:].any()
                samples.append({'global_index':index,'episode':ep,'valid_cells':int(mask.sum()),'language':lang,'image_shape':list(sample['image_input'].shape)})
        saved=a.out/name/'processor';saved.mkdir(parents=True,exist_ok=False);bridge.save_pretrained(saved)
        from xvla.models.processing_xvla import XVLAProcessor
        from benchmark2027_data import EE20Processor,EE20Normalizer
        contract=json.loads((saved/'ee20_contract.json').read_text())
        assert contract['rotation_contract_version']==2 and contract['model_rotation_layout']=='xvla_interleaved_columns'
        reload=EE20Processor(XVLAProcessor.from_pretrained(saved,local_files_only=True),EE20Normalizer(saved/'normalization_stats.json',pop['stats_sha256']),
                             domain_id=contract['domain_id'],model_rotation_layout=rotation_layout_from_contract(contract))
        row,act,mask,lang,ep=data.raw(0);images=data.images(0,ep)
        before=bridge.observation(images,row['observation.state'],lang)
        after=reload.observation(images,row['observation.state'],lang)
        for key in before:torch.testing.assert_close(before[key],after[key],rtol=0,atol=0)
        result['populations'].append({**pop,'status':'PASS','samples':samples,'processor_reload_exact':True,
                                     'model_rotation_layout':contract['model_rotation_layout'],
                                     'population_scope':'user-approved all-episode training population' if name=='mix24_sdk2400' else 'historical qualification fixture',
                                     'sampling_scope':'6 windows and18 referenced video frames; no exhaustive video decode'})
    (a.out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'status':'PASS','cpu_only':True,'populations':len(result['populations'])}),flush=True)

if __name__=='__main__':main()
