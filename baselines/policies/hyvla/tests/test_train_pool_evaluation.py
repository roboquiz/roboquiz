"""CPU checks for train-pool diagnostics; no real-model GPU qualification."""
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

SOURCE = Path(__file__).resolve().parents[1]/'Hy-Embodied-0.5-VLA'
sys.path.insert(0,str(SOURCE))
from hy_vla.benchmark2027_evaluation import (
    train_pool_diagnostic, append_diagnostic, validate_eval_config, processor_identity,
)
from hy_vla.data.benchmark2027_ee20 import masked_flow_mean, sanitize_flow


def batch(value=2., valid_steps=1, offset=1., horizon=4):
    mask=torch.zeros(1,horizon,32,dtype=torch.bool)
    mask[:,:valid_steps,:20]=True
    action=torch.full(mask.shape,float('nan'))
    action[mask]=value
    return {'action':action,'action_mask':mask,'prediction_offset':torch.tensor(offset),
            'observation.state':torch.zeros(1,32),'task':['CPU synthetic input'],
            'ee20.reference_state':torch.linspace(.001,.059,20)[None]}


class CPUPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight=torch.nn.Parameter(torch.tensor(7.))
        self.calls=0;self.prediction_calls=0
    def forward(self,b):
        assert not self.training and not torch.is_grad_enabled()
        assert b['action_mask'].dtype==torch.bool
        assert b['ee20.reference_state'].dtype==torch.float32
        assert torch.isfinite(b['ee20.reference_state']).all()
        a,n=sanitize_flow(b['action'],torch.zeros_like(b['action']),b['action_mask'])
        self.calls+=1
        return {'loss':masked_flow_mean((a-n).float().square(),b['action_mask'])}
    def forward_evaluate(self,b):
        assert not self.training and not torch.is_grad_enabled()
        self.prediction_calls+=1
        target=b['action'][...,:20]
        return {'gt':target,'pred':target+b['prediction_offset']}


IDENTITY=dict(action_representation='relative_row_umi',normalization_sha256='a'*64,
              source_contract_sha256='b'*64,training_manifest_sha256='c'*64)


def evaluate(model, batches, step=5000, dtype=torch.float32):
    iterator=iter(batches)
    return train_pool_diagnostic(model,lambda:next(iterator),max_batches=len(batches),
            device='cpu',weight_dtype=dtype,step=step,identity=IDENTITY)


def test_valid_cell_weighting_nan_padding_no_grad_and_no_parameter_update(tmp_path):
    model=CPUPolicy().train()
    before=model.weight.detach().clone()
    first,second=batch(2,1,1),batch(8,4,3)
    result=evaluate(model,[first,second],dtype=torch.bfloat16)
    assert result['flow_loss']==pytest.approx(52)
    assert result['masked_normalized_action_l1']==pytest.approx(2.6)
    assert result['per_chunk_l1']==pytest.approx([2,3,3,3])
    assert result['per_dimension_l1']==pytest.approx([2.6]*20)
    assert result['valid_action_cells']==100 and result['examples']==2
    assert result['held_out'] is False and result['data_pool']=='training'
    assert result['model_eval'] and result['no_grad'] and result['native_full_action_sampling']
    assert result['elapsed_seconds']>0 and not result['rollout_started']
    assert result['optimizer_updates_performed']==0 and model.weight.grad is None
    assert model.training and torch.is_grad_enabled()
    torch.testing.assert_close(before,model.weight,atol=0,rtol=0)
    assert torch.isnan(first['action'][~first['action_mask']]).all()
    assert model.calls==model.prediction_calls==2
    append_diagnostic(tmp_path,result);append_diagnostic(tmp_path,result)
    records=[json.loads(line) for line in (tmp_path/'train_pool_eval.jsonl').read_text().splitlines()]
    assert len(records)==2 and all(r['held_out'] is False for r in records)


def test_empty_horizon_is_na_not_fake_zero_and_empty_pool_fails():
    result=evaluate(CPUPolicy(),[batch(2,1)])
    assert result['per_chunk_l1']==[1,None,None,None]
    model=CPUPolicy().eval()
    with pytest.raises(ValueError,match='no valid physical'):
        evaluate(model,[batch(2,0)])
    assert not model.training


def test_official_schedule_and_hard_batch_cap():
    validate_eval_config(SimpleNamespace(eval_frequency=5000,max_evaluation_steps=100))
    with pytest.raises(ValueError,match='held_out=false'):
        validate_eval_config(SimpleNamespace(eval_frequency=5000,max_evaluation_steps=100,eval_held_out=True))
    for frequency,batches in [(20000,100),(5000,101),(5000,0)]:
        with pytest.raises(ValueError):
            validate_eval_config(SimpleNamespace(eval_frequency=frequency,max_evaluation_steps=batches))
    model=CPUPolicy()
    result=evaluate(model,[batch()]*100,step=200000)
    assert model.calls==model.prediction_calls==100 and result['batches_per_rank']==100
    with pytest.raises(ValueError,match='At most 100'):
        evaluate(model,[batch()]*101)
    with pytest.raises(ValueError,match='completed 5000'):
        evaluate(model,[batch()],step=5001)


def test_invalid_mask_and_logging_labels_fail_and_restore_mode(tmp_path):
    model=CPUPolicy().train()
    b=batch();b['action_mask'][...,20]=True
    with pytest.raises(ValueError,match='inactive12'):
        evaluate(model,[b])
    assert model.training
    result=evaluate(model,[batch()]);result['held_out']=True
    with pytest.raises(ValueError,match='held_out=false'):
        append_diagnostic(tmp_path,result)
    assert not (tmp_path/'train_pool_eval.jsonl').exists()


def test_nonfinite_valid_target_rejected_and_mode_restored():
    b=batch();b['action'][0,0,0]=float('inf')
    model=CPUPolicy().train()
    with pytest.raises(ValueError,match='Nonfinite valid flow'):
        evaluate(model,[b])
    assert model.training


def test_launch_composes_official_cadence_without_new_split_requirement(monkeypatch,tmp_path):
    from hydra import compose,initialize_config_dir
    from omegaconf import OmegaConf
    policy=SOURCE.parent
    sys.path.insert(0,str(policy))
    from benchmark2027_train import native_overrides
    monkeypatch.setenv('HYVLA_DATASET_PROFILE','relative_pending')
    with initialize_config_dir(config_dir=str(SOURCE/'hy_vla/config'),version_base=None):
        cfg=compose(config_name='base',overrides=native_overrides(str(tmp_path)))
    validate_eval_config(cfg.training)
    assert cfg.training.eval_frequency==5000 and cfg.training.max_evaluation_steps==100
    assert cfg.training.eval_held_out is False and cfg.training.eval_scope=='training_pool_eval_mode_diagnostic'
    assert cfg.training.ckpt_frequency==5000 and cfg.training.max_training_steps==200000
    assert cfg.training.batch_size==8 and cfg.training.grad_accumulation_steps==1
    assert cfg.training.scheduler_warmup_steps==1000 and cfg.save_training_state
    assert not any(k.startswith('val_') or k.startswith('test_') for k in cfg.dataset)
    contract=json.loads((policy/'train_contract.relative_ee20.pending_data.json').read_text())
    assert contract['validation']['held_out'] is False
    assert contract['dataset']['train_val_test_split_required'] is False
    assert not any('held-out' in b or 'validation loader' in b for b in contract['readiness_blockers'])


def test_real_relative_processor_manifest_and_eval_inputs(tmp_path):
    # Execute real geometry/statistics/processor; NN is an explicit CPU fixture.
    from test_relative_ee20_contract import fixture as fixture_function
    from hy_vla.data.benchmark2027_relative import RelativeEE20Processor, fit_relative_stats
    f=fixture_function.__wrapped__(tmp_path)
    canonical=tmp_path/'canonical_stats.json'
    fit_relative_stats(f.samples,f.source,canonical,25,training_manifest_sha256='d'*64)
    stats=json.loads(canonical.read_text())
    assert stats['training_manifest_sha256']=='d'*64 and 'training_split_sha256' not in stats
    processor=RelativeEE20Processor(canonical,f.source)
    s,a,m=f.samples[0]
    state,action,mask=processor.encode_sample(s,a,m)
    b={'action':torch.from_numpy(action)[None],'action_mask':torch.from_numpy(mask)[None],
       'ee20.reference_state':torch.from_numpy(s)[None],'observation.state':torch.from_numpy(state)[None],
       'prediction_offset':torch.tensor(1.)}
    result=train_pool_diagnostic(CPUPolicy(),lambda:b,max_batches=1,device='cpu',weight_dtype=torch.float32,
                                step=5000,identity=processor_identity(processor))
    assert result['processor']['normalization_sha256']==processor.stats_sha
    assert result['processor']['source_contract_sha256']==processor.source_sha
    assert result['processor']['training_manifest_sha256']=='d'*64
    assert result['masked_normalized_action_l1']==pytest.approx(1.,abs=1e-6)
    # Old statistics remain reloadable, but the name never mandates a val split.
    stats['training_split_sha256']=stats.pop('training_manifest_sha256')
    legacy=tmp_path/'legacy_stats.json';legacy.write_text(json.dumps(stats))
    assert RelativeEE20Processor(legacy,f.source).training_manifest_sha=='d'*64
    stats['training_manifest_sha256']='e'*64;legacy.write_text(json.dumps(stats))
    with pytest.raises(ValueError,match='Conflicting training manifest'):
        RelativeEE20Processor(legacy,f.source)
    with pytest.raises(ValueError,match='Bind the frozen training data manifest'):
        fit_relative_stats(f.samples,f.source,tmp_path/'bad.json',25,'d'*64,training_manifest_sha256='')


def _distributed_worker(rank,store,output):
    import datetime
    import torch.distributed as dist
    dist.init_process_group('gloo',init_method='file://'+store,rank=rank,world_size=2,
                            timeout=datetime.timedelta(seconds=45))
    inputs=[batch(2,1 if rank==0 else 0,1),batch(4 if rank==0 else 6,2 if rank==0 else 3,2 if rank==0 else 4)]
    result=evaluate(CPUPolicy(),inputs)
    assert result['valid_action_cells']==120
    assert result['flow_loss']==pytest.approx(24,abs=2e-6)
    assert result['masked_normalized_action_l1']==pytest.approx(340/120)
    assert result['world_size']==2 and not result['held_out']
    bad=batch()
    if rank==1:
        bad['action'][0,0,0]=float('inf')
    model=CPUPolicy().train()
    try:
        evaluate(model,[bad])
    except ValueError as exc:
        assert 'Nonfinite valid flow' in str(exc)
        assert model.training
        result['coordinated_bad_rank_rejection']=True
    else:
        raise AssertionError('All ranks must reject one rank\'s bad valid target')
    Path(output+f'.rank{rank}.json').write_text(json.dumps(result))
    dist.destroy_process_group()


def test_two_rank_cpu_gloo_unequal_masks(tmp_path):
    # CPU processes only; no scheduler allocation or GPU qualification.
    script=Path(__file__).resolve()
    result=subprocess.run([sys.executable,str(script),'distributed',str(tmp_path/'store'),str(tmp_path/'result')],
                          capture_output=True,text=True,timeout=120)
    assert result.returncode==0,result.stdout+'\n'+result.stderr
    records=[json.loads((tmp_path/f'result.rank{r}.json').read_text()) for r in (0,1)]
    assert records[0]['flow_loss']==records[1]['flow_loss']
    assert records[0]['elapsed_seconds']==records[1]['elapsed_seconds']


if __name__=='__main__' and len(sys.argv)>1 and sys.argv[1]=='distributed':
    import torch.multiprocessing as mp
    mp.spawn(_distributed_worker,args=(sys.argv[2],sys.argv[3]),nprocs=2,join=True)
