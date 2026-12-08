"""Small real Accelerate CPU updates verify unequal-mask GA, counts and LR."""
import itertools
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from accelerate import Accelerator
from accelerate.utils import GradientAccumulationPlugin
from omegaconf import OmegaConf

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Hy-Embodied-0.5-VLA'))
from hy_vla.benchmark2027_updates import train_ee20_updates, expected_update_lr
from hy_vla.data.benchmark2027_ee20 import masked_flow_mean


class Policy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight=torch.nn.Parameter(torch.tensor(.3))

    def forward(self,b):
        errors=(self.weight-b['action']).square()
        return {'loss':masked_flow_mean(errors,b['action_mask'],
                    b.get('_ee20_update_valid_count'),b.get('_ee20_accumulation_steps',1))}


@pytest.mark.parametrize('ga',[1,2,4])
def test_real_accelerate_updates_match_full_valid_cell_objective(tmp_path,ga):
    torch.set_num_threads(1)
    accelerator=Accelerator(cpu=True,gradient_accumulation_plugin=GradientAccumulationPlugin(
                    num_steps=ga,sync_with_dataloader=False))
    cfg=OmegaConf.create(dict(benchmark2027_qualification=True,benchmark2027_performance_probe=True,
       ckpt_save_dir=str(tmp_path),debug=True,model=dict(vla_model_path='CPU synthetic'),
       dataset=dict(video_decode_mode='stock'),dataloader=dict(num_workers=0),
       training=dict(batch_size=1,grad_accumulation_steps=ga,max_training_steps=4,
       train_frequency=1,max_grad_norm=1.,optimizer_lr=.1,scheduler_warmup_steps=2,
       scheduler_decay_steps=150000,scheduler_decay_lr=.01,eval_frequency=5000,ckpt_frequency=5000)))
    rows=[]
    for i in range(4*ga):
        mask=torch.zeros(1,4,32,dtype=torch.bool)
        # Unequal masks include an all-invalid microbatch (GA>1); averaging
        # independent microbatch means would produce a different update.
        valid=(i%ga)+1 if ga==1 else i%ga
        mask[:,:valid,:20]=True
        action=torch.full(mask.shape,float(i+2)/100)
        rows.append(dict(action=action,action_mask=mask,task=['CPU check']))
    policy=Policy();reference=Policy()
    opt=torch.optim.SGD(policy.parameters(),lr=.1)
    schedule=lambda step:expected_update_lr(cfg.training,step)/.1
    sch=torch.optim.lr_scheduler.LambdaLR(opt,schedule)
    ropt=torch.optim.SGD(reference.parameters(),lr=.1)
    rsch=torch.optim.lr_scheduler.LambdaLR(ropt,schedule)
    for update in range(4):
        group=rows[update*ga:(update+1)*ga]
        count=sum(b['action_mask'].sum() for b in group)
        loss=sum(torch.where(b['action_mask'],(reference.weight-b['action']).square(),0).sum()
                 for b in group)/count.clamp_min(1)
        loss.backward();torch.nn.utils.clip_grad_norm_(reference.parameters(),1.)
        ropt.step();rsch.step();ropt.zero_grad()
    policy,opt,sch=accelerator.prepare(policy,opt,sch)
    train_ee20_updates(cfg,accelerator,policy,opt,sch,None,iter(rows),None,torch.float32,1,1)
    torch.testing.assert_close(accelerator.unwrap_model(policy).weight,reference.weight,rtol=0,atol=1e-7)
    records=[json.loads(line) for line in (tmp_path/'progress.jsonl').read_text().splitlines()]
    assert [r['optimizer_updates'] for r in records]==[1,2,3,4]
    assert records[-1]['microsteps']==4*ga
    assert records[-1]['lr']==pytest.approx(expected_update_lr(cfg.training,4))
    assert not (tmp_path/'checkpoints').exists()
    assert not list(tmp_path.rglob('*optimizer*'))


def test_accumulation_cannot_silently_average_microbatch_means():
    with pytest.raises(ValueError,match='full-update'):
        masked_flow_mean(torch.ones(1),torch.ones(1,dtype=torch.bool),accumulation_steps=2)
    cfg=SimpleNamespace(optimizer_lr=5e-5,scheduler_warmup_steps=1000,
                        scheduler_decay_steps=150000,scheduler_decay_lr=5e-6)
    assert expected_update_lr(cfg,1000)==5e-5
    assert expected_update_lr(cfg,151000)==5e-6
