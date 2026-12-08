"""Resource arithmetic and retired-dataset guards; CPU only, no training launch."""
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from benchmark2027 import prepared_loader
from benchmark2027_launch import resource_plan, qualification_matches_resources


def test_primary_and_oom_fallback_preserve_global_batch():
    primary=resource_plan(2,'0,1,2,3,4,5,6,7')
    fallback=resource_plan(4,'0,1,2,3,4,5,6,7')
    assert primary['per_gpu_batch']==16 and not primary['requires_prior_16gpu_oom']
    assert fallback['per_gpu_batch']==8 and fallback['requires_prior_16gpu_oom']
    for item in (primary,fallback):
        assert item['world_size']*item['per_gpu_batch']*item['gradient_accumulation_steps']==256
    with pytest.raises(ValueError):resource_plan(1,'0,1,2,3')
    with pytest.raises(ValueError):resource_plan(2,'0,0,2,3,4,5,6,7')


def test_pending_review_does_not_select_a_historical_dataset():
    script=Path(__file__).resolve().parents[1]/'benchmark2027_launch.py'
    env={**os.environ,'XVLA_DRY_RUN':'1','NNODES':'2'}
    result=subprocess.run([sys.executable,str(script),'RoboDojo','REVIEW','arx_x5','ee','0',
                           '0,1,2,3,4,5,6,7'],env=env,text=True,capture_output=True,check=True)
    review=json.loads(result.stdout)
    assert review['population'] is None and review['historical_reference_population'] is None
    assert review['command'] is None and review['dataset_status']=='awaiting_user_selection'
    assert review['effective_batch']==256 and not review['formal_training_launched']
    assert review['warmup_active'] and review['warmup_steps']==1000 and not review['cosine_decay']
    assert '--use_lr_warmup' in review['command_template']


@pytest.mark.parametrize('name',['pending','curated25_v4','official26'])
def test_formal_launch_refused_before_reading_retired_data(name):
    script=Path(__file__).resolve().parents[1]/'benchmark2027_launch.py'
    env={**os.environ,'XVLA_DRY_RUN':'0','XVLA_FORMAL_TRAINING_AUTHORIZED':'1','NNODES':'2'}
    result=subprocess.run([sys.executable,str(script),'RoboDojo','REVIEW','arx_x5','ee','0',
                           '0,1,2,3,4,5,6,7','--profile',name],env=env,text=True,capture_output=True)
    assert result.returncode!=0 and 'Dataset selection awaits the user' in result.stderr


def test_direct_native_prepared_loader_cannot_reuse_retired_population():
    for name in ('curated25_v4','official26'):
        with pytest.raises(RuntimeError,match='awaits user selection'):
            prepared_loader(SimpleNamespace(ee20_profile=name,qualification=False),None,None)


def test_approved_sdk_population_dryrun():
    script=Path(__file__).resolve().parents[1]/'benchmark2027_launch.py'
    result=subprocess.run([sys.executable,str(script),'RoboDojo','REVIEW','arx_x5','ee','0',
        '0,1,2,3,4,5,6,7','--profile','mix24_sdk2400'],
        env={**os.environ,'XVLA_DRY_RUN':'1','NNODES':'2'},text=True,capture_output=True,check=True)
    review=json.loads(result.stdout)
    assert review['population']['episodes']==2400 and review['population']['frames']==1437987
    assert review['command'] and review['historical_reference_population'] is None
    assert review['checkpoint_interval']==5000 and review['weight_decay']==.01

def test_module_launcher_needs_no_borrowed_console_script():
    result=subprocess.run([sys.executable,'-m','accelerate.commands.launch','--help'],
                          text=True,capture_output=True,check=True)
    assert '--num_processes' in result.stdout
    script=Path(__file__).resolve().parents[1]/'benchmark2027_launch.py'
    review=subprocess.run([sys.executable,str(script),'RoboDojo','REVIEW','arx_x5','ee','0',
        '0,1,2,3,4,5,6,7','--profile','mix24_sdk2400'],
        env={**os.environ,'XVLA_DRY_RUN':'1','NNODES':'2'},text=True,capture_output=True,check=True)
    command=json.loads(review.stdout)['command']
    assert command[:3]==[sys.executable,'-m','accelerate.commands.launch']

def test_user_authorized_single_node8_preserves_global256():
    plan=resource_plan(1,'0,1,2,3,4,5,6,7')
    assert plan['world_size']==8 and plan['per_gpu_batch']==32
    assert plan['gradient_accumulation_steps']==1 and plan['effective_batch']==256

def test_user_authorized_single_node8_global128():
    plan=resource_plan(1,'0,1,2,3,4,5,6,7',128)
    assert plan['world_size']==8 and plan['per_gpu_batch']==16
    assert plan['gradient_accumulation_steps']==1 and plan['effective_batch']==128
    with pytest.raises(ValueError):resource_plan(1,'0,1,2,3,4,5,6,7',129)


def test_global128_qualification_matches_native_launcher_fields():
    resources=resource_plan(1,'0,1,2,3,4,5,6,7',128)
    receipt={'world_size':8,'batch_per_gpu':16,'effective_batch':128,'gradient_accumulation_steps':1}
    assert qualification_matches_resources(receipt,resources)
    assert not qualification_matches_resources({**receipt,'effective_batch':256},resources)
    assert not qualification_matches_resources({**receipt,'batch_per_gpu':8},resources)


def test_16gpu_receipt_cannot_admit_8gpu_launch(tmp_path):
    import hashlib
    from benchmark2027 import profile
    identity=tmp_path/'source.json';identity.write_text('{}')
    receipt=tmp_path/'qualification.json'
    receipt.write_text(json.dumps({'status':'PASS','population':profile('mix24_sdk2400'),
        'source_identity_sha256':hashlib.sha256(identity.read_bytes()).hexdigest(),
        'world_size':16,'batch_per_gpu':16}))
    script=Path(__file__).resolve().parents[1]/'benchmark2027_launch.py'
    env={**os.environ,'XVLA_DRY_RUN':'0','XVLA_FORMAL_TRAINING_AUTHORIZED':'1','NNODES':'1',
         'XVLA_SOURCE_IDENTITY':str(identity),'XVLA_QUALIFICATION_RECEIPT':str(receipt)}
    result=subprocess.run([sys.executable,str(script),'RoboDojo','REVIEW','arx_x5','ee','0',
        '0,1,2,3,4,5,6,7','--profile','mix24_sdk2400'],env=env,text=True,capture_output=True)
    assert result.returncode!=0 and 'topology/batch differs' in result.stderr
