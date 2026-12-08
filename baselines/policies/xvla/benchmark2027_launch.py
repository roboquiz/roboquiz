"""Reviewable native trainer command; dry run by default, no job submission."""
import argparse,json,os,sys
from pathlib import Path
from benchmark2027 import profile,DEFAULT_BASE,APPROVED_PROFILE


def resource_plan(nodes, devices, effective_batch=256):
    ids=devices.split(',')
    if nodes<1 or any(not x.isdigit() for x in ids) or len(set(ids))!=len(ids):
        raise ValueError('Expected positive NNODES and distinct numeric local GPU IDs')
    world=nodes*len(ids)
    if world not in (8,16,32):
        raise ValueError('Training supports user-authorized8 GPUs,16 GPUs,or32 only after actual16-GPUOOM')
    if effective_batch not in (128, 256) or effective_batch % world:
        raise ValueError('Effective batch must be 128 or 256 and divisible by world size')
    return {'world_size':world,'per_gpu_batch':effective_batch//world,'gradient_accumulation_steps':1,
            'effective_batch':effective_batch,'requires_prior_16gpu_oom':world==32}


def qualification_matches_resources(qualification, resources):
    return (qualification.get('world_size') == resources['world_size']
            and qualification.get('batch_per_gpu') == resources['per_gpu_batch']
            and qualification.get('effective_batch') == resources['effective_batch']
            and qualification.get('gradient_accumulation_steps') == resources['gradient_accumulation_steps'])


def main():
    p=argparse.ArgumentParser()
    p.add_argument('bench');p.add_argument('run');p.add_argument('robot');p.add_argument('action')
    p.add_argument('seed',type=int);p.add_argument('gpus')
    p.add_argument('--profile',choices=('pending','mix24_sdk2400','curated25_v4','official26'),default='pending')
    a=p.parse_args()
    if Path(a.run).name != a.run or a.run in ('.','..'):
        raise ValueError('Run identity must be a single path component')
    if (a.robot,a.action)!=('arx_x5','ee'):raise ValueError('Prepared profile requires dual ARX5 EE control')
    dry_run=os.environ.get('XVLA_DRY_RUN','1')!='0'
    nodes=int(os.environ.get('NNODES','1'))
    resources=resource_plan(nodes,a.gpus,int(os.environ.get('XVLA_EFFECTIVE_BATCH','256')))
    # The user retired curated25_v4; no replacement (including official26) is selected.
    # Historical populations remain readable for qualification/evidence reproduction.
    blockers=[] if a.profile==APPROVED_PROFILE else ['Dataset selection awaits the user; historical profiles are not approved for new training']
    if not dry_run and blockers:
        raise RuntimeError(blockers[0])
    if not dry_run and os.environ.get("XVLA_FORMAL_TRAINING_AUTHORIZED")!="1":
        raise RuntimeError("Explicit formal training authorization required")
    if not dry_run and resources["requires_prior_16gpu_oom"] and not Path(os.environ.get("XVLA_PRIOR_OOM_EVIDENCE","/nonexistent")).is_file():
        raise RuntimeError("32GPU fallback requires actual 16GPU OOM evidence")
    pop=None if a.profile=='pending' else profile(a.profile)
    base=Path(os.environ.get('XVLA_MODEL_PATH',DEFAULT_BASE))
    if not (base/'model.safetensors').is_file():raise FileNotFoundError('Confirmed pretrained Foundation weights absent: '+str(base))
    local=len(a.gpus.split(','))
    output=Path('./checkpoints/training')/a.run
    # Preserve the existing XPolicyLab X-VLA recipe, not Pi05 hyperparameters.
    command=[sys.executable,'-m','accelerate.commands.launch','--mixed_precision','bf16','--num_processes',str(nodes*local),
        '--num_machines',str(nodes),'--machine_rank',os.environ.get('NODE_RANK','0')]
    if nodes>1:
        command+=['--multi_gpu','--main_process_ip',os.environ.get('MASTER_ADDR','<MASTER_ADDR_REQUIRED>'),'--main_process_port',os.environ.get('MASTER_PORT','29500')]
    elif local>1:command+=['--multi_gpu']
    command += [str(Path(__file__).parent/'xvla/train.py'),'--models',str(base),'--train_metas_path',pop['root'] if pop else '<DATASET_PENDING>',
        '--ee20_profile',a.profile,'--domain_id','0','--learning_rate','1e-4','--learning_coef','0.1','--weight_decay','0.01',
        '--iters','100000','--freeze_steps','1000','--warmup_steps','1000','--use_lr_warmup','--batch_size',str(resources['per_gpu_batch']),
        '--output_dir',str(output),'--seed',str(a.seed),'--save_interval','5000',
        '--checkpoint_mode','full_state']
    resume_from=os.environ.get('XVLA_RESUME_FROM')
    if resume_from:
        command+=['--resume_from',resume_from]
    if not dry_run:
        receipt=Path(os.environ["XVLA_QUALIFICATION_RECEIPT"])
        qualification=json.loads(receipt.read_text())
        if qualification.get("status")!="PASS" or qualification.get("population")!=pop or qualification.get("source_identity_sha256")!=__import__("benchmark2027").sha256(os.environ["XVLA_SOURCE_IDENTITY"]):
            raise RuntimeError("Current source/population qualification receipt required")
        if not qualification_matches_resources(qualification, resources):
            raise RuntimeError('Qualification topology/batch differs from formal launch')
    print(json.dumps({'dry_run':dry_run,'population':pop if a.profile==APPROVED_PROFILE else None,'historical_reference_population':pop if a.profile!=APPROVED_PROFILE else None,'base':str(base),
        'command':command if a.profile==APPROVED_PROFILE else None,'command_template':command,'launch_blockers':blockers,
        **resources,'native_backend':'Accelerate DDP','camera_views':['head','left_wrist','right_wrist'],
        'dataset_status':'user_selected' if a.profile==APPROVED_PROFILE else 'awaiting_user_selection','formal_topology_qualified':not dry_run,
        'cosine_decay':False,'warmup_active':True,'warmup_steps':1000,'freeze_steps':1000,'weight_decay':0.01,
        'warmup_note':'1000 prompt/head adaptation updates, then 1000 joint LR warmup updates, then constant LR',
        'optimizer_resume_supported':True,'checkpoint_mode':'full_state',
        'deterministic_algorithms':True,'cudnn_benchmark':False,
        'cublas_workspace_config':':4096:8',
        'resume_from':resume_from,'checkpoint_interval':5000,'formal_training_launched':False},indent=2),flush=True)
    if not dry_run:
        os.environ["CUDA_VISIBLE_DEVICES"]=a.gpus
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=':4096:8'
        os.execv(command[0],command)
    return

if __name__=='__main__':main()
