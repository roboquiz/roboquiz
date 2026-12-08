"""Review-only default launcher for the native G05 Hydra trainer."""
from __future__ import annotations
import json
import os
import sys
from pathlib import Path
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from benchmark2027_data import DATASET, STATS_SHA, sha256

HERE=Path(__file__).resolve().parent
UPSTREAM=HERE/'G05'
BASE=Path('./runs')


def compose_config(overrides=(), profile=None):
    from g05.utils.config.config_resolvers import register_default_resolvers
    register_default_resolvers()
    os.environ.setdefault('G05_OUTPUT_DIR','./checkpoints/training')
    os.environ.setdefault('G05_PRETRAINED_CKPT',str(BASE/'checkpoints/model_state_dict.pt'))
    os.environ.setdefault('G05_HF_PROCESSOR_PATH',str(BASE/'hf_processor'))
    os.environ.setdefault('G05_ACTION_TOKENIZER_CKPT',str(BASE/'action_tokenizer_hf/model.safetensors'))
    os.chdir(UPSTREAM)
    with initialize_config_dir(version_base='1.3',config_dir=str(UPSTREAM/'configs')):
        selected_profile=profile or os.environ.get('G05_TASK_PROFILE','benchmark2027_joint14_mix24_fm_only_100k_single8')
        cfg=compose(config_name='train',overrides=[f'task={selected_profile}',*overrides],return_hydra_config=True)
    # Runtime output dir is a Hydra runtime resolver; resolve the rest without
    # pretending that metadata inspection is a started Hydra/GPU run.
    cfg.output_dir=str(Path(os.environ['G05_OUTPUT_DIR'])/os.environ.get('EXP_NAME','REVIEW_ONLY'))
    from hydra.core.hydra_config import HydraConfig
    cfg.hydra.runtime.output_dir=cfg.output_dir
    HydraConfig.instance().set_config(cfg)
    OmegaConf.set_struct(cfg,False)
    del cfg['hydra']
    OmegaConf.resolve(cfg)
    return cfg



def validate_training_draft(cfg, formal=False, require_assets=True):
    """Review a recipe without assigning data or invoking the trainer."""
    c=cfg.benchmark2027_training_draft
    m=cfg.model.model_arch
    joint = bool(cfg.get("benchmark2027_joint14", False))
    assert joint != bool(cfg.get("benchmark2027_ee20", False))
    requested = os.environ.get("G05_ACTION_REPRESENTATION")
    if requested:
        assert requested == ("joint14_absolute" if joint else "ee20_absolute_rot6d"), "Launcher/profile action mismatch"
    if joint:
        from benchmark2027_joint14 import STATS_PATH, STATS_SHA as JOINT_STATS_SHA, ACTIVE_INTERNAL_DIMS
        assert cfg.data._target_ == "benchmark2027_joint14.Joint14Dataset"
        assert cfg.model.processor._target_ == "benchmark2027_joint14.Joint14Processor"
        assert c.action_representation == "joint14_absolute" and c.physical_action_dim == 14
        assert list(c.active_internal_dims) == list(ACTIVE_INTERNAL_DIMS)
        assert cfg.model.processor.stats_path == STATS_PATH
        assert cfg.model.processor.stats_sha256 == c.normalization_sha256 == JOINT_STATS_SHA
        assert sha256(STATS_PATH) == JOINT_STATS_SHA
        assert not c.dataset_assignment_required
    if cfg.resume_ckpt is not None:
        assert c.formal_training_authorized
        from benchmark2027_resume import validate_resume_bundle
        weights, _ = validate_resume_bundle(cfg.resume_ckpt, cfg)
        cfg.resume_ckpt = str(weights)
    assert cfg.checkpointing_steps==5000 and cfg.model.max_steps==100000
    assert cfg.model.max_epochs is None
    assert cfg.logger.type=='none' and cfg.logger.log_steps==10
    assert cfg.eval_steps==500 and cfg.batch_size_val==16
    assert c.training_diagnostics.enabled
    assert c.training_diagnostics.output=='local_jsonl'
    assert c.training_diagnostics.mask_time_and_dimensions
    assert c.training_diagnostics.preserve_training_rng
    assert cfg.model.warmup_steps==5000 and cfg.model.warmup_ratio is None
    assert cfg.data.val_set_proportion==0.
    assert c.training_population_policy=='all_episodes_in_assigned_training_dataset'
    assert not c.validation_holdout_enabled
    assert c.evaluation_scope=='training_population_diagnostic'
    assert c.normalization_population=='assigned_training_dataset_only'
    assert not c.test_dataset_used_for_training and not c.test_dataset_used_for_normalization
    assert not c.test_based_checkpoint_selection
    assert c.main_checkpoint_step==100000 and c.checkpoint_selection_rule=='predeclared_final_step'
    world = int(c.expected_world_size)
    assert world in (8,16)
    if world == 8:
        assert c.global_batch == 128 and c.max_grad_accumulation_steps == 2
        assert c.inference_backend in ('pinned_fla','torch_reference')
        assert 1 <= cfg.model.grad_accumulation_steps <= 2
    else:
        assert c.global_batch == 256
    assert world*cfg.model.batch_size*cfg.model.grad_accumulation_steps == c.global_batch
    assert m.action_dim==27 and m.proprio_dim==27
    assert not m.discrete_action and m.continuous_action
    assert m.ar.ce_weight==0. and m.fm.fm_weight==1.
    # This controls FM gradients through VLM KV, independently of AR loss.
    assert m.fm.joint_training and m.fm.strict_valid_action
    assert m.fm.padding_action_weight==0 and m.fm.zero_pad_action_target
    assert not cfg.model.processor.discrete_action and not cfg.model.use_ema
    assert cfg.model.processor.action_state_transforms is None
    assert m.vla_training_strategy=='vla-full-train'
    assert c.optimizer_resume_supported and not c.model_only_inference_checkpoint
    assert c.checkpoint_format=='native_training'
    assert not c.exact_distributed_resume_qualified
    assert c.dataset_audit_required
    assert not c.formal_training_started  # Runtime status is evidence, not a pre-set config claim.
    bound = bool(c.formal_training_authorized)
    if joint:
        from benchmark2027_data import MIX24_DATASET
        assert cfg.data.root == MIX24_DATASET
    elif bound:
        from benchmark2027_data import MIX24_DATASET, MIX24_STATS_SHA
        assert cfg.data.root == MIX24_DATASET and not c.dataset_assignment_required
        assert cfg.model.processor.stats_sha256 == c.normalization_sha256 == MIX24_STATS_SHA
        assert cfg.model.processor.stats_path == str(Path(MIX24_DATASET)/'meta/consumption_stats_ee20_affine.v1.json')
        assert sha256(cfg.model.processor.stats_path) == MIX24_STATS_SHA
    else:
        assert c.dataset_assignment_required
    if require_assets:
        for asset in (cfg.model.pretrained_ckpt,m.hf_processor_path,cfg.model.tokenizer.vq_config.ckpt_dir):
            if not Path(asset).exists():
                raise FileNotFoundError(f'Missing original G05 training base asset: {asset}')
    dataset=None if OmegaConf.is_missing(cfg.data,'root') else cfg.data.root
    stats=None if OmegaConf.is_missing(cfg.model.processor,'stats_path') else cfg.model.processor.stats_path
    validation=None if OmegaConf.is_missing(cfg.data,'val_set_proportion') else cfg.data.val_set_proportion
    if formal:
        if not bound or os.environ.get('G05_RUN_MODE') != 'formal':
            raise ValueError('Formal launch needs user-authorized bound population and G05_RUN_MODE=formal')
        for key, kind in [('G05_CPU_GATE','cpu'),('G05_GPU_GATE','gpu')]:
            gate = json.loads(Path(os.environ[key]).read_text())
            if gate['status'] != 'PASS' or gate['dataset'] != dataset or gate['normalization_sha256'] != c.normalization_sha256:
                raise ValueError(f'{kind} population qualification gate mismatch')
            if joint and gate.get('action_representation') != 'joint14_absolute':
                raise ValueError(f'{kind} gate is not a joint14 qualification')
            if kind == 'gpu':
                assert gate['per_gpu_batch'] == cfg.model.batch_size
                assert gate['gradient_accumulation'] == cfg.model.grad_accumulation_steps
                assert gate['world_size'] == world
                if world == 16:
                    assert gate['rdma_verified']
                else:
                    assert gate['single_node_verified'] and gate['nodes'] == 1
                    assert gate['inference_backend'] == c.inference_backend
        assert int(os.environ.get('WORLD_SIZE','0')) == world
        assert cfg.model.pretrained_ckpt == str(BASE/'checkpoints/model_state_dict.pt')
    return dict(trainer='G05/scripts/finetune.py',status=c.status,
        dataset=dataset,normalization_stats=stats,normalization_sha256=c.normalization_sha256,
        val_set_proportion=validation,validation_holdout_enabled=False,
        training_diagnostics=OmegaConf.to_container(c.training_diagnostics,resolve=True),
        training_population_policy=c.training_population_policy,evaluation_scope=c.evaluation_scope,
        normalization_population=c.normalization_population,
        test_dataset_used_for_training=False,test_dataset_used_for_normalization=False,
        test_based_checkpoint_selection=False,main_checkpoint_step=c.main_checkpoint_step,
        checkpoint_selection_rule=c.checkpoint_selection_rule,
        warmup_steps=cfg.model.warmup_steps,warmup_ratio=cfg.model.warmup_ratio,
        effective_warmup_steps=cfg.model.warmup_steps,strict_base=str(cfg.model.pretrained_ckpt),
        action_dim=14 if joint else 20,internal_dim=27,
        action_representation="joint14_absolute" if joint else "ee20_absolute_rot6d",
        horizon=cfg.data.action_size,obs_steps=cfg.data.obs_size,
        mode='FM-only',fm_gradients_to_vlm=True,ar_ce_weight=m.ar.ce_weight,
        world_size=world,per_gpu_batch=cfg.model.batch_size,
        gradient_accumulation=cfg.model.grad_accumulation_steps,global_batch=int(c.global_batch),
        oom_candidates=[list(pair) for pair in c.batch_candidates],
        max_steps=100000,checkpointing_steps=5000,planned_checkpoints=20,
        optimizer_resume_supported=True,model_only_inference_checkpoint=False,
        checkpoint_format='native_training',exact_distributed_resume_qualified=False,
        training_started=False,gpu_qualification_started=False,
        new_dataset_qualified=False,formal_launch_blocked=not bound)


def validate_contract(cfg, formal=False, require_assets=True):
    if cfg.get('benchmark2027_training_draft'):
        return validate_training_draft(cfg,formal=formal,require_assets=require_assets)
    if formal:
        raise ValueError('Curated25 v4 is historical qualification only; use the pending-data draft.')
    assert cfg.benchmark2027_ee20 and cfg.resume_ckpt is None
    assert cfg.checkpointing_steps==5000
    assert cfg.data.root==DATASET and sha256(Path(cfg.data.root)/'meta/stats.json')==STATS_SHA
    assert cfg.data.action_size==32 and cfg.data.obs_size==1
    m=cfg.model.model_arch
    assert m.action_dim==27 and m.proprio_dim==27
    assert m.continuous_action and m.fm.strict_valid_action
    if m.discrete_action:
        assert m.ar.strict_valid_action and m.fm.joint_training and m.ar.ce_weight==1.
    else:
        assert m.fm.joint_training and m.ar.ce_weight==0.
    assert m.fm.padding_action_weight==0 and m.fm.zero_pad_action_target
    assert not cfg.model.use_ema and cfg.model.processor.action_state_transforms is None
    assert cfg.model.processor.stats_path==str(Path(DATASET)/'meta/stats.json')
    if require_assets:
        for p in (cfg.model.pretrained_ckpt,m.hf_processor_path,cfg.model.tokenizer.vq_config.ckpt_dir):
            if not Path(p).exists():
                raise FileNotFoundError(f'Missing original G05 training base asset: {p}')
    if formal:
        if os.environ.get('G05_RUN_MODE')!='formal':
            raise ValueError('Formal training is opt-in; G05_RUN_MODE=formal required')
        if not cfg.model.max_steps or cfg.model.max_steps%5000 or cfg.model.max_epochs:
            raise ValueError('A separately approved max_steps multiple of5000 is required')
        if Path(cfg.output_dir).exists():
            raise FileExistsError('Fresh run required; no optimizer resume or overwrite')
    return dict(trainer='G05/scripts/finetune.py',model=m._target_,dataset=cfg.data.root,
        normalization_sha256=STATS_SHA,strict_base=str(cfg.model.pretrained_ckpt),
        action_dim=20,internal_dim=27,horizon=32,obs_steps=1,mode='AR+FM' if m.discrete_action else 'FM-only',
        learning_rate=cfg.model.learning_rate,warmup=cfg.model.warmup_steps,
        constant_end_ratio=cfg.model.constant_end_ratio,lr_min_ratio=cfg.model.lr_min_ratio,
        weight_decay=cfg.model.weight_decay,betas=list(cfg.model.betas),
        per_gpu_batch=cfg.model.batch_size,gradient_accumulation=cfg.model.grad_accumulation_steps,
        max_steps=cfg.model.max_steps,checkpointing_steps=cfg.checkpointing_steps,
        optimizer_resume_supported=False,model_only_inference_checkpoint=True,
        training_started=False)


def main():
    overrides=sys.argv[1:]
    cfg=compose_config(overrides)
    info=validate_contract(cfg,formal=False)
    print(json.dumps(info,indent=2))
    if os.environ.get('G05_RUN_MODE','review')!='formal':
        return
    validate_contract(cfg,formal=True)
    # Exactly the official loop and official optimizer/scheduler remain in use.
    from scripts.finetune import finetune
    finetune(cfg)

if __name__=='__main__':
    main()
