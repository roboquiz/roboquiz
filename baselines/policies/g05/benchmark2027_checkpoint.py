"""Strict G05 loading and atomic model-only/native-training checkpoint bundles."""
from __future__ import annotations
import json
import os
import shutil
import subprocess
import tarfile
from pathlib import Path
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from safetensors.torch import load_file, save_file
from safetensors import safe_open
from benchmark2027_data import sha256, STATS_SHA


def declared_aliases(model):
    seen, aliases = {}, {}
    state_keys=set(model.state_dict())
    entries=list(model.named_parameters(remove_duplicate=False))+list(model.named_buffers(remove_duplicate=False))
    for key,value in entries:
        if key not in state_keys:
            continue
        if id(value) in seen:
            aliases[key]=seen[id(value)]
        else:
            seen[id(value)]=key
    return aliases


def export_weights(model, path):
    aliases=declared_aliases(model)
    state={k:v.detach().cpu().contiguous().clone() for k,v in model.state_dict().items() if k not in aliases}
    save_file(state,str(path),metadata={'format':'pt','baseline':'G05','declared_aliases':json.dumps(aliases,sort_keys=True)})
    return aliases


def read_weights(model, path):
    state=load_file(str(path),device='cpu')
    with safe_open(str(path),framework='pt') as f:
        aliases=json.loads((f.metadata() or {}).get('declared_aliases','{}'))
    declared=declared_aliases(model)
    for alias,canonical in aliases.items():
        if declared.get(alias)!=canonical or canonical not in state:
            raise ValueError(f'Unrecognized parameter alias: {alias}->{canonical}')
        state[alias]=state[canonical]
    return state


def strict_load(arch, path, device='cpu', return_full_checkpoint=False, **unused):
    model = instantiate(arch)
    path = Path(path)
    resume_payload = {}
    if path.suffix == '.safetensors':
        state = read_weights(model,path)
    else:
        payload = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
        state = payload['model_state_dict'] if 'model_state_dict' in payload else payload
        if 'optimizer_state_dict' in payload:
            resume_payload = payload
    expected = model.state_dict()
    missing, extra = sorted(set(expected)-set(state)), sorted(set(state)-set(expected))
    mismatch = [k for k in set(expected)&set(state) if expected[k].shape != state[k].shape]
    if missing or extra or mismatch:
        raise ValueError(f'Strict base mismatch: missing={missing}, extra={extra}, shapes={mismatch}')
    model.load_state_dict(state, strict=True)
    actual=model.state_dict()
    for key in state:
        if not torch.equal(actual[key].cpu(), state[key].to(actual[key].dtype)):
            raise ValueError(f'Actual loaded tensor differs: {key}')
    model.initialization_audit = dict(strict=True, path=str(path), sha256=sha256(path),
        tensors=len(state), missing=[], unexpected=[], shape_mismatch=[], payload_equal=True,
        parameter_count=sum(p.numel() for p in model.parameters()), training_started=False,
        action_tokenizer=getattr(getattr(getattr(model,'action_tokenizer',None),
                                        'action_tokenizer',None),"checkpoint_load_audit",None))
    if resume_payload.get('checkpoint_format') == 'native_training_v1':
        # Training reload uses strict_load directly, not load_bundle. Check the
        # hash already computed above against the owning manifest as well.
        bundle = next((p for p in list(path.absolute().parents)[:3]
                       if (p/'checkpoint_manifest.json').is_file()), None)
        if bundle is None:
            raise ValueError('Native training payload requires its complete bundle')
        manifest = json.loads((bundle/'checkpoint_manifest.json').read_text())
        weight_name = manifest['weights_file']
        if ((bundle/weight_name).resolve() != path.resolve() or
                model.initialization_audit['sha256'] != manifest['files'][weight_name]['sha256']):
            raise IOError('Native training payload SHA256 differs from its manifest')
    del expected, state, actual
    model = model.to(device)
    # Native trainer moves this non-Module tokenizer explicitly after model.to.
    # Keep qualification, bundle reload and deployment on that same device path.
    if hasattr(model, 'action_tokenizer'):
        model.action_tokenizer.to(device)
    return (model, resume_payload) if return_full_checkpoint else model


def bundle_action_contract(cfg, stats_sha):
    """Persist the representation; a joint checkpoint must never advertise EE20."""
    if cfg.get('benchmark2027_joint14', False):
        from benchmark2027_joint14 import action_contract
        return 'joint14_contract.json', action_contract(stats_sha)
    from benchmark2027_data import population_contract
    return 'ee20_contract.json', dict(
        action='EE20 absolute column-major rot6D', physical_dim=20, internal_dim=27,
        chunk_size=int(cfg.data.action_size), fps=25, relative_actions=False,
        validity=' AND '.join(population_contract(cfg.data.root)['valid_columns']) +
                 ' AND NOT source.terminal_padding AND episode_boundary',
        normalization_sha256=stats_sha, rot6d_identity=True, normalization_clip=False,
        state_gripper='past command normalized01', image_color='RGB',
        bridge='rot6D -> Gram-Schmidt -> matrix -> wxyz quaternion')


def _git(root, *args):
    return subprocess.check_output(['git','-C',str(root),*args],text=True).strip()


def save_model_only(output_dir, *, model, step, cfg, **unused):
    """Historical inference-only qualification format."""
    return _save_bundle(output_dir, model=model, step=step, cfg=cfg)


def save_training_bundle(output_dir, *, model, step, cfg, optimizer, scheduler,
                         epoch, batch_idx, action_batch_idx, rank_states, **unused):
    """Next-run format: native model/optimizer/scheduler plus reusable sidecars."""
    return _save_bundle(output_dir, model=model, step=step, cfg=cfg, training=dict(
        optimizer=optimizer, scheduler=scheduler, epoch=epoch, batch_idx=batch_idx,
        action_batch_idx=action_batch_idx, rank_states=rank_states))


def _save_bundle(output_dir, *, model, step, cfg, training=None):
    """Native DDP keeps full replicas; rank0 writes, trainer barriers all ranks.

    Full mode calls the official native writer once; no DCP/ZeRO or per-rank copies.
    Never overwrite complete or failed attempts. Hash every emitted artifact.
    """
    output = Path(output_dir) / 'checkpoints' / f'{step:06d}'
    partial = output.with_name(output.name+'.partial')
    if output.exists() or partial.exists():
        raise FileExistsError(f'Checkpoint identity already exists: {output}')
    partial.mkdir(parents=True)
    if training is None:
        export_weights(model,partial/'model.safetensors')
        weights_file = 'model.safetensors'
    else:
        from benchmark2027_resume import save_native_payload
        weights_path = save_native_payload(
            partial/'training_state', model=model, step=step, **training)
        weights_file = str(weights_path.relative_to(partial))
    from g05.utils.checkpoint.ckpt_utils import copy_hf_processor_files
    copy_hf_processor_files(cfg.model.model_arch.hf_processor_path, partial/'hf_processor')
    # Persist the actual runtime tokenizer, including native action/control tokens.
    tokenizer = model.processor.tokenizer
    # Native construction derives the action-token offset from the original HF
    # vocabulary length. Keep that base tokenizer unchanged, and persist the
    # runtime-expanded tokenizer separately for exact identity verification.
    runtime_tokenizer = partial/'runtime_tokenizer'
    runtime_tokenizer.mkdir()
    tokenizer._tokenizer.save(str(runtime_tokenizer/'tokenizer.json'))
    action_src = Path(cfg.model.tokenizer.vq_config.ckpt_dir)
    action_dir = partial/'action_tokenizer'
    action_dir.mkdir()
    if action_src.is_file():
        shutil.copy2(action_src, action_dir/action_src.name)
        for name in ('config.json','tokenizer_config.json'):
            if (action_src.parent/name).exists():
                shutil.copy2(action_src.parent/name, action_dir/name)
    else:
        raise FileNotFoundError(action_src)
    stats_src = Path(cfg.model.processor.stats_path)
    stats_sha = cfg.model.processor.get("stats_sha256", STATS_SHA)
    if sha256(stats_src) != stats_sha:
        raise ValueError('Population normalization changed')
    shutil.copy2(stats_src, partial/'normalization_stats.json')
    OmegaConf.save(cfg, partial/'train_config.yaml', resolve=True)
    OmegaConf.save(cfg.model.model_arch, partial/'config.yaml', resolve=True)
    OmegaConf.save(cfg.model.processor, partial/'processor.yaml', resolve=True)
    here = Path(__file__).resolve().parent
    xp = here.parents[1]
    identity_path=os.environ.get('G05_SOURCE_IDENTITY')
    if identity_path:
        identity=json.loads(Path(identity_path).read_text())
        for name,item in identity['baseline_files'].items():
            if sha256(here/name)!=item['sha256']:
                raise ValueError(f'Frozen source changed: {name}')
        shutil.copy2(identity_path,partial/'source_identity.json')
    else:
        identity=dict(xpolicylab_commit=_git(xp,'rev-parse','HEAD'),
                      robodojo_commit=_git(xp.parent,'rev-parse','HEAD'),
                      parent_gitlink=_git(xp.parent,'ls-files','--stage','XPolicyLab'))
    provenance = dict(xpolicylab_commit=identity['xpolicylab_commit'],
        robodojo_commit=identity['robodojo_commit'],parent_gitlink=identity['parent_gitlink'],
        dataset=str(cfg.data.root), normalization_sha256=stats_sha,
        base=str(cfg.model.pretrained_ckpt), base_sha256=sha256(cfg.model.pretrained_ckpt),
        initialization=getattr(model,'initialization_audit',None),
        environment=dict(python=__import__('sys').executable,torch=torch.__version__,cuda=torch.version.cuda),
        step=int(step), formal_training_started=os.environ.get('G05_RUN_MODE')=='formal',
        optimizer_updates_completed=int(step),model_only_inference_checkpoint=training is None,
        optimizer_resume_supported=training is not None,
        exact_distributed_resume_qualified=False, weights_file=weights_file)
    (partial/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    contract_file, contract = bundle_action_contract(cfg, stats_sha)
    (partial/contract_file).write_text(json.dumps(contract, indent=2)+'\n')
    with tarfile.open(partial/'source_snapshot.tar.gz','w:gz') as archive:
        for path in sorted(here.rglob('*')):
            if path.is_file() and path.suffix in ('.py','.yaml','.yml','.sh','.md') and '__pycache__' not in path.parts:
                archive.add(path,arcname=str(path.relative_to(here)))
    files={str(p.relative_to(partial)):dict(bytes=p.stat().st_size,sha256=sha256(p))
           for p in sorted(partial.rglob('*')) if p.is_file() and not p.is_symlink()}
    manifest=dict(step=int(step),model_only_inference_checkpoint=training is None,
                  optimizer_resume_supported=training is not None,weights_file=weights_file,
                  model_weight_copies=1,writer_rank=0,exact_distributed_resume_qualified=False,
                  checkpoint_format='native_training_v1' if training else 'model_only',
                  files=files)
    (partial/'checkpoint_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    forbidden=(('training_state','optimizer','scheduler','rng_state') if training is None else ()) + ('pytorch_model_fsdp','dcp')
    if any(any(tag in name.lower() for tag in forbidden) for name in files):
        raise ValueError('Forbidden training state artifact')
    # Hashes are read back before atomic promotion; partial remains on failure.
    for name, item in files.items():
        if sha256(partial/name) != item['sha256']:
            raise IOError(f'Checkpoint readback hash mismatch: {name}')
    os.rename(partial,output)
    return output


def load_bundle(path, device='cpu', inference_backend=None):
    path=Path(path)
    manifest=json.loads((path/'checkpoint_manifest.json').read_text())
    for name,item in manifest['files'].items():
        if (path/name).stat().st_size != item['bytes'] or sha256(path/name)!=item['sha256']:
            raise IOError(f'Checkpoint hash mismatch: {name}')
    cfg=OmegaConf.load(path/'train_config.yaml')
    cfg.model.model_arch.hf_processor_path=str(path/'hf_processor')
    original=Path(cfg.model.tokenizer.vq_config.ckpt_dir).name
    cfg.model.tokenizer.vq_config.ckpt_dir=str(path/'action_tokenizer'/original)
    cfg.model.model_arch.AT_CONFIG.ckpt_dir=str(path/'action_tokenizer'/original)
    cfg.model.processor.stats_path=str(path/'normalization_stats.json')
    model=strict_load(cfg.model.model_arch,path/manifest.get('weights_file','model.safetensors'),device)
    from tokenizers import Tokenizer
    saved_vocab=Tokenizer.from_file(str(path/'runtime_tokenizer/tokenizer.json')).get_vocab()
    if model.processor.tokenizer._tokenizer.get_vocab()!=saved_vocab:
        raise ValueError('Reconstructed runtime tokenizer differs from saved token identities')
    model.apply_fp32_params()
    processor=instantiate(cfg.model.processor)
    processor.eval()
    from benchmark2027_deterministic import prepare_inference_model
    backend=inference_backend or cfg.get('benchmark2027_training_draft',{}).get('inference_backend','pinned_fla')
    return prepare_inference_model(model.eval(),backend),processor,cfg
