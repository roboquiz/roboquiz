"""Review/launch the native Hy-VLA trainer with the prepared EE20 data contract."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

POLICY = Path(__file__).resolve().parent
SOURCE = POLICY/'Hy-Embodied-0.5-VLA'
BASE = './runs'


def native_overrides(output, qualification=False, performance_probe=False, qualification_updates=2, resume=None):
    # These are Hy-VLA RoboDojo defaults, not the Pi05 scientific recipe.
    profile = os.environ.get('HYVLA_DATASET_PROFILE', 'curated25_v4')
    if profile not in ('curated25_v4', 'official26', 'relative_pending', 'mix24'):
        raise ValueError('Unknown prepared dataset profile')
    dataset = {'curated25_v4': 'benchmark2027_ee20', 'official26': 'benchmark2027_ee20_official26', 'relative_pending': 'benchmark2027_ee20_relative_pending', 'mix24': 'benchmark2027_ee20_mix24'}[profile]
    batch = int(os.environ.get('HYVLA_PER_DEVICE_BATCH', '8'))
    ga = int(os.environ.get('HYVLA_GRAD_ACCUMULATION', '1'))
    workers = int(os.environ.get('HYVLA_LOADER_WORKERS', '4'))
    prefetch = int(os.environ.get('HYVLA_LOADER_PREFETCH', '2'))
    if min(batch, ga, prefetch) < 1 or workers < 1 or not 1 <= qualification_updates <= 60:
        raise ValueError('Invalid bounded EE20 batch/GA/loader/qualification settings')
    mode = os.environ.get('HYVLA_CHECKPOINT_MODE', 'full')
    if mode not in ('full', 'model-only') or (resume and mode != 'full'):
        raise ValueError('Exact resume requires full persistence')
    return [f'dataset={dataset}', f'ckpt_save_dir={output}',
            f'model.vla_model_path={os.environ.get("HYVLA_PRETRAIN", BASE)}',
            f'save_training_state={str(mode == "full").lower()}',
            f'resume_ckpt={json.dumps(str(Path(resume).resolve())) if resume else "null"}',
            'training.ckpt_frequency=5000',
            'checkpoints_total_limit=40', 'training.eval_frequency=5000', 'training.max_evaluation_steps=100',
            '+training.eval_held_out=false', '+training.eval_scope=training_pool_eval_mode_diagnostic',
            f'training.batch_size={batch}', f'training.grad_accumulation_steps={ga}',
            f'++dataset.video_decode_mode={os.environ.get("HYVLA_VIDEO_DECODE_MODE", "stock")}',
            f'dataloader.num_workers={workers}', f'dataloader.prefetch_factor={prefetch}',
            *(['+benchmark2027_qualification=true', 'debug=true', f'training.max_training_steps={qualification_updates}',
               *([] if performance_probe else ['dataloader.num_workers=0', 'dataloader.prefetch_factor=null', 'dataloader.persistent_workers=false'])]
              if qualification else []),
            *(['+benchmark2027_performance_probe=true'] if performance_probe else [])]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--resume', help='Complete full checkpoint; model-only is rejected')
    parser.add_argument('--qualification', action='store_true')
    parser.add_argument('--performance-probe', action='store_true')
    parser.add_argument('--qualification-updates', type=int, default=2)
    args = parser.parse_args()
    if args.performance_probe:
        args.qualification = True
    overrides = native_overrides(args.output, args.qualification, args.performance_probe, args.qualification_updates, args.resume)
    output_root = Path('./runs' if args.qualification else './checkpoints/training')
    if not Path(args.output).resolve().is_relative_to(output_root):
        raise ValueError('Output must be in the canonical Hy-VLA experiment namespace')
    sys.path.insert(0, str(SOURCE))
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from hy_vla.data.benchmark2027_ee20 import processor_from_dataset_config
    from hy_vla.benchmark2027_evaluation import validate_eval_config
    with initialize_config_dir(config_dir=str(SOURCE/'hy_vla/config'), version_base=None):
        cfg = compose(config_name='base', overrides=overrides)
    processor_from_dataset_config(cfg.dataset, cfg.dataset.root)
    validate_eval_config(cfg.training)
    if cfg.model.pretrain_source != 'vla':
        raise ValueError('Robotic UMI initialization contract must be preserved')
    if cfg.save_training_state:
        import torchdata
    if cfg.resume_ckpt:
        from hy_vla.benchmark2027_resume import validate_full_checkpoint
        validate_full_checkpoint(cfg.resume_ckpt)
    if cfg.save_training_state:
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    if int(cfg.training.ckpt_frequency) != 5000:
        raise ValueError('Checkpoint cadence must be 5000 completed updates')
    if not (Path(cfg.model.vla_model_path)/'model.safetensors').is_file():
        raise FileNotFoundError('The original UMI robotics-pretrained weight is missing')
    world = int(os.environ.get('NNODES', 1))*int(os.environ.get('NPROC_PER_NODE', 8))
    if not args.qualification and world*cfg.training.batch_size*cfg.training.grad_accumulation_steps != 128:
        raise ValueError('Native RoboDojo recipe requires effective batch128; review topology explicitly')
    command = [sys.executable, '-m', 'accelerate.commands.launch', '--multi_gpu',
               '--mixed_precision', str(cfg.training.mixed_precision), '--dynamo_backend', 'no',
               '--num_machines', os.environ.get('NNODES', '1'), '--num_processes', str(world),
               '--machine_rank', os.environ.get('NODE_RANK', '0'),
               '--main_process_ip', os.environ.get('MASTER_ADDR', '127.0.0.1'),
               '--main_process_port', os.environ.get('MASTER_PORT', '29500'),
               str(SOURCE/'hy_vla/train.py'), *overrides]
    print(json.dumps(dict(native_trainer=str(SOURCE/'hy_vla/train.py'), command=command,
                          config=OmegaConf.to_container(cfg, resolve=True), formal_training_started=False), indent=2))
    if args.dry_run:
        return
    cuda_home = Path(os.environ.get('CUDA_HOME', './workspace'))
    nvcc = cuda_home/'bin/nvcc'
    compiler_version = subprocess.check_output([str(nvcc), '--version'], text=True)
    if 'release 12.8' not in compiler_version:
        raise RuntimeError('Expected the verified CUDA12.8 compiler for native DeepSpeed')
    os.environ['CUDA_HOME'] = str(cuda_home)
    os.environ['CUDA_INC_PATH'] = str(cuda_home/'targets/x86_64-linux/include')
    import torch
    from hy_vla.data.benchmark2027_ee20 import sha256
    if not Path(sys.prefix).resolve().is_relative_to(Path('./runs')):
        raise RuntimeError('Hy-VLA runtime must use the dedicated external uv environment')
    if not torch.cuda.is_available() or torch.version.cuda != '12.8' or torch.cuda.device_count() != int(os.environ.get('NPROC_PER_NODE', 8)):
        raise RuntimeError('Expected qualified CUDA12.8 GPU runtime and local GPU count')
    expected_weight_sha = 'bc1f3f0de1bd1ca5ce6830c5933fbb09c358d12ea71d212c8e7cb66f22c4b246'
    if sha256(Path(cfg.model.vla_model_path)/'model.safetensors') != expected_weight_sha:
        raise RuntimeError('Original UMI pretrained weight SHA256 mismatch')
    if Path(args.output).exists():
        raise FileExistsError('Refuse experiment overwrite')
    env = dict(os.environ, PYTHONPATH=str(SOURCE)+os.pathsep+str(POLICY.parents[2]),
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    subprocess.run(command, cwd=SOURCE, env=env, check=True)


if __name__ == '__main__':
    main()
