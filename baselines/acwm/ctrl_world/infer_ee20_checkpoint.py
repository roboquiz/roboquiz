#!/usr/bin/env python3
"""One native causal 32-frame EE20/T-shape prediction from a full checkpoint.

Inputs are physical EE20 values and seven observed camera frames. No future
observation image/state enters the model. See INFERENCE_EE20_CHECKPOINT.md.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def load_input(path, normalization, current_frame):
    import numpy as np
    import torch
    from ctrlworld_ee20.data import EE20Normalizer, causal_indices
    from ctrlworld_ee20.views import CAMERAS, resize_uint8, pack_tshape
    with np.load(path, allow_pickle=False) as z:
        required = {'history_state', 'actions', 'action_valid', 'action_mask',
                    'terminal_padding', 'history_frame_indices', 'prompt', *CAMERAS}
        missing = required - set(z.files)
        if missing:
            raise ValueError(f'missing NPZ fields: {sorted(missing)}')
        states = np.asarray(z['history_state'], dtype=np.float32)
        actions = np.asarray(z['actions'], dtype=np.float32)
        if states.shape != (7, 20) or actions.shape != (32, 20):
            raise ValueError('history_state must be [7,20]; actions must be [32,20]')
        expected, commands, targets = causal_indices(current_frame, 32)
        if not np.array_equal(z['history_frame_indices'], np.asarray(expected)):
            raise ValueError(f'expected causal history rows {expected}')
        valid = np.asarray(z['action_valid'])
        mask = np.asarray(z['action_mask'])
        terminal = np.asarray(z['terminal_padding'])
        if valid.shape != (32,) or mask.shape != (32, 20) or terminal.shape != (32,):
            raise ValueError('mask shapes must be action_valid[32], action_mask[32,20], terminal_padding[32]')
        if any(not np.isin(v, [0, 1]).all() for v in (valid, mask, terminal)):
            raise ValueError('validity/mask fields must contain only bool/0/1')
        if not (valid.astype(bool) & mask.astype(bool).all(-1) & ~terminal.astype(bool)).all():
            raise ValueError('invalid/terminal command: refuse to pass it to diffusion input')
        norm = EE20Normalizer(normalization)
        condition = np.concatenate([norm(states), norm(actions)])
        streams = []
        for camera in CAMERAS:
            x = z[camera]
            if x.dtype != np.uint8 or x.ndim != 4 or x.shape[0] != 7 or x.shape[-1] != 3 or min(x.shape[1:3]) < 1:
                raise ValueError(f'{camera}: expected RGB uint8 [7,H,W,3]')
            streams.append(resize_uint8(torch.from_numpy(np.array(x, copy=True)).permute(0, 3, 1, 2), (256, 320)))
        rgb = pack_tshape(torch.stack(streams)).float() / 127.5 - 1
        prompt_array = z['prompt']
        if prompt_array.ndim != 0 or prompt_array.dtype.kind != 'U':
            raise ValueError('prompt must be a scalar Unicode NPZ string, not an object array')
        prompt = str(prompt_array.item())
        if not prompt.strip():
            raise ValueError('prompt must not be empty')
    audit = {'history_rows': expected, 'command_rows': commands, 'target_rows': targets,
             'physical_fps': 25, 'future_observation_state_used': False,
             'future_observation_image_used': False, 'action_contract': 'physical EE20 absolute column-major rot6D gripper01',
             'all32_action_valid_and_mask_true_and_not_terminal': True,
             'normalization': 'checkpoint xyz q01/q99; rot6D identity; gripper2*x-1; no clipping',
             'prompt': prompt, 'history_rgb_shape': list(rgb.shape), 'condition_shape': list(condition.shape)}
    return rgb, torch.from_numpy(condition), prompt, audit


def verify_metadata(checkpoint):
    manifest = json.loads((checkpoint / 'manifest.json').read_text())
    if not manifest['complete']:
        raise ValueError('checkpoint manifest is incomplete')
    files = manifest['files']
    selected = [f for f in files if f in ('config.json', 'normalization.json', 'text_tokenization_cache.json')
                or f.startswith('source/') or f.startswith('tokenizer/')]
    for name in selected:
        item = files[name]; path = checkpoint / name
        if path.stat().st_size != item['bytes'] or sha(path) != item['sha256']:
            raise ValueError(f'checkpoint metadata/source checksum mismatch: {name}')
    return manifest, selected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True, type=Path, help='POSTTRAIN_050000 directory, not model.pt')
    p.add_argument('--input', required=True, type=Path, help='physical input NPZ; see handoff document')
    p.add_argument('--output', type=Path, help='new output directory; required for actual GPU inference')
    p.add_argument('--current-frame', required=True, type=int, help='current 25Hz episode frame index t')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--denoise-steps', type=int, default=25)
    p.add_argument('--decode-chunk-size', type=int, default=8)
    p.add_argument('--check-input-only', action='store_true', help='CPU contract check; does not load model weights/use GPUs')
    args = p.parse_args()
    if args.current_frame < 0 or args.denoise_steps < 1 or args.decode_chunk_size < 1:
        p.error('current-frame>=0, denoise-steps>=1, decode-chunk-size>=1 required')
    if not args.check_input_only and args.output is None:
        p.error('--output is required for actual inference')
    cp = args.checkpoint.resolve(strict=True)
    manifest, checked = verify_metadata(cp)
    source = cp / 'source'
    sys.path.insert(0, str(source))
    import numpy as np
    import torch
    torch.set_num_threads(2)
    if str(torch.__version__) != '2.7.1+cu128' or torch.version.cuda != '12.8':
        raise ValueError('use the qualified torch2.7.1+cu128 / CUDA12.8 environment')
    normalization = json.loads((cp / 'normalization.json').read_text())
    rgb, condition, prompt, audit = load_input(args.input, normalization, args.current_frame)
    audit.update(status='PASS_CPU_INPUT_CONTRACT', checkpoint=str(cp), checkpoint_step=manifest['step'],
                 checkpoint_manifest_sha256=sha(cp / 'manifest.json'), input_sha256=sha(args.input),
                 frozen_source_commit=manifest['source_commit'], metadata_source_tokenizer_hashes_checked=len(checked),
                 model_weights_loaded=False, GPU_qualification=False)
    if args.check_input_only:
        print(json.dumps(audit, indent=2, ensure_ascii=False)); return
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError('select exactly one assigned GPU with CUDA_VISIBLE_DEVICES')
    out = args.output.resolve()
    # Preserve existing experiment, dataset, checkpoint and code directories.
    allowed = Path('./runs').resolve()
    if not out.is_relative_to(allowed):
        raise ValueError(f'output must be a new directory below {allowed}')
    subprocess.run(['/usr/bin/python3', '.',
                    'validate', 'evaluation_run', str(out)], check=True)
    out.mkdir(parents=True, exist_ok=False)
    write(out / 'input_contract.json', audit)
    try:
        item = manifest['files']['model.pt']
        if (cp / 'model.pt').stat().st_size != item['bytes'] or sha(cp / 'model.pt') != item['sha256']:
            raise ValueError('model.pt checksum mismatch')
        config = json.loads((cp / 'config.json').read_text())
        config['text_tokenization_cache_path'] = str(cp / 'text_tokenization_cache.json')
        config['text_tokenization_cache_sha256'] = sha(cp / 'text_tokenization_cache.json')
        from ctrlworld_ee20.policy import EE20CtrlWorld
        from ctrlworld_ee20.checkpoint import materialize_nonpersistent_buffers
        from transformers import CLIPTokenizer
        model = EE20CtrlWorld(config)
        state = torch.load(cp / 'model.pt', map_location='cpu', weights_only=True, mmap=True)
        restored = model.load_state_dict(state, strict=True, assign=True)
        assert not restored.missing_keys and not restored.unexpected_keys
        materialize_nonpersistent_buffers(model)
        model.tokenizer = CLIPTokenizer.from_pretrained(str(cp / 'tokenizer'), local_files_only=True)
        model = model.to('cuda').eval().requires_grad_(False)
        model.pipeline.set_progress_bar_config(disable=True)
        del state
        batch = {'condition': condition[None].to('cuda'),
                 'roles': torch.tensor([[0] * 6 + [1] + [2] * 32], device='cuda'),
                 'command_valid': torch.ones((1, 32), dtype=torch.bool, device='cuda'), 'texts': [prompt]}
        begin = time.monotonic()
        with torch.inference_mode():
            batch['latent'] = model.encode(rgb)
            assert tuple(batch['latent'].shape) == (1, 7, 4, 48, 40)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                pred = model.infer(batch, seed=args.seed, denoise_steps=args.denoise_steps)
            assert tuple(pred.shape) == (1, 32, 4, 48, 40) and torch.isfinite(pred).all()
            with torch.autocast('cuda', enabled=False):
                decoded = model.pipeline.decode_latents(pred.float(), 32, decode_chunk_size=args.decode_chunk_size)[0]
            video = ((decoded.permute(1, 2, 3, 0) + 1) * 127.5).round().clamp(0, 255).byte().cpu().numpy()
            assert video.shape == (32, 384, 320, 3)
            np.save(out / 'prediction_latents.npy', pred[0].float().cpu().numpy(), allow_pickle=False)
            np.save(out / 'prediction_rgb.npy', video, allow_pickle=False)
        command = ['ffmpeg', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '320x384',
                   '-r', '25', '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-threads', '2', '-preset', 'fast',
                   '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out / 'prediction_tshape.mp4')]
        subprocess.run(command, input=np.ascontiguousarray(video).tobytes(), check=True, timeout=120)
        write(out / 'result.json', {'status': 'PASS', 'checkpoint': str(cp), 'checkpoint_step': manifest['step'],
              'model_sha256': item['sha256'], 'strict_load': True, 'optimizer_loaded_for_inference': False,
              'seed': args.seed, 'denoise_steps': args.denoise_steps, 'guidance_min_max': [1., 1.],
              'physical_fps': 25, 'frames': 32, 'duration_seconds': 1.28, 'initial_observed_frame_in_output': False,
              'elapsed_seconds': time.monotonic() - begin, 'prompt': prompt, 'source': str(source),
              'python': sys.executable, 'torch': str(torch.__version__), 'cuda': torch.version.cuda,
              'max_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
              'outputs': {name: {'sha256': sha(out / name), 'bytes': (out / name).stat().st_size}
                          for name in ['prediction_latents.npy', 'prediction_rgb.npy', 'prediction_tshape.mp4']}})
        print(str(out / 'prediction_tshape.mp4'))
    except BaseException as error:
        import traceback
        write(out / 'failure.json', {'exception': repr(error), 'traceback': traceback.format_exc(),
                                    'partial_outputs_preserved': True})
        raise


if __name__ == '__main__':
    main()
