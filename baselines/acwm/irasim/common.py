"""Portable contracts shared by preparation, training and inference."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENDOR = ROOT / 'vendor/IRASim'
CAMERAS = {'head': 'observation.images.cam_high',
           'left_wrist': 'observation.images.cam_left_wrist',
           'right_wrist': 'observation.images.cam_right_wrist'}
AFFINE_DIMS = [0, 1, 2, 9, 10, 11, 12, 19]

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()

def save_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)

def align_actions(actions, valid, q01, q99):
    import numpy as np
    actions = np.asarray(actions, np.float32)
    valid = np.asarray(valid, bool)
    assert actions.ndim == 2 and actions.shape[1] == 20
    assert np.isfinite(actions).all() and valid.shape == (len(actions),)
    lo, hi = np.asarray(q01, np.float32), np.asarray(q99, np.float32)
    assert lo.shape == hi.shape == (20,) and (hi[AFFINE_DIMS] > lo[AFFINE_DIMS]).all()
    # Latent row j receives action row j-1; row zero is never used as a control.
    aligned = actions[np.maximum(np.arange(len(actions)) - 1, 0)].copy()
    aligned[:, AFFINE_DIMS] = 2 * (aligned[:, AFFINE_DIMS] - lo[AFFINE_DIMS]) / (hi[AFFINE_DIMS] - lo[AFFINE_DIMS]) - 1
    valid_rgb = np.r_[False, valid[:-1]]
    starts = np.array([s for s in range(len(actions) - 15) if valid_rgb[s+1:s+16].all()], np.int32)
    return aligned, starts

def decode_frames(video, from_timestamp, start, length):
    import av
    first = round(from_timestamp * 25) + start
    expected = first
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        assert abs(float(stream.average_rate) - 25) < 1e-5
        stream.codec_context.thread_count = 2
        container.seek(int((first / 25) / float(stream.time_base)), stream=stream, backward=True)
        for frame in container.decode(stream):
            index = round(float(frame.pts * stream.time_base) * 25)
            if index < first: continue
            if index >= first + length: break
            assert index == expected, (video, expected, index)
            yield frame.to_ndarray(format='rgb24')
            expected += 1
            if expected == first + length: break
    assert expected == first + length, (video, expected, first + length)

def build_model(cfg):
    import sys
    import torch
    from torch import nn
    from timm.models.vision_transformer import Mlp
    from omegaconf import OmegaConf
    sys.path.insert(0, str(VENDOR))
    from models.irasim import IRASim_models
    # Reuse Bridge Frame-Ada structure, replacing only its 7D action MLP input.
    args = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    args.dataset = 'bridge'
    model = IRASim_models[args.model](input_size=args.latent_size, num_frames=args.num_frames,
        learn_sigma=args.learn_sigma, extras=args.extras, attention_mode=args.attention_mode, args=args)
    assert args.extras == 3 and args.mask_frame_num == 1 and cfg.action_dim == 20
    width = model.embed_state.fc1.out_features
    hidden = model.embed_state.fc2.out_features
    model.state_dim = 20
    model.embed_state = Mlp(in_features=20, hidden_features=width, out_features=hidden,
                           act_layer=lambda: nn.GELU(approximate='tanh'), drop=0)
    for layer in model.embed_state.modules():
        if isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None: nn.init.zeros_(layer.bias)
    return model

def load_initial(model, checkpoint, allow_action_reset=False):
    import collections
    import contextlib
    import typing
    import torch
    from omegaconf import DictConfig, ListConfig
    from omegaconf.base import ContainerMetadata, Metadata
    from omegaconf.nodes import AnyNode
    safe_globals = getattr(torch.serialization, "safe_globals", None)
    ctx = (
        safe_globals([
            DictConfig, ListConfig, ContainerMetadata, Metadata, AnyNode,
            typing.Any, collections.defaultdict, list, dict, set, tuple, int, float, str, bool,
        ])
        if safe_globals is not None
        else contextlib.nullcontext()
    )
    with ctx:
        obj = torch.load(checkpoint, map_location='cpu', weights_only=True)
    weights = obj.get('ema', obj.get('model', obj))
    current = model.state_dict()
    skipped = [k for k in weights if k in current and weights[k].shape != current[k].shape]
    allowed = ['embed_state.fc1.weight']
    if skipped and not (allow_action_reset and skipped == allowed):
        raise ValueError(f'Unexpected mismatched tensors: {skipped}')
    filtered = {k: v for k, v in weights.items() if k not in skipped}
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    if set(missing) != set(skipped) or unexpected:
        raise ValueError(f'Incompatible checkpoint: missing={missing}, unexpected={unexpected}')
    return dict(skipped=skipped, source_sha256=sha256(checkpoint))
