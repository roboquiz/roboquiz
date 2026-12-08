"""Adapt XVLA RoboMIND absolute EE6D to the evaluator's EEF20 wire format.

The training reader uses interleaved matrix columns and a closed gripper score;
the evaluator uses contiguous columns and normalized opening. Positions remain
absolute metres in each arm's native base frame. No IK or actuator access here.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

CAMERAS = ('head_camera', 'left_wrist_camera', 'right_wrist_camera')
TRAINING_WIDTH_M = .08
TRAINING_DOMAIN = 16
TRAINING_DURATION_SEC = 4.0


def _finite20(value, *, chunk=False):
    array = np.asarray(value)
    if array.dtype.kind not in 'fiu' or array.shape[-1:] != (20,):
        raise ValueError('EEF20 must contain numeric values with last dimension 20')
    if array.ndim != (2 if chunk else 1) or (chunk and not 1 <= len(array) <= 1000):
        raise ValueError('expected nonempty [T,20] chunk' if chunk else 'expected state [20]')
    array = array.astype(np.float32, copy=True)
    if not np.isfinite(array).all():
        raise ValueError('EEF20 must be finite')
    if np.any(array[..., (9, 19)] < 0) or np.any(array[..., (9, 19)] > 1):
        raise ValueError('gripper values must be normalized within [0,1]')
    return array


def wire_to_native_state(value):
    """[col0_xyz,col1_xyz,opening] -> [r00,r01,r10,r11,r20,r21,closed]."""
    out = _finite20(value)
    for offset in (0, 10):
        rotation = out[offset + 3:offset + 9].copy()
        out[offset + 3:offset + 9] = rotation[[0, 3, 1, 4, 2, 5]]
        out[offset + 9] = 1.0 - out[offset + 9]
    return out


def native_to_wire_actions(value):
    """Invert native rot6D layout and post-sigmoid closed score, without clipping."""
    out = _finite20(value, chunk=True)
    for offset in (0, 10):
        rotation = out[:, offset + 3:offset + 9].copy()
        out[:, offset + 3:offset + 9] = rotation[:, [0, 2, 4, 1, 3, 5]]
        out[:, offset + 9] = 1.0 - out[:, offset + 9]
    return out


def decode_images(payload):
    images = payload.get('images')
    if not isinstance(images, dict):
        raise ValueError('three raw RGB camera images are required')
    decoded = []
    for camera in CAMERAS:
        value = images.get(camera)
        if not isinstance(value, str) or not value:
            raise ValueError('missing images.' + camera)
        data = base64.b64decode(value, validate=True)
        with Image.open(io.BytesIO(data)) as image:
            decoded.append(image.convert('RGB'))
    return decoded


def build_eval_image_transform():
    """Exact datasets/dataset.py training=False image transform."""
    from torchvision import transforms
    from torchvision.transforms import InterpolationMode
    return transforms.Compose([
        transforms.Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize((.485, .456, .406), (.229, .224, .225), inplace=True),
    ])


def validate_training_metadata(path):
    path = Path(path).resolve()
    raw = path.read_bytes()
    meta = json.loads(raw)
    if meta.get('dataset_name') != 'robomind-real-v3' or meta.get('idx_for_delta', []):
        raise ValueError('requires absolute RoboMIND real-v3 XVLA training metadata')
    sources = [v for v in meta.get('datalist', []) if v.get('embodiment') == 'agilex']
    if not sources or any(v.get('domain_id') != TRAINING_DOMAIN
                          or v.get('gripper_open_width') != TRAINING_WIDTH_M
                          or v.get('qdur') != TRAINING_DURATION_SEC for v in sources):
        raise ValueError('Agilex training metadata must use domain16, width0.08m, qdur4s')
    return {'path': str(path), 'sha256': hashlib.sha256(raw).hexdigest(),
            'agilexSourceCount': len(sources),
            'agilexEpisodeCount': sum(len(v['episodes']) for v in sources)}


class XVLAChunkAdapter:
    def __init__(self, model, processor, checkpoint, processor_path, training_metadata,
                 source_root, device='cuda:0', steps=10, seed=42):
        import torch
        if model.config.action_mode.lower() != 'ee6d' or model.action_space.dim_action != 20:
            raise ValueError('XVLA checkpoint must use ee6d absolute20 action space')
        if int(model.num_actions) != 30 or not model.config.use_proprio:
            raise ValueError('this real3 adapter requires 30 actions and proprioception')
        if isinstance(steps, bool) or steps < 1 or steps > 100:
            raise ValueError('denoising steps must be within 1..100')
        self.model, self.processor = model, processor
        self.device, self.steps, self.seed = torch.device(device), int(steps), int(seed)
        self.transform = build_eval_image_transform()
        training = validate_training_metadata(training_metadata)
        checkpoint = Path(checkpoint).resolve()
        config_raw = (checkpoint / 'config.json').read_bytes()
        weights = checkpoint / 'model.safetensors'
        if not weights.is_file():
            raise ValueError('checkpoint model.safetensors is missing')
        self.metadata = {
            'model_name': 'xvla', 'checkpoint': str(checkpoint),
            'checkpoint_file': str(weights), 'checkpoint_file_size': weights.stat().st_size,
            'checkpoint_config_sha256': hashlib.sha256(config_raw).hexdigest(),
            'representation': 'eef', 'action_dim': 20, 'action_space': 'absolute',
            'action_frame': 'per_arm_base', 'action_horizon': 30,
            'native_action_mode': 'ee6d', 'num_inference_steps': self.steps,
            'training_horizon_sec': TRAINING_DURATION_SEC,
            'training_nominal_waypoint_dt': TRAINING_DURATION_SEC / 30,
            'training_action_sampling': 'rounded linspace(current,current+4s,31)[1:]; end-of-episode capped',
            'domain_id': TRAINING_DOMAIN, 'gripper_open_width_m': TRAINING_WIDTH_M,
            'gripperSemantics': 'normalized_opening_0_to_1; native_closed_score converted as 1-score',
            'rotationConversion': 'native row-interleaved first-two columns to wire contiguous columns',
            'normalization': 'no position/state statistics; metric absolute poses from real reader',
            'camera_order': list(CAMERAS), 'imagePreprocessing': 'rawRGB -> PIL bicubic224 -> tensor -> ImageNet mean/std; no color jitter',
            'trainingMetadata': training, 'processor_path': str(Path(processor_path).resolve()),
            'source_root': str(Path(source_root).resolve()),
            'seed': self.seed, 'seed_policy': 'once per reset; RNG advances per inference',
            'promptPrefix': '',
        }
        self.last_prediction_metadata = {}
        self.reset()

    def predict(self, payload):
        import torch
        prompt = payload.get('prompt')
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError('prompt must be a nonempty string')
        native_state = wire_to_native_state(payload['state'])
        images = decode_images(payload)
        language = self.processor.encode_language(prompt)
        inputs = {'input_ids': language['input_ids'].to(self.device),
                  'image_input': torch.stack([self.transform(v) for v in images]).unsqueeze(0).to(self.device),
                  'image_mask': torch.ones((1, 3), dtype=torch.bool, device=self.device),
                  'proprio': torch.from_numpy(native_state).unsqueeze(0).to(self.device),
                  'domain_id': torch.tensor([TRAINING_DOMAIN], dtype=torch.long, device=self.device)}
        started = time.monotonic()
        with torch.inference_mode():
            native = self.model.generate_actions(**inputs, steps=self.steps)
        native = native.detach().float().cpu().numpy()
        if native.shape != (1, 30, 20):
            raise ValueError('unexpected XVLA output shape ' + str(native.shape))
        actions = native_to_wire_actions(native[0])
        self.last_prediction_metadata = {
            'modelName': 'xvla', 'inputPrompt': prompt, 'modelPrompt': prompt,
            'instructionSha256': hashlib.sha256(prompt.encode()).hexdigest(),
            'nativeProprio': native_state.tolist(), 'nativeOutput': native[0].tolist(),
            'wireActionShape': list(actions.shape), 'executableChunkLength': len(actions),
            'domainId': TRAINING_DOMAIN, 'inputCameraSizes': [list(v.size) for v in images],
            'inferenceTimeSec': time.monotonic() - started,
            'nativeGripperSigmoidPreserved': True, 'cartesianClipping': False,
            'actionFrame': 'per_arm_base', 'seedPolicy': self.metadata['seed_policy'],
        }
        return actions

    def reset(self):
        import torch
        torch.manual_seed(self.seed)
        if self.device.type == 'cuda':
            torch.cuda.manual_seed_all(self.seed)
        self.last_prediction_metadata = {}

    def shutdown(self):
        pass
