"""Explicit camera preprocessing for the audited OpenWAM RoboMIND reader.

The checkpoint uses a 384x320 L-shaped canvas. Its LeRobot reader decodes each
RGB view and LANCZOS-resizes the head to 320x256 and wrists to 160x128 *before*
composition. Sending native images directly to the server instead invokes its
BILINEAR compositor, which changes the model input. Pre-size the slots and
encode PNG so the server's same-size composition preserves those pixels.

This mode is opt-in. Other policies, including Pi0.5, retain the original
compressed payload by default. No camera/ROS configuration is changed here.
"""
from __future__ import annotations

import base64
import io


IMAGE_PREPROCESS_MODES = ('raw', 'openwam-lshape')
OPENWAM_LSHAPE_SLOT_SIZES = {
    'head': (320, 256),
    'left_wrist': (160, 128),
    'right_wrist': (160, 128),
}


def encode_camera_observation(data: bytes, camera: str, mode: str = 'raw') -> str:
    """Return base64 image bytes for one camera, preserving RGB channel order."""
    if mode not in IMAGE_PREPROCESS_MODES:
        raise ValueError(f'unsupported image preprocessing mode: {mode}')
    if camera not in OPENWAM_LSHAPE_SLOT_SIZES:
        raise ValueError(f'unknown observation camera: {camera}')
    if not isinstance(data, (bytes, bytearray)) or not data:
        raise ValueError('compressed camera data must be nonempty bytes')
    if mode == 'raw':
        return base64.b64encode(data).decode('ascii')

    from PIL import Image

    with Image.open(io.BytesIO(data)) as decoded:
        rgb = decoded.convert('RGB')
        # Match training video_io.decode_video_frames, including its explicit
        # resize when input and output sizes already agree.
        image = rgb.resize(OPENWAM_LSHAPE_SLOT_SIZES[camera], Image.Resampling.LANCZOS)
    output = io.BytesIO()
    image.save(output, format='PNG', compress_level=1)
    return base64.b64encode(output.getvalue()).decode('ascii')
