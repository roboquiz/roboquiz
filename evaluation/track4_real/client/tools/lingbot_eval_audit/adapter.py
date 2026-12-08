"""Real-data LingBot joint contracts; pure NumPy, no robot commands."""
import numpy as np

PIPER_TO_NATIVE30 = [14, 15, 16, 17, 18, 19, 28, 21, 22, 23, 24, 25, 26, 29]
PIPER_TO_CANONICAL16 = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 15]
JOINT16 = [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14]

def finite(value, width):
    out = np.asarray(value, dtype=np.float32)
    if out.shape[-1] != width or not np.isfinite(out).all():
        raise ValueError(f"Expected finite [...,{width}], got {out.shape}")
    return out

def joint14_to_native30(value):
    value = finite(value, 14)
    out = np.zeros((*value.shape[:-1], 30), np.float32)
    out[..., PIPER_TO_NATIVE30] = value
    return out

def joint14_to_canonical16(value):
    value = finite(value, 14)
    out = np.zeros((*value.shape[:-1], 16), np.float32)
    out[..., PIPER_TO_CANONICAL16] = value
    return out

def va_initial_actions(raw):
    """Initial native grid is [30,2,12], first12 are ZERO conditioning."""
    raw = np.asarray(raw, dtype=np.float32)
    if raw.shape != (30, 2, 12) or not np.isfinite(raw).all():
        raise ValueError(f"Expected native30 x 2 x 12, got {raw.shape}")
    all_rows = raw.transpose(1, 2, 0).reshape(24, 30)
    return all_rows, all_rows[12:, PIPER_TO_NATIVE30].copy()

def normalize16(value, stats):
    lo, hi = finite(stats['q01'], 16), finite(stats['q99'], 16)
    return (finite(value, 16) - lo) / (hi - lo + 1e-6) * 2 - 1

def vla_to_absolute14(normalized, current14, stats):
    """Unnormalize before adding puppet joints; grippers stay metres."""
    normalized = np.asarray(normalized, dtype=np.float32)
    if normalized.ndim != 2 or normalized.shape[1] < 16:
        raise ValueError('Expected [T,>=16] normalized model output')
    lo, hi = finite(stats['q01'], 16), finite(stats['q99'], 16)
    delta16 = (finite(normalized[:, :16], 16) + 1) / 2 * (hi - lo + 1e-6) + lo
    absolute16 = delta16.copy()
    current16 = joint14_to_canonical16(current14)
    absolute16[:, JOINT16] += current16[JOINT16]
    return delta16, absolute16[:, PIPER_TO_CANONICAL16]
