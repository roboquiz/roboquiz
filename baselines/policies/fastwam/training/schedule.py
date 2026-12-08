"""Optimizer-step LR multiplier: 2k warmup, 40k decay, 1% floor."""
import math


def lr_factor(step):
    step = max(0, int(step))
    if step < 2000:
        return max(step, 1) / 2000.0
    progress = min(1.0, (step - 2000) / 38000.0)
    return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * progress))
