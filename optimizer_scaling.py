"""
optimizer_scaling.py
Contains scaling rule implementations and optimizer factory.
"""
from math import inf
import torch

def scale_beta2(batch_size, base_beta2=0.999, reference_batch=32):
    """
    Simple token half-life inspired scaling for beta2.
    For small batch sizes, use a higher effective beta2.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0")

    # linear-style scaling (paper uses token half-life reasoning; simplified here)
    scaled = 1 - (1 - base_beta2) * (reference_batch / batch_size)
    scaled = max(min(scaled, 0.99999), 0.9)
    return float(scaled)

def make_optimizer(params, lr=5e-5, beta2=0.999, weight_decay=0.01, optimizer_type="adamw"):
    """
    Return optimizer configured with scaled beta2 or alternative.
    """
    if optimizer_type.lower() in ("adamw", "adam"):
        return torch.optim.AdamW(params, lr=lr, betas=(0.9, beta2), weight_decay=weight_decay)
    elif optimizer_type.lower() == "sgd":
        # Paper states vanilla SGD can work at tiny batch sizes
        return torch.optim.SGD(params, lr=lr)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_type}")
