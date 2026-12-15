"""Opt-in helpers for the outgoing-normalized P3 replication.

The original structural signs are configured in utils.ising_structure. These
helpers do not modify the LM scores, Gaussian KL scaling, sigmoid, or mask
finalization. The Gaussian sampling scale remains fixed throughout training.
"""
from __future__ import annotations

import math
import torch


def normalization_axis(normalization: str) -> int:
    """For a transposed weight matrix (source, destination), select sum axis."""
    if normalization == "incoming":
        return 0
    if normalization == "outgoing":
        return 1
    raise ValueError(f"Unknown structural normalization: {normalization!r}")


def validate_likelihood_mode(mode: str) -> None:
    """Reject accidental misspellings rather than silently falling back."""
    if mode not in {"legacy", "paired_gaussian"}:
        raise ValueError(f"Unknown final-layer likelihood mode: {mode!r}")


def sample_final_layer_noise(layer, draws: int) -> torch.Tensor:
    """Return R independent Gaussian weight perturbations with fixed sigma_q.

    Each sampled matrix is reused for every keep/drop candidate in that draw.
    The conditional marginals are correct because adding or removing the mean
    does not change the Gaussian noise distribution. No bias noise is sampled.
    """
    if not layer.freeze_std:
        raise ValueError("This experiment requires the fixed Bayesian weight scale")
    sigma_q = math.exp(float(layer.posterior_log_std))
    if not math.isfinite(sigma_q) or sigma_q <= 0 or draws <= 0:
        raise ValueError("Gaussian sampling requires positive finite scale and draw count")
    W = layer.mean_weight
    return torch.randn((draws, *W.shape), device=W.device, dtype=W.dtype).mul_(sigma_q)
