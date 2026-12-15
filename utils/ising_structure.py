"""Isolate the structural Ising field without changing its normalization."""
from __future__ import annotations

import torch

# Canonical sign names describe the interaction, not correctness.
STRUCTURAL_MULTIPLIERS = {"counteracting": 1, "reinforcing": -1, "independent": 0}
# Read archived configurations without changing their numerical meaning.
_ARCHIVED_ARM_ALIASES = {"legacy": "counteracting", "corrected": "reinforcing"}


def structural_multiplier(arm: str) -> int:
    """Return the multiplier for the original trainer's structural field."""
    arm = _ARCHIVED_ARM_ALIASES.get(arm, arm)
    if arm not in STRUCTURAL_MULTIPLIERS:
        raise ValueError(f"Unknown structural arm {arm!r}; choose {tuple(STRUCTURAL_MULTIPLIERS)}")
    return STRUCTURAL_MULTIPLIERS[arm]


def scale_structural_field(field: torch.Tensor, arm: str) -> torch.Tensor:
    """Change only the signed field, leaving saliency and all other terms intact."""
    multiplier = structural_multiplier(arm)
    if multiplier == 1:
        return field  # Original tensor, no additional arithmetic in the counteracting arm.
    if multiplier == -1:
        return -field
    return torch.zeros_like(field)  # Remove only the structural contribution.


def expected_mask_sparsity(model):
    """Summarize the saved averaged drop probabilities used for MC prediction."""
    from transformer_layers.bbb_linear import BBBLinear

    layers = {}
    for name, module in model.named_modules():
        if not isinstance(module, BBBLinear):
            continue
        if not hasattr(module, "avg_dropout_mask"):
            raise RuntimeError(f"Missing averaged mask for Bayesian layer {name}")
        p = module.avg_dropout_mask.detach()
        if p.shape != module.mean_weight.shape:
            raise ValueError(f"Mask/weight shape mismatch in {name}")
        if not torch.isfinite(p).all() or (p < 0).any() or (p > 1).any():
            raise ValueError(f"Invalid averaged drop probabilities in {name}")
        # Sum in double precision; do not threshold or count weights as removed.
        count = float(p.double().sum().item())
        layers[name] = {"expected_dropped": count, "maskable": p.numel(),
                        "expected_dropped_pct": 100.0 * count / p.numel()}
    if not layers:
        raise RuntimeError("No averaged Ising masks were found")
    total = sum(x["maskable"] for x in layers.values())
    expected = sum(x["expected_dropped"] for x in layers.values())
    return expected, total, layers
