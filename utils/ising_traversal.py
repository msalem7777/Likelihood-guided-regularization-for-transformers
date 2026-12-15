"""Model-declared Ising structure. No layer names or registration-order inference."""
from numbers import Integral

import torch
from torch import nn
from transformer_layers.bbb_linear import BBBLinear


def validate_depth(depth):
    """A zero-block model is also valid (patch embedding plus classifier)."""
    if isinstance(depth, bool) or not isinstance(depth, Integral) or depth < 0:
        raise ValueError(f"depth must be a nonnegative integer; got {depth!r}")
    return int(depth)


def backward_ising_groups(model):
    """Validate the model's explicitly declared, forward-ordered groups.

    Each group contains distinct BBBLinear objects that share the same input
    and downstream group. Within a parallel group, the final member supplies
    the published LM representative; all members contribute to the structural
    field. The last group in forward order must be a single classifier.
    This is the existing grouped-chain approximation, not a general DAG solver.
    """
    provider = getattr(model, "ising_groups", None)
    if not callable(provider):
        raise TypeError("An Ising model must implement ising_groups()")
    groups = tuple(tuple(group) for group in provider())
    if not groups or any(not group for group in groups) or len(groups[-1]) != 1:
        raise ValueError("Ising groups must be nonempty and end in one classifier")
    layers = [layer for group in groups for layer in group]
    if any(not isinstance(layer, BBBLinear) for layer in layers):
        raise TypeError("Every Ising group member must be a BBBLinear object")
    expected = {id(layer) for layer in model.modules() if isinstance(layer, BBBLinear)}
    actual = {id(layer) for layer in layers}
    if len(actual) != len(layers) or actual != expected:
        raise ValueError("Ising groups must contain every registered BBBLinear exactly once")
    for group in groups:
        if any(layer.mean_weight.shape != group[0].mean_weight.shape for layer in group):
            raise ValueError("Parallel Ising projections must have identical weight shapes")
    for upstream, downstream in zip(groups, groups[1:]):
        if upstream[0].mean_weight.shape[0] != downstream[0].mean_weight.shape[1]:
            raise ValueError("Adjacent Ising groups have incompatible feature widths")
    return tuple(reversed(groups))


def pooled_structural_connections(downstream, masks, normalization_dim, epsilon):
    """Pool squared weights and signed drop probabilities before normalization.

    Keep the original arithmetic order (V, K, Q for the built-in attention).
    A singleton group reduces to the existing ordinary-layer formula.
    """
    first, *rest = downstream
    squared = (first.mean_weight**2).t()
    numerator = (2 * masks[first].t() - 1) * squared
    denominator = torch.sum(squared, dim=normalization_dim, keepdim=True)
    for layer in rest:
        squared = (layer.mean_weight**2).t()
        numerator = numerator + (2 * masks[layer].t() - 1) * squared
        denominator = denominator + torch.sum(squared, dim=normalization_dim, keepdim=True)
    return numerator / (denominator + epsilon)
