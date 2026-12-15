"""Paired, read-only posterior prediction interventions on validation data.

The exact same Gaussian samples and uniforms are reused across interventions.
Drop probabilities are never written back to a checkpoint. The original
predictive law is Gaussian retained weights, zero dropped weights, mean biases.
"""
from __future__ import annotations
import csv
import hashlib
import json
import time
from pathlib import Path
from types import MethodType
from dataclasses import fields
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from transformer_layers.bbb_linear import BBBLinear
from transformer_layers.bbb_ViT import VisionTransformerWithBBB
from examples.reviewer_experiments import RunSpec, build_args
from utils.metrics import multiclass_calibration_metrics

CONDITIONS = ('baseline', 'attention_off', 'matched_elsewhere')


def linear_layers(model):
    return [(name, mod) for name, mod in model.named_modules() if isinstance(mod, BBBLinear)]


def is_attention_output(name):
    return name.endswith('.self_attn.out_projection')


def load_model(run, device):
    """Reconstruct architecture from saved spec and weight dimensions; strict load."""
    spec = json.loads((run / 'spec.json').read_text())
    paths = list((run / 'checkpoints').rglob('*.pth'))
    if len(paths) != 1:
        raise ValueError(f'{run}: expected one checkpoint, found {len(paths)}')
    path = paths[0]
    state = torch.load(path, map_location='cpu', weights_only=True)
    args = build_args(RunSpec(**{f.name: spec[f.name] for f in fields(RunSpec) if f.name in spec}), run)
    ratio = state['encoder.0.mlp.0.mean_weight'].shape[0] / args.embed_dim
    if ratio != spec.get('pathway_mlp_ratio', 16):
        raise ValueError(f'{run}: expansion ratio mismatch')
    model = VisionTransformerWithBBB(img_size=args.img_size, patch_size=args.patch_size,
        num_classes=args.num_classes, embed_dim=args.embed_dim, num_heads=args.num_heads,
        depth=args.depth, mlp_ratio=ratio, dropout=0., p_bayes=args.p_bayes,
        posterior_log_std=args.posterior_log_std, device=device)
    for name, mod in linear_layers(model):
        mask = state[name + '.avg_dropout_mask']
        if mask.shape != mod.mean_weight.shape or not torch.isfinite(mask).all() or (mask < 0).any() or (mask > 1).any():
            raise ValueError(f'{run}: invalid mask for {name}')
        mod.register_buffer('avg_dropout_mask', torch.zeros_like(mod.mean_weight))
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    for _, mod in linear_layers(model):
        mod.apply_custom_dropout_prob(mod.avg_dropout_mask)
    return model, spec, args, path


def validation_data(args, n, subset_seed=61006, loader_factory=None):
    """Use the archived partition exactly, then a deterministic validation subset."""
    if loader_factory is None:
        from data_loader.dataloader_master import get_vit_dataloaders
        loader_factory = get_vit_dataloaders
    loaders = loader_factory(dataset_name=args.dataset, data_dir=args.data_path,
        batch_size=args.batch_size, val_split=args.val_split, test_split=args.test_split,
        image_size=args.img_size, num_workers=0, split_seed=args.split_seed)
    ds = loaders['val'].dataset
    chosen = torch.randperm(len(ds), generator=torch.Generator().manual_seed(subset_seed))[:min(n,len(ds))].tolist()
    if not chosen:
        raise ValueError('Empty validation subset')
    # Save indices in the original dataset, not just their order in the subset.
    indices = np.array([ds.indices[i] for i in chosen], dtype=np.int64)
    batches = list(DataLoader(Subset(ds, chosen), batch_size=256, shuffle=False, num_workers=0))
    return torch.cat([x for x,y in batches]), torch.cat([y for x,y in batches]), indices


def intervention_masks(model):
    """Create an expected-drop-budget control, not a claim of exact realized sparsity.

    For attention_off: set both output projection keep probabilities to zero.
    For matched_elsewhere: reduce every other keep probability by a common
    fraction. Expected additional drops are exactly the removed attention budget.
    This is diffuse random thinning; it is not a fixed-count mask intervention.
    """
    base = {n: (1-m.avg_dropout_mask).detach().clone() for n,m in linear_layers(model)}
    attention = [n for n in base if is_attention_output(n)]
    if len(attention) != len(model.encoder):
        raise ValueError('Missing attention output layers')
    budget = sum(float(base[n].double().sum()) for n in attention)
    capacity = sum(float(p.double().sum()) for n,p in base.items() if n not in attention)
    if capacity <= 0 or budget > capacity:
        raise ValueError(f'Cannot match budget {budget} with non-attention capacity {capacity}')
    fraction = budget / capacity
    off = {n: torch.zeros_like(p) if n in attention else p for n,p in base.items()}
    elsewhere = {n: p if n in attention else p*(1-fraction) for n,p in base.items()}
    def keep_count(masks): return sum(float(p.double().sum()) for p in masks.values())
    assert abs(keep_count(off)-keep_count(elsewhere)) < max(1e-3, keep_count(base)*1e-6)
    return {'baseline':base,'attention_off':off,'matched_elsewhere':elsewhere}, budget


def mc_forward(self, x):
    return F.linear(x, self._pathway_weight, self.mean_bias)


def bias_only_forward(self, values, keys, query, mask=None):
    """Exact shortcut only for a zero output weight matrix; keep the bias."""
    bias = self.out_projection.mean_bias
    shape = (*query.shape[:-1], self.dim)
    return query.new_zeros(shape) if bias is None else bias.expand(shape)


def check_bypass(model, x):
    """Assert equivalence of the forced-zero forward with a real skipped branch."""
    baseline = model(x)
    originals = [b.self_attn.forward for b in model.encoder]
    try:
        for b in model.encoder:
            b.self_attn.forward = MethodType(bias_only_forward, b.self_attn)
        simplified = model(x)
    finally:
        for b, f in zip(model.encoder, originals): b.self_attn.forward = f
    diff = float((baseline-simplified).abs().max())
    torch.testing.assert_close(baseline, simplified, atol=1e-6, rtol=1e-5)
    return diff


def metrics(probs, votes, labels):
    """Paper modal-MC accuracy plus proper probability scores on validation."""
    y = np.asarray(labels, dtype=np.int64)
    out = multiclass_calibration_metrics(probs, y, n_bins=15)
    out['accuracy'] = float(np.mean(votes.argmax(axis=1) == y))
    out['mean_prob_accuracy'] = float(np.mean(probs.argmax(axis=1) == y))
    out['nll'] = float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-15, 1)).mean())
    out['mean_confidence'] = float(probs.max(axis=1).mean())
    out['confidence_minus_accuracy'] = out['mean_confidence']-out['mean_prob_accuracy']
    return out


@torch.no_grad()
def evaluate(model, x, y, n_mc, chunk_size, mc_seed, conditions=CONDITIONS):
    """Stream paired Monte Carlo draws; no GPU sharing, no checkpoint mutation."""
    device = next(model.parameters()).device
    layers = linear_layers(model)
    masks, budget = intervention_masks(model)
    n, c = len(y), model.num_classes
    probs = {k: np.zeros((n,c), dtype=np.float64) for k in conditions}
    votes = {k: np.zeros((n,c), dtype=np.int32) for k in conditions}
    stds = {name: torch.exp(mod.log_std_weight) for name,mod in layers}
    original = [mod.forward for _,mod in layers]
    gen = torch.Generator(device=device).manual_seed(mc_seed)
    bypass_max = None
    baseline_bypass_max = None
    start = time.perf_counter()
    try:
        for _, mod in layers: mod.forward = MethodType(mc_forward, mod)
        for draw in range(n_mc):
            # Common random numbers: identical Gaussian weights and uniforms.
            sampled = {name: mod.mean_weight + stds[name]*torch.randn(mod.mean_weight.shape, device=device, generator=gen) for name,mod in layers}
            uniforms = {name: torch.rand(mod.mean_weight.shape, device=device, generator=gen) for name,mod in layers}
            for condition in conditions:
                for name, mod in layers:
                    mod._pathway_weight = sampled[name]*(uniforms[name] < masks[condition][name])
                if condition == 'attention_off' and draw == 0:
                    bypass_max = check_bypass(model, x[:min(chunk_size,16)].to(device))
                # Check an unchanged posterior draw when it already has exactly
                # zero sampled output matrices. Do not call near-zero exact.
                if condition == 'baseline' and baseline_bypass_max is None and all(
                    torch.count_nonzero(mod._pathway_weight).item()==0
                    for name,mod in layers if is_attention_output(name)):
                    baseline_bypass_max = check_bypass(model, x[:min(chunk_size,16)].to(device))
                for a in range(0,n,chunk_size):
                    b = min(a+chunk_size,n)
                    probability = model(x[a:b].to(device)).softmax(dim=1).cpu().numpy()
                    if not np.isfinite(probability).all(): raise FloatingPointError('Nonfinite predictions')
                    probs[condition][a:b] += probability
                    votes[condition][np.arange(a,b), probability.argmax(axis=1)] += 1
            if (draw+1)%20==0:
                print(f'  posterior draws {draw+1}/{n_mc}',flush=True)
    finally:
        for (_,mod), f in zip(layers,original):
            mod.forward=f
            if hasattr(mod,'_pathway_weight'): del mod._pathway_weight
    total=sum(p.numel() for p in masks['baseline'].values())
    rows=[]
    for condition in conditions:
        probs[condition] /= n_mc
        row = metrics(probs[condition],votes[condition],y.numpy())
        row.update(condition=condition, validation_n=n, n_mc=n_mc, mc_seed=mc_seed,
                   expected_dropped_pct=100*(1-sum(float(p.double().sum()) for p in masks[condition].values())/total),
                   extra_attention_drop_budget=budget, exact_bypass_max_abs_logit_error=bypass_max,
                   baseline_zero_draw_bypass_max_abs_logit_error=baseline_bypass_max,
                   elapsed_all_conditions_sec=time.perf_counter()-start)
        zero_log_probability=0.0
        for name,p in masks[condition].items():
            if is_attention_output(name):
                row[name+'_drop_pct']=100*(1-float(p.double().mean()))
                row[name+'_expected_retained']=float(p.double().sum())
                log_zero=float(torch.log1p(-p.double()).sum())
                row[name+'_prob_all_dropped']=float(np.exp(log_zero))
                zero_log_probability+=log_zero
        row['prob_both_attention_outputs_all_dropped']=float(np.exp(zero_log_probability))
        rows.append(row)
    return rows,probs,votes


def write_evaluation(out, rows, probs, votes, labels, indices, metadata):
    out.mkdir(parents=True, exist_ok=False)
    rows=[{**metadata,**r} for r in rows]
    with (out/'metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader(); writer.writerows(rows)
    np.savez_compressed(out/'validation_predictions.npz', labels=labels.numpy(), indices=indices,
                        **{'prob_'+k:v for k,v in probs.items()},**{'votes_'+k:v for k,v in votes.items()})
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2,sort_keys=True)+'\n')
