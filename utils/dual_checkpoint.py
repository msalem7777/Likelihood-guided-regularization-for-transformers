"""Inference checkpoints: score and save the same joint weights/masks.

Do not mutate the training mask history or consume test observations here.
The prediction mask is the mean of the last <=100 per-minibatch masks at
that epoch's end. The live training masks are restored after validation.
"""
from contextlib import contextmanager
from pathlib import Path
import math
import os
import torch
from transformer_layers.bbb_linear import BBBLinear


def prediction_masks(trainer):
    """Return CPU probability tensors, keyed by Bayesian layer name."""
    if not trainer.args.ising_epochs or trainer.current_epoch == 'pilot':
        return {}
    model = trainer.models[0]
    names = {name: mod for name, mod in model.named_modules() if isinstance(mod, BBBLinear)}
    if set(names) != set(trainer._mask_history):
        raise RuntimeError('Incomplete Ising mask history')
    masks = {}
    for name, mod in names.items():
        hist = trainer._mask_history[name]
        if not 1 <= len(hist) <= 100:
            raise RuntimeError(f'Invalid history length: {name}')
        p = torch.stack(hist).mean(0).detach().cpu()
        if p.shape != mod.mean_weight.shape or not torch.isfinite(p).all() or (p < 0).any() or (p > 1).any():
            raise RuntimeError(f'Invalid prediction mask: {name}')
        masks[name] = p
    return masks


@contextmanager
def use_prediction_masks(model, masks):
    """Use prediction probabilities temporarily; restore live references."""
    old = []
    try:
        for name, p in masks.items():
            mod = model.get_submodule(name)
            old.append((mod, mod.custom_mask_prob))
            mod.apply_custom_dropout_prob(p.to(mod.mean_weight.device))
        yield
    finally:
        for mod, p in old:
            mod.custom_mask_prob = p


def save_snapshot(path, model, masks, epoch, phase, loss):
    """Save a self-contained fitted inference state, not optimizer-resume state."""
    # The historical trainer may register a frozen mask at the final epoch's
    # first minibatch. Store our explicitly scored masks separately instead.
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
             if not k.endswith('.avg_dropout_mask')}
    data = dict(model_state=state, prediction_masks={k: v.clone() for k,v in masks.items()},
                epoch=int(epoch), phase=str(phase), validation_loss=float(loss))
    tmp = path.with_suffix('.tmp')
    torch.save(data, tmp)
    os.replace(tmp, path)


def restore_snapshot(trainer, path):
    """Restore precisely the state scored at validation, for deterministic/MC prediction."""
    data = torch.load(path, map_location='cpu', weights_only=True)
    model = trainer.models[0]
    for mod in model.modules():
        if isinstance(mod, BBBLinear):
            if 'avg_dropout_mask' in mod._buffers:
                delattr(mod, 'avg_dropout_mask')
            mod.custom_mask_prob = None
    model.load_state_dict(data['model_state'], strict=True)
    masks = data['prediction_masks']
    names = {n for n,m in model.named_modules() if isinstance(m, BBBLinear)}
    if trainer.args.ising_epochs and set(masks) != names:
        raise RuntimeError('Checkpoint missing Ising prediction masks')
    if not trainer.args.ising_epochs and masks:
        raise RuntimeError('Unexpected masks in comparator checkpoint')
    for name, p in masks.items():
        mod = model.get_submodule(name)
        if p.shape != mod.mean_weight.shape or not torch.isfinite(p).all() or (p < 0).any() or (p > 1).any():
            raise RuntimeError(f'Bad saved mask {name}')
        mod.register_buffer('avg_dropout_mask', p.to(mod.mean_weight.device))
        mod.apply_custom_dropout_prob(mod.avg_dropout_mask)
    trainer.set_current_phase(data['phase'])
    model.eval()
    # Only metadata returned: do not keep a redundant CPU state in memory.
    return {k:data[k] for k in ('epoch','phase','validation_loss')}


class DualCheckpoint:
    """Keep latest minimum validation loss (ties go to later epoch) and final state."""
    def __init__(self, trainer):
        if len(trainer.models) != 1 or trainer.args.use_multi_gpu:
            raise ValueError('Final campaign requires one non-DataParallel model')
        self.trainer = trainer
        self.directory = Path(trainer.args.checkpoints)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.best = math.inf
        self.history = []
        self.total_epochs = trainer.args.train_epochs + trainer.args.ising_epochs + trainer.args.addtl_ft

    def observe(self, epoch, phase, train_loss, vali_loader, criterion):
        """Validate without penalties, save only eligible checkpoints, never stop training."""
        trainer = self.trainer
        model = trainer.models[0]
        masks = prediction_masks(trainer)
        with use_prediction_masks(model, masks):
            loss = float(trainer.vali(vali_loader, criterion, model))
        if not math.isfinite(loss) or not math.isfinite(float(train_loss)):
            raise FloatingPointError('Nonfinite loss')
        eligible = not trainer.args.ising_epochs or phase != 'pilot'
        improved = eligible and loss <= self.best
        if improved:
            save_snapshot(self.directory/'best_validation.pth', model, masks, epoch, phase, loss)
            self.best = loss
        if epoch == self.total_epochs:
            if not eligible:
                raise RuntimeError('Final checkpoint not eligible')
            save_snapshot(self.directory/'final_epoch.pth', model, masks, epoch, phase, loss)
        self.history.append(dict(epoch=epoch, phase=phase, train_loss=float(train_loss),
                                 validation_loss=loss, eligible=eligible, saved_best=improved))
        return loss
