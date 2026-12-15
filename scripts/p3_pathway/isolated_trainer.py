"""Verified, process-local amendments to the archived trainer. Never write its source.

The unchanged source is imported as a second module; the three exact replacements
below are the entire training intervention. No existing trainer file is patched.
"""
from __future__ import annotations
import hashlib
import types
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'main/VisionTransformer_Trainer.py'
EXPECTED_SHA256 = '44ef0b23d0b555f8d1191c4e2f4693ef6538374397aa6ce4ba38c9d647f0becf'


def normalize_field(field, squared_transposed, epsilon):
    """Column-normalized weights, then normalize their aggregate per input.

    squared_transposed[i,k] is the squared weight from i to k (QKV combined
    where applicable). The original coupling uses denominator sum_i w_ki^2+eps.
    A node with no nonzero outgoing weights contributes zero.
    """
    omega = squared_transposed / (squared_transposed.sum(dim=0, keepdim=True) + epsilon)
    mass = omega.sum(dim=1).unsqueeze(0)
    safe = torch.where(mass > 0, mass, torch.ones_like(mass))
    return torch.where(mass > 0, field / safe, torch.zeros_like(field))


def replace_once(source, old, new):
    """Fail closed rather than guessing a patch location."""
    if source.count(old) != 1:
        raise RuntimeError(f'Expected exactly one source match: {old!r}')
    return source.replace(old, new, 1)


def make_trainer_module():
    raw = SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != EXPECTED_SHA256:
        raise RuntimeError('Trainer source differs from the supplied Falcon archive. Stop; do not change the hash blindly.')
    text = raw.decode('utf-8')
    # Edit 1: make the MLP expansion ratio explicit (default remains 16).
    text = replace_once(text,
        '                depth=self.args.depth,\n                dropout=initial_dropout,',
        '                depth=self.args.depth,\n                mlp_ratio=getattr(self.args, "pathway_mlp_ratio", 16),\n                dropout=initial_dropout,')
    # Edit 2: optional aggregate normalization, before the sign is applied.
    # The Q/K/V branch has one combined denominator, exactly as in the source.
    text = replace_once(text,
        '                                structural_field = scale_structural_field(structural_field, structural_arm)',
        '''                                if getattr(self.args, "pathway_normalize", False):
                                    if 'query' in layer_names:
                                        squared_transposed = sum((attention_triplet[k]**2).t() for k in ('value', 'key', 'query'))
                                    else:
                                        squared_transposed = (layer.mean_weight**2).t()
                                    structural_field = pathway_normalize_field(structural_field, squared_transposed, epsilon)
                                structural_field = scale_structural_field(structural_field, structural_arm)''')
    # Edit 3: force output drop probabilities before applying AND recording them.
    # The pilot remains unchanged. The Ising phase still uses the original BBB
    # sampling (zero-centered Gaussian for dropped weights), not hard-zero training.
    text = replace_once(text,
        '                                L_minus_1_dropout_probs = L_minus_1_dropout_probs.detach()\n                                mask_list.append(L_minus_1_dropout_probs.t())',
        '''                                if getattr(self.args, "pathway_force_attention_drop", False) and next_layer_path.endswith('.self_attn.out_projection'):
                                    L_minus_1_dropout_probs = torch.ones_like(L_minus_1_dropout_probs)
                                L_minus_1_dropout_probs = L_minus_1_dropout_probs.detach()
                                mask_list.append(L_minus_1_dropout_probs.t())''')
    module = types.ModuleType('p3_isolated_pathway_trainer')
    module.__file__ = str(SOURCE)
    module.pathway_normalize_field = normalize_field
    exec(compile(text, str(SOURCE), 'exec'), module.__dict__)
    return module
