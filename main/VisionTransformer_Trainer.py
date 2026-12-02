#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F  
import functools
import gc
import time
import random
from collections import defaultdict
from itertools import product
from torch.nn import DataParallel
from scipy.stats import mode, entropy
from torch.utils.data import DataLoader
from transformer_layers.bbb_ViT import VisionTransformerWithBBB
from transformer_layers.bbb_linear import BBBLinear
from transformer_layers.sparse_vd_linear import SparseVDLinear
from data_loader.dataloader_master import To3Channels, get_vit_dataloaders
from utils.early_stopping import EarlyStopping
from utils.ising_structure import (
    expected_mask_sparsity, scale_structural_field, structural_multiplier,
)
from utils.learning_rate import adjust_learning_rate
from utils.metrics import metric, MAE, MSE, RMSE, MAPE, MSPE, LGLOSS, ACCRCY, multiclass_calibration_metrics
from utils.sparse_vd import (
    set_optimizer_learning_rate,
    sparse_vd_kl_weight,
    sparse_vd_learning_rate,
)

# Full float32 matmul precision: disable TF32 so results are bit-comparable
# across GPU generations and with CPU reference computations.
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def _final_layer_grouped_keep_prob(final_layer, device):
    """Return posterior keep probability for each grouped final-layer coordinate.

    The final classification layer uses one Bernoulli mask coordinate per input
    feature d.  The same length-D mask is shared across all C class logits.
    BBBLinear may store the corresponding dropout probabilities as a replicated
    (C, D) tensor, so collapse that storage back to the underlying (D,) vector.
    """
    D = final_layer.mean_weight.shape[1]

    if final_layer.custom_mask_prob is None:
        drop_prob = torch.full(
            (D,),
            float(final_layer.p),
            device=device,
            dtype=final_layer.mean_weight.dtype,
        )
    else:
        stored_drop_prob = final_layer.custom_mask_prob.detach().to(
            device=device,
            dtype=final_layer.mean_weight.dtype,
        )
        if stored_drop_prob.ndim == 1:
            if stored_drop_prob.shape[0] != D:
                raise ValueError(
                    "Final-layer 1D dropout probability has unexpected shape: "
                    f"{tuple(stored_drop_prob.shape)}; expected ({D},)."
                )
            drop_prob = stored_drop_prob
        elif stored_drop_prob.ndim == 2:
            if stored_drop_prob.shape[1] != D:
                raise ValueError(
                    "Final-layer 2D dropout probability has unexpected shape: "
                    f"{tuple(stored_drop_prob.shape)}; expected (*, {D})."
                )
            drop_prob = stored_drop_prob.mean(dim=0)
        else:
            raise ValueError(
                "Final-layer dropout probability must be 1D or 2D; got "
                f"shape {tuple(stored_drop_prob.shape)}."
            )

    if not torch.all(torch.isfinite(drop_prob)):
        raise RuntimeError(
            "Final-layer posterior dropout probabilities contain NaNs or Infs."
        )
    if torch.any(drop_prob < 0) or torch.any(drop_prob > 1):
        raise RuntimeError(
            "Final-layer posterior dropout probabilities must lie in [0, 1]."
        )
    return 1.0 - drop_prob


def _final_layer_full_keep_prob(final_layer, device):
    """Return one posterior keep probability per final-layer weight.

    In full mode the final classification layer has one Bernoulli selection
    variable for every class-specific connection:

        xi[c, d] ~ Bernoulli(pi[c, d])

    where final_layer.mean_weight has shape (C, D).

    A legacy/grouped run may have stored only a length-D probability vector.
    In that case we expand it across classes so an old checkpoint can still
    initialize the full mode. Once full-mode updates begin, the stored
    probability matrix is naturally (C, D).
    """
    C, D = final_layer.mean_weight.shape

    if final_layer.custom_mask_prob is None:
        drop_prob = torch.full(
            (C, D),
            float(final_layer.p),
            device=device,
            dtype=final_layer.mean_weight.dtype,
        )
    else:
        stored_drop_prob = final_layer.custom_mask_prob.detach().to(
            device=device,
            dtype=final_layer.mean_weight.dtype,
        )

        if stored_drop_prob.ndim == 1:
            if stored_drop_prob.shape[0] != D:
                raise ValueError(
                    "Final-layer 1D dropout probability has unexpected shape: "
                    f"{tuple(stored_drop_prob.shape)}; expected ({D},)."
                )
            drop_prob = stored_drop_prob.unsqueeze(0).expand(C, D).clone()

        elif stored_drop_prob.ndim == 2:
            if stored_drop_prob.shape != (C, D):
                raise ValueError(
                    "Final-layer 2D dropout probability has unexpected shape: "
                    f"{tuple(stored_drop_prob.shape)}; expected ({C}, {D})."
                )
            drop_prob = stored_drop_prob

        else:
            raise ValueError(
                "Final-layer dropout probability must be 1D or 2D; got "
                f"shape {tuple(stored_drop_prob.shape)}."
            )

    if not torch.all(torch.isfinite(drop_prob)):
        raise RuntimeError(
            "Final-layer posterior dropout probabilities contain NaNs or Infs."
        )
    if torch.any(drop_prob < 0) or torch.any(drop_prob > 1):
        raise RuntimeError(
            "Final-layer posterior dropout probabilities must lie in [0, 1]."
        )

    return 1.0 - drop_prob


def all_binary_masks_for_all_d(D, S, device, keep_prob):
    """Return paired grouped masks with non-tested coordinates sampled from q(xi).

    Returns
    -------
    masks_keep_all : (D, S, D)
        Slice d forces coordinate d to one.
    masks_drop_all : (D, S, D)
        Same draws as masks_keep_all outside d, with d forced to zero.
    """
    if keep_prob.shape != (D,):
        raise ValueError(
            f"keep_prob must have shape ({D},), got {tuple(keep_prob.shape)}."
        )

    posterior_keep = keep_prob.view(1, 1, D).expand(D, S, D)
    masks_keep_all = torch.bernoulli(posterior_keep)
    d_idx = torch.arange(D, device=device)
    masks_keep_all[d_idx, :, d_idx] = 1.0

    masks_drop_all = masks_keep_all.clone()
    masks_drop_all[d_idx, :, d_idx] = 0.0
    return masks_keep_all, masks_drop_all


def sample_full_final_layer_masks(C, D, S, device, keep_prob):
    """Sample S complete C x D final-layer masks from the current posterior.

    The same sampled states are reused as common random numbers for every
    candidate keep/drop comparison. We do not materialize a separate full
    C x D mask for every candidate weight, which would scale quadratically
    in the number of final-layer connections.
    """
    if keep_prob.shape != (C, D):
        raise ValueError(
            f"keep_prob must have shape ({C}, {D}), "
            f"got {tuple(keep_prob.shape)}."
        )

    posterior_keep = keep_prob.unsqueeze(0).expand(S, C, D)
    return torch.bernoulli(posterior_keep)


def fast_compute_weight_dropout(
    final_layer,
    activations,
    targets,
    dropconnect_delta=0.5,
    epsilon=1e-9,
    *,
    use_penalties=False,
    full_criterion=None,
    masks_keep_all=None,
    masks_drop_all=None,
    full_masks=None,
    mc_samples=128,
    debug_checks=False,
    prior_variance=None,
    train_len=None,
    final_layer_mask_mode="full",
    candidate_chunk_size=64,
):

    """
    Computes dropout probabilities for all weights in final linear layer
    by simulating zeroing each weight, all in parallel.
    """
    with torch.no_grad():
        W = final_layer.mean_weight           # (C, D)
        A = activations                               # (B, D)
        B, D = A.shape
        C = W.shape[0]

        # Preserve the paper implementation's unconditional validity checks.
        # These fail at the source of an invalid probability rather than
        # allowing a later Bernoulli draw to fail with an opaque CUDA error.
        assert torch.all(torch.isfinite(W)), "NaNs/Infs in final_layer.mean_weight"
        assert torch.all(torch.isfinite(A)), "NaNs/Infs in activations"
        assert torch.all(targets >= 0) and torch.all(targets < C), "Invalid target values"

        logits = A @ W.T                              # (B, C)

        if use_penalties and full_criterion is not None:
            # one scalar total (includes penalties) – not recommended
            loss_orig = -full_criterion(logits, targets).repeat(len(targets)) # (B,)
        else:
            # per-example CE, *no penalties* (recommended)
            loss_orig = -F.cross_entropy(logits, targets, reduction='none')  # (B,)
        # ------------------------------------------------------------------
        # Final-layer mask granularity.
        #
        # "full" (default): one Bernoulli variable xi[c,d] per output weight.
        # "grouped": historical one-coordinate-per-column likelihood update.
        #
        # The final layer has no downstream Ising structural field in either
        # mode. Its posterior mask logits use only the baseline, direct
        # likelihood contrast, and Gaussian KL contrast.
        # ------------------------------------------------------------------
        final_layer_mask_mode = str(final_layer_mask_mode).strip().lower()

        if final_layer_mask_mode not in {"full", "grouped"}:
            raise ValueError(
                "final_layer_mask_mode must be either 'full' or 'grouped'; "
                f"got {final_layer_mask_mode!r}."
            )

        if (
            prior_variance is None
            or not np.isfinite(prior_variance)
            or prior_variance <= 0
        ):
            raise ValueError(
                "fast_compute_weight_dropout requires a positive finite "
                "prior_variance."
            )

        if train_len is None or not np.isfinite(train_len) or train_len <= 0:
            raise ValueError(
                "fast_compute_weight_dropout requires a positive finite "
                "train_len."
            )

        delta_term = np.log(dropconnect_delta / (1 - dropconnect_delta))

        if final_layer_mask_mode == "grouped":
            # Historical grouped final-layer update.
            if masks_keep_all is None or masks_drop_all is None:
                keep_prob = _final_layer_grouped_keep_prob(
                    final_layer,
                    A.device,
                )
                masks_keep_all, masks_drop_all = all_binary_masks_for_all_d(
                    D,
                    S=mc_samples,
                    device=A.device,
                    keep_prob=keep_prob,
                )

            if masks_keep_all.ndim != 3:
                raise ValueError(
                    "Grouped final-layer keep masks must have shape (D, M, D)."
                )
            if masks_drop_all.shape != masks_keep_all.shape:
                raise ValueError(
                    "Grouped keep/drop mask tensors must have identical shapes."
                )
            if masks_keep_all.shape[0] != D or masks_keep_all.shape[2] != D:
                raise ValueError(
                    "Grouped final-layer masks have unexpected shape: "
                    f"{tuple(masks_keep_all.shape)}; expected (D, M, D) "
                    f"with D={D}."
                )

            M = masks_keep_all.shape[1]

            # Z[b,c,k] stores coordinate k's contribution to class c.
            Z = A.unsqueeze(1) * W.unsqueeze(0)  # (B, C, D)

            masks_keep_flat = masks_keep_all.reshape(D * M, D)
            logits_keep = (
                Z.reshape(B * C, D) @ masks_keep_flat.T
            ).view(B, C, D, M).permute(0, 2, 3, 1)  # (B, D, M, C)

            tested_coordinate_contribution = (
                Z.permute(0, 2, 1).unsqueeze(2)
            )  # (B, D, 1, C)
            logits_drop = logits_keep - tested_coordinate_contribution

            if debug_checks:
                diagonal_indices = torch.arange(D, device=A.device)

                keep_diagonal = masks_keep_all[
                    diagonal_indices, :, diagonal_indices
                ]
                drop_diagonal = masks_drop_all[
                    diagonal_indices, :, diagonal_indices
                ]

                assert torch.all(keep_diagonal == 1.0), (
                    "Each grouped keep mask must force its tested coordinate "
                    "to one."
                )
                assert torch.all(drop_diagonal == 0.0), (
                    "Each grouped drop mask must force its tested coordinate "
                    "to zero."
                )

                mask_difference = masks_keep_all - masks_drop_all
                expected_difference = torch.zeros_like(mask_difference)
                expected_difference[
                    diagonal_indices, :, diagonal_indices
                ] = 1.0

                assert torch.equal(mask_difference, expected_difference), (
                    "Grouped paired masks must be identical outside the "
                    "tested coordinate."
                )

            targets_flat = (
                targets.view(B, 1, 1)
                .expand(-1, D, M)
                .reshape(-1)
            )

            loss_keep = -F.cross_entropy(
                logits_keep.reshape(-1, C),
                targets_flat,
                reduction="none",
            ).view(B, D, M)

            loss_drop = -F.cross_entropy(
                logits_drop.reshape(-1, C),
                targets_flat,
                reduction="none",
            ).view(B, D, M)

            delta = (loss_keep - loss_drop).mean(dim=0).mean(dim=1)  # (D,)
            loss_diff = delta.unsqueeze(0).expand(C, D)

            grouped_delta_kl = (
                W.square().sum(dim=0)
                / (2.0 * prior_variance * train_len)
            )  # (D,)

            logits_out = (
                -loss_diff
                + delta_term
                + grouped_delta_kl.unsqueeze(0)
            )

        else:
            # Full C x D final-layer update.
            if full_masks is None:
                keep_prob = _final_layer_full_keep_prob(
                    final_layer,
                    A.device,
                )
                full_masks = sample_full_final_layer_masks(
                    C=C,
                    D=D,
                    S=mc_samples,
                    device=A.device,
                    keep_prob=keep_prob,
                )

            if full_masks.ndim != 3:
                raise ValueError(
                    "Full final-layer masks must have shape (M, C, D)."
                )
            if full_masks.shape[1:] != (C, D):
                raise ValueError(
                    "Full final-layer masks have unexpected shape: "
                    f"{tuple(full_masks.shape)}; expected (M, {C}, {D})."
                )
            if not torch.all(torch.isfinite(full_masks)):
                raise RuntimeError(
                    "Full final-layer masks contain NaNs or Infs."
                )
            if torch.any(full_masks < 0) or torch.any(full_masks > 1):
                raise RuntimeError(
                    "Full final-layer masks must contain Bernoulli states "
                    "in [0, 1]."
                )

            M = full_masks.shape[0]

            candidate_chunk_size = int(candidate_chunk_size)
            if candidate_chunk_size <= 0:
                raise ValueError(
                    "candidate_chunk_size must be a positive integer."
                )

            # Compute all M complete sampled posterior logits once.
            masked_weights = W.unsqueeze(0) * full_masks  # (M, C, D)
            logits_base = torch.einsum(
                "bd,mcd->bmc",
                A,
                masked_weights,
            )  # (B, M, C)

            candidate_classes = torch.arange(
                C,
                device=A.device,
            ).repeat_interleave(D)
            candidate_features = torch.arange(
                D,
                device=A.device,
            ).repeat(C)

            num_candidates = C * D
            delta_flat = torch.empty(
                num_candidates,
                device=A.device,
                dtype=W.dtype,
            )

            for start_idx in range(
                0,
                num_candidates,
                candidate_chunk_size,
            ):
                end_idx = min(
                    start_idx + candidate_chunk_size,
                    num_candidates,
                )

                c_idx = candidate_classes[start_idx:end_idx]
                d_idx = candidate_features[start_idx:end_idx]
                K = end_idx - start_idx

                # Current sampled state of each tested connection.
                base_state = full_masks[:, c_idx, d_idx]  # (M, K)

                # Contribution of candidate (c,d) to class-c logit.
                contribution = (
                    A[:, d_idx]
                    * W[c_idx, d_idx].unsqueeze(0)
                )  # (B, K)

                base_tested_logits = logits_base[:, :, c_idx]  # (B, M, K)

                # Force tested xi[c,d] to one or zero while preserving all
                # other sampled mask coordinates exactly.
                keep_tested_logits = (
                    base_tested_logits
                    + (1.0 - base_state).unsqueeze(0)
                    * contribution.unsqueeze(1)
                )
                drop_tested_logits = (
                    base_tested_logits
                    - base_state.unsqueeze(0)
                    * contribution.unsqueeze(1)
                )

                scatter_index = (
                    c_idx.view(1, 1, K, 1)
                    .expand(B, M, K, 1)
                )

                targets_candidate = (
                    targets.view(B, 1, 1)
                    .expand(B, M, K)
                    .reshape(-1)
                )

                # KEEP likelihood.
                logits_candidate = (
                    logits_base.unsqueeze(2)
                    .expand(B, M, K, C)
                    .clone()
                )
                logits_candidate.scatter_(
                    dim=-1,
                    index=scatter_index,
                    src=keep_tested_logits.unsqueeze(-1),
                )
                log_likelihood_keep = -F.cross_entropy(
                    logits_candidate.reshape(-1, C),
                    targets_candidate,
                    reduction="none",
                ).view(B, M, K)
                del logits_candidate

                # DROP likelihood.
                logits_candidate = (
                    logits_base.unsqueeze(2)
                    .expand(B, M, K, C)
                    .clone()
                )
                logits_candidate.scatter_(
                    dim=-1,
                    index=scatter_index,
                    src=drop_tested_logits.unsqueeze(-1),
                )
                log_likelihood_drop = -F.cross_entropy(
                    logits_candidate.reshape(-1, C),
                    targets_candidate,
                    reduction="none",
                ).view(B, M, K)
                del logits_candidate

                delta_flat[start_idx:end_idx] = (
                    log_likelihood_keep
                    - log_likelihood_drop
                ).mean(dim=(0, 1))

            loss_diff = delta_flat.view(C, D)

            # Per-connection retained-minus-dropped Gaussian KL:
            #
            #   Delta K[c,d] / N
            #     = m[c,d]^2 / (2 sigma_prior^2 N)
            delta_kl = (
                W.square()
                / (2.0 * prior_variance * train_len)
            )

            # Function returns DROP probabilities.
            logits_out = (
                -loss_diff
                + delta_term
                + delta_kl
            )
        logits_out = torch.nan_to_num(logits_out, nan=0.0, posinf=20.0, neginf=-20.0)  # stabilize

        dropout_prob = torch.sigmoid(logits_out)

        # Final clamping and diagnostics
        dropout_prob = torch.clamp(dropout_prob, min=epsilon, max=1 - epsilon)

        if not torch.all(torch.isfinite(dropout_prob)):
            nan_rows = ~torch.isfinite(dropout_prob).all(dim=1)
            print("🔥 NaNs in dropout_prob at class indices:", torch.where(nan_rows)[0])
            print("Dropout row sample:", dropout_prob[nan_rows])
            dropout_prob = torch.nan_to_num(dropout_prob, nan=1.0, posinf=1.0, neginf=0.0)

        # dropout_prob = 1 - 1 / (1 + torch.exp(-2 * (0.5 * loss_diff) + delta_term + epsilon))  # (C, D)

        return dropout_prob.detach()


def smoke_test_final_layer_mask_modes(device=None):
    """Smoke-test full C x D and legacy grouped final-layer updates.

    Zero activations make every retained-vs-dropped likelihood difference
    exactly zero. Therefore the expected probabilities are analytically known
    from the Gaussian KL term alone.
    """

    class _DummyFinalLayer:
        def __init__(self, mean_weight):
            self.mean_weight = mean_weight
            self.custom_mask_prob = None
            self.p = 0.25

    if device is None:
        device = torch.device("cpu")
    else:
        device = torch.device(device)

    torch.manual_seed(12345)

    C, D, B = 3, 4, 2

    W = torch.tensor(
        [
            [0.10, 0.20, 0.30, 0.40],
            [0.50, 0.60, 0.70, 0.80],
            [0.90, 1.00, 1.10, 1.20],
        ],
        dtype=torch.float32,
        device=device,
    )

    final_layer = _DummyFinalLayer(W)
    A = torch.zeros(B, D, dtype=torch.float32, device=device)
    targets = torch.tensor([0, 2], dtype=torch.long, device=device)

    prior_variance = 2.5
    train_len = 10
    dropconnect_delta = 0.5

    full_prob = fast_compute_weight_dropout(
        final_layer=final_layer,
        activations=A,
        targets=targets,
        dropconnect_delta=dropconnect_delta,
        mc_samples=8,
        prior_variance=prior_variance,
        train_len=train_len,
        final_layer_mask_mode="full",
        candidate_chunk_size=3,
    )

    expected_full_prob = torch.sigmoid(
        W.square() / (2.0 * prior_variance * train_len)
    )

    assert full_prob.shape == (C, D)
    assert torch.allclose(
        full_prob,
        expected_full_prob,
        atol=1e-6,
        rtol=1e-6,
    ), "Full-mode per-weight KL smoke test failed."

    grouped_prob = fast_compute_weight_dropout(
        final_layer=final_layer,
        activations=A,
        targets=targets,
        dropconnect_delta=dropconnect_delta,
        mc_samples=8,
        prior_variance=prior_variance,
        train_len=train_len,
        final_layer_mask_mode="grouped",
    )

    expected_grouped_prob = torch.sigmoid(
        W.square().sum(dim=0)
        / (2.0 * prior_variance * train_len)
    ).unsqueeze(0).expand(C, D)

    assert grouped_prob.shape == (C, D)
    assert torch.allclose(
        grouped_prob,
        expected_grouped_prob,
        atol=1e-6,
        rtol=1e-6,
    ), "Grouped column-KL smoke test failed."
    assert torch.equal(grouped_prob[0], grouped_prob[1])
    assert torch.equal(grouped_prob[1], grouped_prob[2])

    try:
        fast_compute_weight_dropout(
            final_layer=final_layer,
            activations=A,
            targets=targets,
            prior_variance=prior_variance,
            train_len=train_len,
            final_layer_mask_mode="invalid",
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid final_layer_mask_mode was accepted.")

    print("PASS: final-layer mask smoke tests (full CxD + grouped).")


def exact_hessian_diag(loss, param, block_size=1024):
    """
    Exact diagonal of the Hessian of `loss` w.r.t. `param`, computed via
    batched Hessian-vector products against one-hot basis blocks.
    Identical values to the per-element double-backward loop, with
    ~numel/block_size graph traversals instead of numel.
    """
    grad1 = torch.autograd.grad(loss, param, create_graph=True)[0]
    g1_flat = grad1.reshape(-1)
    n = g1_flat.numel()
    diag = torch.empty(n, device=g1_flat.device, dtype=g1_flat.dtype)

    for start in range(0, n, block_size):
        end = min(start + block_size, n)
        b = end - start
        # One-hot basis block: (b, n)
        basis = torch.zeros(b, n, device=g1_flat.device, dtype=g1_flat.dtype)
        basis[torch.arange(b, device=g1_flat.device), torch.arange(start, end, device=g1_flat.device)] = 1.0
        # Batched HVPs: rows of the Hessian for indices [start, end)
        grad2 = torch.autograd.grad(
            g1_flat, param, grad_outputs=basis,
            retain_graph=True, is_grads_batched=True,
        )[0].reshape(b, -1)
        # Diagonal entries of those rows
        diag[start:end] = grad2[torch.arange(b, device=g1_flat.device), torch.arange(start, end, device=g1_flat.device)]

    return diag.view_as(param)

# DEPRECATED #

# def compute_diag_hessian_element(idx, grad1_flat, param, device):
#     grad2 = torch.autograd.grad(
#         grad1_flat[idx], param, retain_graph=True
#     )[0]
#     return grad2.view(-1)[idx].item()

class VisionTransformerTrainer:

    def __init__(self, args):
        self.args = args
        self.device = self._acquire_device()
        self.models = self._build_model()
        self.models = [model.to(self.device) for model in self.models]      # Move each model to the appropriate device
        self.current_epoch = 'pilot'                                        # Initialize epoch tracker
        self._init_run_stats()          # Experiment results tracking
        self._dataloader_cache = {}     # batch_size -> dataloaders dict; built once, reused
        
    def set_current_phase(self, phase):
        """
        Update the current epoch/phase for the model.
        """
        self.current_epoch = phase
        print(f"Current phase set to: {self.current_epoch}")

    def _init_run_stats(self):
        """Call once in __init__; prepares a blank container."""
        self._run_stats = {
            "dataset":        None,
            "train_samples":  None,
            "val_samples":    None,
            "test_samples":   None,
            "train_error":    None,   # final-epoch loss (1×M list)
            "val_error":      None,   # final-epoch loss (1×M list)
            "test_error":     None,   # final-epoch loss (1×M list)
            "train_acc":      None,   # 
            "val_acc":        None,   # 
            "test_acc":       None,   # 
            "train_err":      None,   # (100-acc)
            "val_err":        None,
            "test_err":       None,
            "num_parameters": None,
            "ising_expected_dropped":  None,
            "ising_dropped":  None,
            "sparse_vd_dropped": None,
            "sparse_vd_sparsity": None,
            "sparse_vd_final_kl_weight": None,
            "total_potential":  None,
            "pilot_sec": None,
            "ising_sec": None,
            "fine_tuning_sec": None,
            "exact_hessian_sec": None,
            "prior_reference_n": None,
            "prior_reference_weight_decay": None,
            "prior_variance": None,
            "prior_std": None,
            "final_layer_mask_mode": None,
        }

    def get_run_stats(self):
        """
        Call after `.train()`.  Returns a *copy* of the stats dict so
        external code can’t mutate the internal version by accident.
        """
        if not hasattr(self, "_run_stats"):
            raise RuntimeError("Run statistics not initialised; "
                               "make sure .train() has completed.")
        return self._run_stats.copy()

    def _acquire_device(self):
        if self.args.use_gpu:
            device = torch.device(f'cuda:{self.args.gpu}')
            print(f'Using GPU: cuda:{self.args.gpu}')
        else:
            device = torch.device('cpu')
            print('Using CPU')
        return device
   
    def _build_model(self):
        # Build multiple ViT models if specified in args
        models = []
        initial_dropout = 0.0 if self.args.ising_epochs > 0 else self.args.dropout
        is_sparse_vd = getattr(self.args, 'method', None) == 'sparse_vd'

        if is_sparse_vd:
            linear_layer_cls = SparseVDLinear
            linear_layer_kwargs = {
                'threshold': getattr(self.args, 'sparse_vd_threshold', 3.0),
                'log_sigma_init': getattr(self.args, 'sparse_vd_log_sigma_init', -5.0),
                'log_alpha_clip': getattr(self.args, 'sparse_vd_log_alpha_clip', 8.0),
                'train_clip': getattr(self.args, 'sparse_vd_train_clip', False),
            }
        else:
            linear_layer_cls = BBBLinear
            linear_layer_kwargs = {
                'p': getattr(self.args, 'p_bayes', 0.0),
                'posterior_log_std': getattr(self.args, 'posterior_log_std', -4.0),
            }

        for _ in range(self.args.num_models):
            model = VisionTransformerWithBBB(
                img_size=self.args.img_size,
                patch_size=self.args.patch_size,
                num_classes=self.args.num_classes,  # Number of output classes
                embed_dim=self.args.embed_dim,
                num_heads=self.args.num_heads,
                depth=self.args.depth,
                dropout=initial_dropout,
                p_bayes=getattr(self.args, 'p_bayes', 0.0),
                dropconnect_delta=getattr(self.args, 'dropconnect_delta', 0.5),
                posterior_log_std=getattr(self.args, 'posterior_log_std', -4.0),
                device=self.device,
                epoch_tracker=self,  # Pass the instance for epoch tracking
                linear_layer_cls=linear_layer_cls,
                linear_layer_kwargs=linear_layer_kwargs,
            ).float()
    
            if self.args.use_multi_gpu and self.args.use_gpu:
                model = nn.DataParallel(model, device_ids=self.args.device_ids)
            models.append(model)
        return models

    def _get_data(self, flag):
        """
        Fetch the appropriate dataset and dataloader for the specified phase.
    
        Args:
            flag (str): Phase indicator ('train', 'val', 'test').
    
        Returns:
            tuple: (Dataset, DataLoader) for the specified phase.
        """
        args = self.args

        # Build dataloaders once per batch size; reuse on subsequent calls
        cache_key = args.batch_size
        if cache_key not in self._dataloader_cache:
            self._dataloader_cache[cache_key] = get_vit_dataloaders(
                dataset_name=args.dataset,
                data_dir=args.data_path,
                batch_size=args.batch_size,
                val_split=args.val_split,
                test_split=args.test_split,
                image_size=args.img_size,
                num_workers=args.num_workers,
                split_seed=getattr(args, 'split_seed', 42),
            )
        dataloaders = self._dataloader_cache[cache_key]

        # Map flag to the correct dataset and dataloader
        if flag == 'train':
            data_set = dataloaders['train'].dataset
            data_loader = dataloaders['train']
        elif flag == 'val':
            data_set = dataloaders['val'].dataset
            data_loader = dataloaders['val']
        elif flag == 'test':
            data_set = dataloaders['test'].dataset
            data_loader = dataloaders['test']
        else:
            raise ValueError(f"Invalid flag: {flag}. Choose from 'train', 'val', or 'test'.")
    
        # Example: Log dataset stats for training phase
        if flag == 'train':
            base_targets = torch.as_tensor(data_set.dataset.targets)
            self.train_pos = int((base_targets[data_set.indices] == 1).sum())
            self.train_len = len(data_set)
            print(f"Training length: {self.train_len}")
    
        return data_set, data_loader

    def _get_data_ising(self, flag):
        """
        Fetch the appropriate dataset and dataloader for the specified phase.
    
        Args:
            flag (str): Phase indicator ('train', 'val', 'test').
    
        Returns:
            tuple: (Dataset, DataLoader) for the specified phase.
        """
        args = self.args

        # Build batch-size-1 dataloaders once; same split_seed as _get_data,
        # so the Ising loaders iterate the SAME partition as the normal loaders
        cache_key = 1
        if cache_key not in self._dataloader_cache:
            self._dataloader_cache[cache_key] = get_vit_dataloaders(
                dataset_name=args.dataset,
                data_dir=args.data_path,
                batch_size=1,
                val_split=args.val_split,
                test_split=args.test_split,
                image_size=args.img_size,
                num_workers=args.num_workers,
                split_seed=getattr(args, 'split_seed', 42),
            )
        dataloaders = self._dataloader_cache[cache_key]
    
        # Map flag to the correct dataset and dataloader
        if flag == 'train':
            data_set = dataloaders['train'].dataset
            data_loader = dataloaders['train']
        elif flag == 'val':
            data_set = dataloaders['val'].dataset
            data_loader = dataloaders['val']
        elif flag == 'test':
            data_set = dataloaders['test'].dataset
            data_loader = dataloaders['test']
        else:
            raise ValueError(f"Invalid flag: {flag}. Choose from 'train', 'val', or 'test'.")
    
        # Example: Log dataset stats for training phase
        if flag == 'train':
            base_targets = torch.as_tensor(data_set.dataset.targets)
            self.train_pos = int((base_targets[data_set.indices] == 1).sum())
            self.train_len = len(data_set)
    
        return data_set, data_loader

    def _calc_accuracy(self, data_loader, model):
        """
        Returns accuracy (%) of `model` on `data_loader`.
        """
        model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for x, y in data_loader:
                x, y = x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)
                out  = model(x)
                preds.append(out.argmax(dim=1).cpu().numpy())
                trues.append(y.cpu().numpy())
        preds = np.concatenate(preds)
        trues = np.concatenate(trues)
        return ACCRCY(preds, trues)          

    def _ising_prior_variance(self):
        """Return the fixed Gaussian prior variance used by the Ising ELBO.

        We calibrate one fixed prior to the historical optimizer regularization
        at a reference sample size N0:

            sigma_p^2 = 1 / (N0 * lambda0).

        The default lambda0 is the historical ``kl_pen`` and the default N0 is
        300.  Crucially, this is independent of the posterior sampling scale
        ``posterior_log_std`` (sigma_q).  Once calibrated, sigma_p is fixed
        across all training-set sizes; the ELBO's explicit 1/N factor then
        weakens the effective regularization as N grows.
        """
        reference_n = float(getattr(self.args, 'prior_reference_n', 300.0))
        reference_decay = float(
            getattr(
                self.args,
                'prior_reference_weight_decay',
                getattr(self.args, 'kl_pen', 1e-6),
            )
        )
        if not np.isfinite(reference_n) or reference_n <= 0:
            raise ValueError('prior_reference_n must be positive and finite')
        if not np.isfinite(reference_decay) or reference_decay <= 0:
            raise ValueError(
                'prior_reference_weight_decay must be positive and finite'
            )
        return 1.0 / (reference_n * reference_decay)

    def _select_optimizer(self):
        # Create a list of optimizers for each model
        # Sparse VD already supplies its Bayesian KL regularizer. Applying the
        # repo's ordinary L2 weight decay as well would change that baseline.
        is_sparse_vd = getattr(self.args, 'method', None) == 'sparse_vd'
        is_ising = getattr(self.args, 'ising_epochs', 0) > 0
        # Ising carries its Gaussian prior KL explicitly. Sparse VD carries its
        # own KL. Only the conventional baselines retain optimizer weight decay.
        weight_decay = 0.0 if (is_sparse_vd or is_ising) else self.args.kl_pen
        model_optim = [
            optim.Adam(
                model.parameters(),
                lr=self.args.learning_rate,
                weight_decay=weight_decay,
            )
            for model in self.models
        ]

        return model_optim

    def _select_criterion(self):

        task_criterion = nn.CrossEntropyLoss()

        # Cache parameter pairings once; re-running named_parameters() + zip
        # per batch is pure overhead (params are the same objects every batch).
        param_pairs = []
        if self.args.num_models > 1:
            named = [list(m.named_parameters()) for m in self.models]
            for i in range(len(self.models)):
                for j in range(i + 1, len(self.models)):
                    param_pairs.append((named[i], named[j]))

        def criterion(predictions, targets, model=None):
            # Make sure targets are of type float for BCEWithLogitsLoss
            targets = targets.long()
            task_loss = task_criterion(predictions, targets)
            
            # Initialize similarity and orthogonal penalties
            similarity_penalty = 0.0
            orthogonal_penalty = 0.0
    
            # Multi-model case: add similarity penalty
            if self.args.num_models > 1:
                for named_i, named_j in param_pairs:
                    for (name_i, param_i), (name_j, param_j) in zip(named_i, named_j):
                            # Compute pairwise similarity penalty between models
                            if self.args.sim_loss_type == 'root':
                                n = self.args.root  # Replace with any root
                                similarity_penalty += (torch.norm(param_i - param_j) + 1e-6) ** (1/n)
                            elif self.args.sim_loss_type == 'log':
                                similarity_penalty += torch.log(torch.norm(param_i - param_j) + 1e-6)  # Log of the Euclidean distance
                            elif self.args.sim_loss_type == 'orth':
                                # Exact low-memory form of the paper objective:
                                #
                                # ||v w^T - I||_F^2
                                #   = ||v||^2 ||w||^2 - 2(v·w) + numel(v)
                                #
                                # This avoids constructing the numel-by-numel
                                # outer product and identity matrix while retaining
                                # the original penalty exactly.
                                param_i_vector = param_i.reshape(-1)
                                param_j_vector = param_j.reshape(-1)
                                similarity_penalty += (
                                    param_i_vector.square().sum()
                                    * param_j_vector.square().sum()
                                    - 2.0 * torch.dot(
                                        param_i_vector,
                                        param_j_vector,
                                    )
                                    + param_i_vector.numel()
                                )
    
            # Total loss = task loss - lambda_weight1 * similarity_penalty + lambda_weight2 * orthogonal_penalty
            lambda_weight1 = self.args.lambda_weight1
            lambda_weight2 = self.args.lambda_weight2
            total_loss = task_loss - lambda_weight1 * similarity_penalty + lambda_weight2 * orthogonal_penalty

            # The reference Sparse VD objective is N * CE + KL. Dividing the
            # whole expression by N gives the numerically equivalent minibatch
            # objective CE + KL/N used here. Validation calls omit ``model`` so
            # early stopping remains based on predictive cross-entropy only.
            if model is not None and getattr(self.args, 'method', None) == 'sparse_vd':
                kl = sum(
                    module.kl_divergence()
                    for module in model.modules()
                    if isinstance(module, SparseVDLinear)
                )
                kl_weight = getattr(self, '_sparse_vd_kl_weight', 1.0)
                total_loss = total_loss + kl_weight * kl / self.train_len

            # Ising Gaussian KL with distinct posterior and prior scales.
            # q uses sigma_q = exp(posterior_log_std) for stochastic sampling,
            # whereas the mean-dependent KL penalty uses fixed sigma_p^2.
            # Terms independent of the variational means cancel from the mean
            # optimization and from the retained-vs-dropped coordinate contrast.
            if (
                model is not None
                and getattr(self.args, 'method', None) != 'sparse_vd'
                and getattr(self.args, 'ising_epochs', 0) > 0
                and self.current_epoch == 'ising'
            ):
                prior_variance = self._ising_prior_variance()
                gaussian_kl = predictions.new_zeros(())

                for module in model.modules():
                    if not isinstance(module, BBBLinear):
                        continue

                    if module.custom_mask_prob is not None:
                        keep_prob = 1.0 - module.custom_mask_prob.to(
                            device=module.mean_weight.device,
                            dtype=module.mean_weight.dtype,
                        )
                    else:
                        keep_prob = torch.full_like(
                            module.mean_weight,
                            1.0 - float(module.p),
                        )

                    gaussian_kl = gaussian_kl + (
                        keep_prob
                        * module.mean_weight.square()
                        / (2.0 * prior_variance)
                    ).sum()

                total_loss = total_loss + gaussian_kl / self.train_len
            
            return total_loss

        return criterion  


    def vali(self, vali_loader, criterion, model):
        """
        Validation function for Vision Transformer.
    
        Args:
            vali_loader: DataLoader for validation data.
            criterion: Loss function for validation.
            model: The Vision Transformer model.
    
        Returns:
            Average validation loss.
        """
        model.eval()  # Set model to evaluation mode
        total_loss = []
    
        with torch.no_grad():  # Disable gradient computation
            for i, (batch_x, batch_y) in enumerate(vali_loader):
                # Move data to the appropriate device
                batch_x = batch_x.to(self.device, non_blocking=True)
                batch_y = batch_y.to(self.device, non_blocking=True)
                
                # Get predictions from the model
                pred = model(batch_x)  # Forward pass
                
                # Ensure predictions and targets are compatible with the criterion
                pred = pred.float()
                batch_y = batch_y.long()
    
                # Calculate loss
                loss = criterion(pred, batch_y)
                total_loss.append(loss.item())
    
        # Compute average loss
        avg_loss = np.mean(total_loss)
        model.train()  # Switch back to training mode
        return avg_loss

    def evaluate(self, save_pred=True, inverse=False, return_metrics=False):
        """
        Unified function to evaluate the model(s) on the test dataset.
        
        Args:
            save_pred (bool): Whether to save predictions and ground truths.
            inverse (bool): Whether to inverse the predictions if necessary.
            load_saved (bool): If True, assumes saved models are being evaluated (like eval).
            return_metrics (bool): If True, returns computed accuracy.
        
        Returns:
            float: Accuracy (if return_metrics=True).
        """
        args = self.args
    
        # Load dataset and dataloader
        data_set, data_loader = self._get_data(flag='test')
    
        accuracies_all = []  # Stores accuracy for each model
        all_preds = [[] for _ in range(self.args.num_models)]
        all_trues = [[] for _ in range(self.args.num_models)]
        
        # Evaluate each model
        for model_idx, model in enumerate(self.models):
            model.eval()
            all_pred_vals = []
            all_true_vals = []
    
            with torch.no_grad():
                for batch_x, batch_y in data_loader:
                    batch_x, batch_y = batch_x.to(self.device, non_blocking=True), batch_y.to(self.device, non_blocking=True)
    
                    # Forward pass
                    pred = model(batch_x)
                    if inverse:
                        pred = self.inverse_transform(pred)
    
                    true = batch_y
    
                    # Convert predictions to class labels if necessary
                    pred_labels = torch.argmax(pred, dim=1) if pred.ndim > 1 else pred.round()
    
                    all_pred_vals.append(pred_labels.cpu().numpy())
                    all_true_vals.append(true.cpu().numpy())
    
            # Compute accuracy using ACCURACY function
            all_pred_vals = np.concatenate(all_pred_vals, axis=0)
            all_true_vals = np.concatenate(all_true_vals, axis=0)
            accuracy = ACCRCY(all_pred_vals, all_true_vals)
            accuracies_all.append(accuracy)
    
            print(f'Model {model_idx} - Accuracy: {accuracy:.2f}%')
    
            if save_pred:
                all_preds[model_idx] = all_pred_vals
                all_trues[model_idx] = all_true_vals
    
        # Save results
        folder_path = os.path.join(args.path, 'results')
        os.makedirs(folder_path, exist_ok=True)
    
        for model_idx in range(self.args.num_models):
            # Save accuracy to CSV
            metrics_df = pd.DataFrame({"Metrics": ["Accuracy"], "Values": [accuracies_all[model_idx]]})
            metrics_df.to_csv(os.path.join(folder_path, f'accuracy_model_{model_idx}.csv'), index=False)
    
            if save_pred:
                pd.DataFrame(all_preds[model_idx]).to_csv(os.path.join(folder_path, f'pred_model_{model_idx}.csv'), index=False)
                pd.DataFrame(all_trues[model_idx]).to_csv(os.path.join(folder_path, f'true_model_{model_idx}.csv'), index=False)
    
        if return_metrics:
            return accuracies_all

    def predict_with_probs(self, inverse=False):
        """
        Returns a DataFrame with class predictions and prediction probabilities for each model (multi-class).
        
        Args:
            inverse (bool): Whether to inverse the predictions if necessary.
        
        Returns:
            List[pd.DataFrame]: One DataFrame per model. Each DataFrame contains:
                - 'pred_label': predicted class label
                - 'true_label': ground truth label
                - 'prob_class_0', ..., 'prob_class_N': predicted probabilities for each class
        """
        args = self.args
        data_set, data_loader = self._get_data(flag='test')
        num_classes = self.args.num_classes

        results_dfs = []

        for model_idx, model in enumerate(self.models):
            model.eval()
            pred_labels = []
            true_labels = []
            probs = []

            with torch.no_grad():
                for batch_x, batch_y in data_loader:
                    batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)

                    # Forward pass
                    pred = model(batch_x)
                    if inverse:
                        pred = self.inverse_transform(pred)

                    # Softmax for multi-class probabilities
                    prob = torch.softmax(pred, dim=1)
                    pred_label = torch.argmax(prob, dim=1)

                    pred_labels.extend(pred_label.cpu().numpy())
                    true_labels.extend(batch_y.cpu().numpy())
                    probs.extend(prob.cpu().numpy())

            # Build DataFrame
            df_dict = {
                'pred_label': np.array(pred_labels),
                'true_label': np.array(true_labels)
            }
            for c in range(num_classes):
                df_dict[f'prob_class_{c}'] = np.array(probs)[:, c]

            results_df = pd.DataFrame(df_dict)
            results_dfs.append(results_df)

        return results_dfs  # One DataFrame per model

    def predict_mc_posterior_weight_sampling_quantiles(self, n_mc=50, n_quantiles=10, inverse=False, chunk_size=512):
        """
        For each MC pass, sample each Bayesian layer's weights, run prediction
        for all test samples in chunks, and collect posterior statistics.
        """
        args = self.args
        data_set, data_loader = self._get_data(flag='test')
        num_classes = self.args.num_classes

        # Gather all test data before MC loop
        all_x, all_y = [], []
        for batch_x, batch_y in data_loader:
            all_x.append(batch_x)
            all_y.append(batch_y)
        all_x = torch.cat(all_x, dim=0)
        all_y = torch.cat(all_y, dim=0)
        n_samples = all_x.shape[0]
        all_true_labels = all_y.cpu().numpy()

        results_dfs = []
        quantile_points = np.linspace(0, 1, n_quantiles + 1)[1:-1]

        def mc_forward(self, input):
            return torch.nn.functional.linear(input, self._mc_weight, self._mc_bias)

        for model_idx, model in enumerate(self.models):
            model.eval()
            # MC Dropout baseline: keep only nn.Dropout modules stochastic while
            # the rest of the network remains in evaluation mode. BBBLinear
            # stochasticity is handled explicitly below by sampled weights/masks.
            if getattr(self.args, 'dropout', 0.0) > 0.0:
                for module in model.modules():
                    if isinstance(module, nn.Dropout):
                        module.train()

            mc_pred_labels = np.zeros((n_samples, n_mc), dtype=int)
            mc_probs = np.zeros((n_samples, n_mc, num_classes), dtype=float)

            # Identify stochastic layers once; patch forwards once, then restore once.
            stochastic_layers = [
                layer for _, layer in model.named_modules()
                if isinstance(layer, (BBBLinear, SparseVDLinear))
            ]
            orig_forwards = [layer.forward for layer in stochastic_layers]

            # BBBLinear uses a posterior sample plus a Bernoulli keep mask.
            # SparseVDLinear uses its learned Gaussian posterior and the
            # canonical deterministic log(alpha) pruning rule.
            layer_stds = []
            layer_keep_probs = []
            for layer in stochastic_layers:
                if isinstance(layer, SparseVDLinear):
                    layer_stds.append(
                        torch.sqrt(layer.posterior_variance_weight().detach() + 1e-16)
                    )
                    keep_prob = layer.retained_weight_mask().to(layer.mean_weight.dtype)
                else:
                    layer_stds.append(torch.exp(layer.log_std_weight.detach()))
                    if hasattr(layer, "avg_dropout_mask"):
                        keep_prob = 1 - layer.avg_dropout_mask.to(layer.mean_weight.device)
                    else:
                        keep_prob = torch.full_like(
                            layer.mean_weight,
                            1 - getattr(self.args, 'p_bayes', 0.0),
                        )
                layer_keep_probs.append(keep_prob)

            try:
                for layer in stochastic_layers:
                    layer._mc_bias = layer.mean_bias
                    layer.forward = mc_forward.__get__(layer, type(layer))

                with torch.no_grad():
                    for mc in range(n_mc):
                        # Resample weights and any Bernoulli masks for every layer.
                        for layer, std_w, keep_prob in zip(stochastic_layers, layer_stds, layer_keep_probs):
                            sampled_weight = layer.mean_weight + std_w * torch.randn_like(layer.mean_weight)
                            if isinstance(layer, SparseVDLinear):
                                layer._mc_weight = sampled_weight * keep_prob
                            else:
                                sampled_mask = torch.bernoulli(keep_prob)
                                layer._mc_weight = sampled_weight * sampled_mask

                        # Forward in chunks (per-sample ops only -> identical to one big batch)
                        row = 0
                        for start in range(0, n_samples, chunk_size):
                            xb = all_x[start:start + chunk_size].to(self.device, non_blocking=True)
                            pred = model(xb)
                            if inverse:
                                pred = self.inverse_transform(pred)
                            prob = torch.softmax(pred, dim=1)
                            pred_label = torch.argmax(prob, dim=1)
                            nb = xb.shape[0]
                            mc_pred_labels[row:row + nb, mc] = pred_label.cpu().numpy()
                            mc_probs[row:row + nb, mc, :] = prob.cpu().numpy()
                            row += nb
            finally:
                # Restore original forwards and drop MC attributes
                for layer, orig in zip(stochastic_layers, orig_forwards):
                    layer.forward = orig
                    if hasattr(layer, "_mc_weight"):
                        delattr(layer, "_mc_weight")
                    if hasattr(layer, "_mc_bias"):
                        delattr(layer, "_mc_bias")

            # Build DataFrame
            df_dict = {
                'true_label': all_true_labels,
                'mc_pred_mode': mode(mc_pred_labels, axis=1)[0].squeeze(),
                'mc_pred_entropy': entropy(
                    np.array([np.bincount(row_, minlength=num_classes) for row_ in mc_pred_labels]).T + 1e-10, base=2
                )
            }
            # Mean probability per class (one vectorized pass)
            mean_probs = mc_probs.mean(axis=1)                      # (n_samples, C)
            for c in range(num_classes):
                df_dict[f'mc_prob_mean_class_{c}'] = mean_probs[:, c]
            # Quantiles: one call for all quantile points and all classes
            quants = np.quantile(mc_probs, quantile_points, axis=1)  # (Q, n_samples, C)
            for c in range(num_classes):
                for qi, q in enumerate(quantile_points):
                    df_dict[f'prob_class_{c}_quantile_{q:.2f}'] = quants[qi, :, c]

            results_df = pd.DataFrame(df_dict)
            results_dfs.append(results_df)
        return results_dfs  # One DataFrame per model

    def _finalize_ising_masks(self):
        """Freeze the posterior mask summary after the Ising phase has completed.

        The stored mask history contains per-batch dropout probabilities. We average
        those probabilities for posterior prediction and separately report how many
        connections exceed the configured hard-drop threshold. The thresholded mask
        is a reporting statistic; the model continues to retain the averaged posterior
        probabilities, matching the spike-and-slab posterior used for MC prediction.
        """
        if getattr(self, "_ising_masks_finalized", False):
            return

        expec_dropped, hard_dropped, total_masked = 0, 0, 0
        for layer_name, masks in self._mask_history.items():
            if not masks:
                continue
            avg_mask = torch.stack(masks).mean(0)
            for model in self.models:
                mod = model
                for part in layer_name.split('.'):
                    mod = mod[int(part)] if part.isdigit() else getattr(mod, part)
                if hasattr(mod, "avg_dropout_mask"):
                    mod.avg_dropout_mask.copy_(avg_mask.to(mod.mean_weight.device))
                else:
                    mod.register_buffer("avg_dropout_mask", avg_mask.to(mod.mean_weight.device))
                mod.apply_custom_dropout_prob(mod.avg_dropout_mask)

            expec_dropped += (avg_mask > 0.5).sum().item()
            hard_dropped += (avg_mask > getattr(self.args, 'drop_thresh', 0.5)).sum().item()
            total_masked += avg_mask.numel()

        self.ising_expec_params = expec_dropped
        self.ising_params = hard_dropped
        self.total_maskable = total_masked
        self._ising_masks_finalized = True

        if total_masked:
            print(f"Ising expected dropped params: {expec_dropped} "
                  f"({100 * expec_dropped / total_masked:.2f}% of {total_masked})")
            print(f"Ising hard-threshold dropped params: {hard_dropped} "
                  f"({100 * hard_dropped / total_masked:.2f}% of {total_masked})")

    def evaluate_calibration(self, n_mc=50, n_bins=15, chunk_size=512):
        """Return ECE, MCE, and Brier score using MC posterior mean probabilities."""
        result_dfs = self.predict_mc_posterior_weight_sampling_quantiles(
            n_mc=n_mc,
            n_quantiles=2,
            chunk_size=chunk_size,
        )
        metrics = []
        for df in result_dfs:
            prob_cols = [f'mc_prob_mean_class_{c}' for c in range(self.args.num_classes)]
            probs = df[prob_cols].to_numpy(dtype=float)
            true = df['true_label'].to_numpy(dtype=int)
            metrics.append(multiclass_calibration_metrics(probs, true, n_bins=n_bins))
        return metrics

    def train(self):

        self.layer_inputs = {}  # Store inputs for each (model, layer) pair
        self._mask_history = defaultdict(list)   # layer_name ➜ [mask₁, …, maskₙ] (n≤100)
        self._ising_masks_finalized = False
        phase_seconds = {'pilot': 0.0, 'ising': 0.0, 'fine-tuning': 0.0}
        exact_hessian_seconds = 0.0
    
        if self.args.ising_epochs > 0:
            def create_forward_hook(model, layer_name):
                def forward_hook(module, input, output):
                    # Store both the input and the layer name for better tracking
                    self.layer_inputs[(model, layer_name)] = input[0]
                        
                return forward_hook
            
            # Register hooks separately for each model instance
            for model in self.models:
                for name, layer in model.named_modules():
                    if isinstance(layer, BBBLinear):
                        layer.register_forward_hook(create_forward_hook(model, name))
            
        epsilon = 1e-9  # Small constant for numerical stability
        

        # Final-layer mask granularity.
        #
        # "full" is the default: one posterior Bernoulli variable per
        # final-layer connection, producing a C x D probability matrix.
        #
        # "grouped" preserves the historical direct-likelihood calculation.
        # Existing drivers need not define this argument; missing means full.
        final_layer_mask_mode = str(
            getattr(
                self.args,
                "final_layer_mask_mode",
                "full",
            )
        ).strip().lower()

        if final_layer_mask_mode not in {"full", "grouped"}:
            raise ValueError(
                "args.final_layer_mask_mode must be 'full' or 'grouped'; "
                f"got {final_layer_mask_mode!r}."
            )

        print(f"Final-layer mask mode: {final_layer_mask_mode}")

        # Preserve historical behavior unless the ablation explicitly selects another arm.
        structural_arm = getattr(self.args, "ising_structural_arm", "legacy")
        structural_multiplier(structural_arm)
        if hasattr(self.args, "ising_structural_arm"):
            print(f"Structural Ising arm: {structural_arm}")

        train_data_normal, train_loader_normal = self._get_data(flag = 'train') 
        vali_data_normal, vali_loader_normal = self._get_data(flag = 'val')
        test_data_normal, test_loader_normal = self._get_data(flag = 'test')

        if self.args.ising_batch == True:
            train_data_ising, train_loader_ising = self._get_data_ising(flag = 'train') 
            vali_data_ising, vali_loader_ising = self._get_data_ising(flag = 'val')
            test_data_ising, test_loader_ising = self._get_data_ising(flag = 'test') 

        train_steps = len(train_loader_normal)  

        path = os.path.join(self.args.checkpoints)
        if not os.path.exists(path):
            os.makedirs(path)
        ising_tag  = self.args.ising_type if self.args.ising_epochs > 0 else "none"
        train_size = len(train_data_normal)            # already computed
        ckpt_base  = os.path.join(
            path,
            f"checkpoint_{self.args.dataset}"
            f"_ising-{ising_tag}"
            f"_N{train_size}"
        )  
        
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True, num_models=self.args.num_models, disable=getattr(self.args, 'disable_early_stopping', False))

        model_optim = self._select_optimizer()
        criterion =  self._select_criterion()
    
        # Track losses
        self.t_loss_tracker, self.v_loss_tracker, self.s_loss_tracker = [], [], []
    
        # Initialize for Ising computation
        self.ising_params = 0
        
        for epoch in range(self.args.train_epochs + self.args.ising_epochs + self.args.addtl_ft):
            # Identify training phase
            if epoch < self.args.train_epochs:
                phase = 'pilot'
            elif epoch < (self.args.train_epochs + self.args.ising_epochs):
                phase = 'ising'
            else:
                phase = 'fine-tuning'
            self.set_current_phase(phase)

            if getattr(self.args, 'method', None) == 'sparse_vd':
                self._sparse_vd_kl_weight = sparse_vd_kl_weight(
                    epoch=epoch,
                    delay_epochs=int(
                        getattr(self.args, 'sparse_vd_kl_delay_epochs', 5)
                    ),
                    ramp_epochs=int(
                        getattr(self.args, 'sparse_vd_kl_warmup_epochs', 15)
                    ),
                )
                sparse_vd_lr = sparse_vd_learning_rate(
                    epoch=epoch,
                    initial_lr=float(self.args.learning_rate),
                    schedule=getattr(
                        self.args,
                        'sparse_vd_lr_schedule',
                        'author_mnist_linear_to_zero',
                    ),
                    total_epochs=int(self.args.train_epochs),
                )
                for optimizer in model_optim:
                    set_optimizer_learning_rate(optimizer, sparse_vd_lr)
                print(f"Sparse VD KL weight: {self._sparse_vd_kl_weight:.6f}")
                print(f"Sparse VD learning rate: {sparse_vd_lr:.8f}")

            if self.args.ising_epochs > 0 and phase == 'fine-tuning' and epoch == (self.args.train_epochs + self.args.ising_epochs):
                for model in self.models:
                    core_model = model.module if isinstance(model, nn.DataParallel) else model
                    for m in core_model.modules():
                        if isinstance(m, nn.Dropout):
                            m.p = self.args.dropout
                    if hasattr(core_model, 'dropout'):
                        core_model.dropout = self.args.dropout

            if ((phase == "ising") or (epoch == (self.args.train_epochs-1))) and (self.args.ising_batch==True):
                train_data, train_loader = train_data_ising, train_loader_ising
                vali_data, vali_loader = vali_data_ising, vali_loader_ising  
                test_data, test_loader = test_data_ising, test_loader_ising
            else:
                train_data, train_loader = train_data_normal, train_loader_normal
                vali_data, vali_loader = vali_data_normal, vali_loader_normal 
                test_data, test_loader = test_data_normal, test_loader_normal

            train_steps = len(train_loader) 

            # Initialize epoch variables
            time_now = time.time()
            iter_count = 0
            train_loss = [[] for _ in range(self.args.num_models)]
    
            # Set all models to training mode
            for model in self.models:
                model.train()

            epoch_time = time.time()

            for i, (batch_x,batch_y) in enumerate(train_loader):
                
                batch_y = batch_y.to(self.device, non_blocking=True)
                batch_x = batch_x.to(self.device, non_blocking=True)
                iter_count += 1

                # Handle Ising phase-specific computations
                if phase == 'ising':

                    mask_list = []  # List to store masks for each layer in this model for the current batch
                    model = self.models[0] # Forward pass with the weight dropped
                    pred = model(batch_x)
                    final_layer = model.classification_head[-1]  # Assuming all models have the same final layer'  
                    final_layer_name = "classification_head.3"  # Ensure this matches the stored key

                    act = self.layer_inputs[(model, final_layer_name)]   # shape [B*T, D]

                    D = final_layer.mean_weight.shape[1]

                    # Grouped mode retains the historical D-coordinate paired
                    # masks. Full mode samples C x D posterior masks inside
                    # fast_compute_weight_dropout().
                    masks_keep_all = None
                    masks_drop_all = None

                    if final_layer_mask_mode == "grouped":
                        final_layer_keep_prob = (
                            _final_layer_grouped_keep_prob(
                                final_layer,
                                act.device,
                            )
                        )
                        masks_keep_all, masks_drop_all = (
                            all_binary_masks_for_all_d(
                                D,
                                getattr(self.args, "mc_samples", 128),
                                device=act.device,
                                keep_prob=final_layer_keep_prob,
                            )
                        )  # (D, M, D)

                    penultimate_act = act.detach()

                    if self.args.ising_type == "LM_saliency_scores":
                        saliency_scores = {}
                        deda = {}
                        # Preserve the paper method: the gradient available on
                        # the layer at this point comes from the preceding
                        # completed optimization step, while the activation is
                        # the activation captured by the current Ising forward.
                        grad = final_layer.mean_weight.grad
                        input_activations = self.layer_inputs[
                            (self.models[0], final_layer_name)
                        ].mean(dim=0)
                        deda[final_layer_name] = 2*(grad / (input_activations + epsilon))**2  
                        saliency_scores[final_layer_name] = deda[final_layer_name].clone().detach()
                    
                    mask = fast_compute_weight_dropout(
                            final_layer=final_layer,
                            activations=penultimate_act,
                            targets=batch_y,
                            dropconnect_delta=getattr(
                                self.args,
                                'dropconnect_delta',
                                0.5,
                            ),
                            epsilon=epsilon,
                            masks_keep_all=masks_keep_all,
                            masks_drop_all=masks_drop_all,
                            mc_samples=getattr(
                                self.args,
                                'mc_samples',
                                128,
                            ),
                            prior_variance=self._ising_prior_variance(),
                            train_len=self.train_len,
                            final_layer_mask_mode=final_layer_mask_mode,
                            candidate_chunk_size=getattr(
                                self.args,
                                'final_layer_candidate_chunk_size',
                                64,
                            ),
                        )

                    mask_list.append(mask)                  # keep mask for later
                    final_layer.apply_custom_dropout_prob(mask)
                    
                    layer = None  # Initialize variable to store the first layer
                    captured_layers = []  # List to store all layers that were already captured
                    layer_counter = 0

                    attention_triplet = {'query':0, 'key':0, 'value':0}
                    # First loop to find layers with 'mean_weight'
                    for name, param in reversed(list(model.named_parameters())):                       
                        # Now use this list in your condition
                        if 'mean_weight' in name:
                            if layer is None:  # Check if the first layer has not been found yet
                                layer_path = name.replace('.mean_weight', '')  # Capture the first layer
                                layer_names = layer_path.split('.')  # Split the path into parts
                                layer_name = layer_path
                                layer = self.models[0]
                                
                                for ln in layer_names: # Navigate through the attributes
                                    if isinstance(layer, (nn.ModuleList, nn.Sequential)): # Check for nn.ModuleList or nn.Sequential to handle indexed layers
                                        if int(ln) < len(layer):
                                            layer = layer[int(ln)]  # Correctly handle indexing for layers like decode_layers[1]
                                    else: # Safeguard for getattr and debug info                             
                                        if hasattr(layer, ln):
                                            layer = getattr(layer, ln)
                                    
                                captured_layers.append(layer_path)  
                                
                            else:
                                next_layer_path = name.replace('.mean_weight', '')  # Capture the consecutive layer    
                                next_layer_names = next_layer_path.split('.')  # Split the path into parts
                                next_layer_name = next_layer_path
                                next_layer = self.models[0]

                                for ln in next_layer_names:
                                    if isinstance(next_layer, (nn.ModuleList, nn.Sequential)):
                                        if int(ln) < len(next_layer):
                                            next_layer = next_layer[int(ln)]  # Correctly handle indexing for layers like decode_layers[1]
                                    else:
                                        # Safeguard for getattr and debug info
                                        if hasattr(next_layer, ln):
                                            next_layer = getattr(next_layer, ln)            
                                
                                if ('key' in name):
                                    mask = mask_list[layer_counter-1]
                                elif('query' in name):
                                    mask = mask_list[layer_counter-2]
                                else:
                                    mask = mask_list[layer_counter]
                                
                                if 'query' in layer_names:
                                    
                                    mask_V = mask_list[layer_counter-2]
                                    mask_K = mask_list[layer_counter-1]
                                    mask_Q = mask_list[layer_counter]
                                    
                                    L_minus_1_connec =  ((2 * mask_V.t() - 1) * (attention_triplet['value']**2).t() + (2 * mask_K.t() - 1) * (attention_triplet['key']**2).t() + (2 * mask_Q.t() - 1) * (attention_triplet['query']**2).t())/(torch.sum((attention_triplet['value']**2).t(), dim=0, keepdim=True) + torch.sum((attention_triplet['key']**2).t(), dim=0, keepdim=True)+torch.sum((attention_triplet['query']**2).t(), dim=0, keepdim=True) + epsilon)
                                    
                                else:
                                    L_minus_1_connec =  (2 * mask.t() - 1) * (layer.mean_weight**2).t() / (torch.sum((layer.mean_weight**2).t(), dim=0, keepdim=True) + epsilon)

                                num_rows = next_layer.mean_weight.t().shape[0] # Get the number of rows in the next layer's mean_weight

                                if self.args.ising_type == "diag_saliency_scores":
                                    saliency_score = saliency_scores[name]
                                elif self.args.ising_type == "LM_saliency_scores":
                                    curr_param = next_layer.mean_weight
                                    prev_param = layer.mean_weight
                                    input_activations = self.layer_inputs[
                                        (self.models[0], next_layer_name)
                                    ]

                                    # Collapse batch and sequence/patch dimensions
                                    # exactly as in the paper implementation.
                                    if input_activations.dim() == 3:
                                        input_activations = input_activations.mean(
                                            dim=(0, 1)
                                        )
                                    elif input_activations.dim() == 2:
                                        input_activations = input_activations.mean(dim=0)
                                    else:
                                        raise ValueError(
                                            "Unexpected input_activations shape: "
                                            f"{input_activations.shape}"
                                        )

                                    input_activations = input_activations.to(
                                        curr_param.device
                                    )
                                    deda[next_layer_name] = (
                                        curr_param.grad
                                        / (input_activations + 1e-8)
                                    )**2
                                    # Propagate deda by weighting with the square of next layer's weights
                                    deda[next_layer_name] = torch.matmul(deda[next_layer_name].T, torch.matmul(prev_param.T ** 2, deda[layer_name])).T 
                                    saliency_score = 0.5 * deda[next_layer_name].clone().detach() * (curr_param ** 2)

                                elif self.args.ising_type == "no_saliency_scores":
                                    L1_mat = torch.sum(L_minus_1_connec, dim=1).unsqueeze(0).repeat(num_rows, 1)
                                    saliency_score = torch.zeros_like(L1_mat.t())
                                    
                                # Both ordinary and Q/K/V branches feed this same field.
                                structural_field = torch.sum(L_minus_1_connec, dim=1).unsqueeze(0).repeat(num_rows, 1)
                                structural_field = scale_structural_field(structural_field, structural_arm)
                                a_i_tensor = structural_field + 0.5*saliency_score.t()
                                # L_minus_1_dropout_probs = 1 - 1 / (1 + torch.exp(-2 * a_i_tensor + np.log(self.args.dropconnect_delta/(1-self.args.dropconnect_delta)) + epsilon))
                                
                                # Compute stable dropout probs (still sigmoid-like function)
                                dc_delta = getattr(self.args, 'dropconnect_delta', 0.5)
                                delta_term = np.log(dc_delta / (1 - dc_delta))
                                L_minus_1_dropout_probs = 1 - 1 / (1 + torch.exp(-2 * a_i_tensor + delta_term + epsilon))

                                # Final cleanup: prevent NaNs and keep probs in safe [ε, 1-ε] range
                                L_minus_1_dropout_probs = torch.nan_to_num(L_minus_1_dropout_probs, nan=0.5, posinf=0.99, neginf=0.01)
                                L_minus_1_dropout_probs = torch.clamp(L_minus_1_dropout_probs, min=epsilon, max=1 - epsilon)
                                
                                L_minus_1_dropout_probs = L_minus_1_dropout_probs.detach()
                                mask_list.append(L_minus_1_dropout_probs.t())  # Save masks for the current layer in the current batch
                                next_layer.apply_custom_dropout_prob(L_minus_1_dropout_probs.t())

                                if('value' in name):
                                    captured_layers.append(next_layer_path)
                                    attention_triplet['value'] = next_layer.mean_weight
                                elif('key' in name):
                                    captured_layers.append(next_layer_path)
                                    attention_triplet['key'] = next_layer.mean_weight
                                elif('query' in name):
                                    attention_triplet['query'] = next_layer.mean_weight
                                    layer_path = next_layer_path  # Update 'layer_name' to the latest found layer
                                    captured_layers.append(layer_path)  
                                    layer = next_layer 
                                    layer_name = next_layer_name
                                    layer_names = layer_path.split('.')  # Split the path into parts
                                else:
                                    layer_path = next_layer_path  # Update 'layer_name' to the latest found layer
                                    captured_layers.append(layer_path)  
                                    layer = next_layer
                                    layer_name = next_layer_name
                                    layer_names = layer_path.split('.')  # Split the path into parts
                                
                                layer_counter += 1

                    for lname, lmask in zip(captured_layers, mask_list):
                        hist = self._mask_history[lname]
                        hist.append(lmask.detach().cpu())      # store on CPU
                        if len(hist) > 100:                    # clamp length
                            hist.pop(0)            
                
                # Preserve the paper timing: average and apply the accumulated
                # Ising masks only when the final overall training epoch begins.
                if (
                    epoch
                    == (
                        self.args.train_epochs
                        + self.args.ising_epochs
                        + self.args.addtl_ft
                        - 1
                    )
                    and self.args.ising_epochs > 0
                    and not self._ising_masks_finalized
                ):
                    self._finalize_ising_masks()

                # Training logic (core loop)
                for optimizer in model_optim:
                    optimizer.zero_grad()

                shuffled_indices = list(range(len(self.models)))
                random.shuffle(shuffled_indices)

                for model_idx in shuffled_indices: # Loop over models randomly and process batches
                    model = self.models[model_idx]
                    pred = model(batch_x)  
    
                    # Compute loss for each model
                    loss = criterion(pred, batch_y, model=model)
                    train_loss[model_idx].append(loss.detach())

                    if ((epoch == (self.args.train_epochs-1)) and (i == (train_steps-1))) or ((self.current_epoch == 'ising') and (i == (train_steps-1))):
                        
                        if self.args.ising_type == "diag_saliency_scores":
                            saliency_scores = {}  # Dictionary to store saliency scores for each parameter
                            for name, param in model.named_parameters():
                                if 'mean_weight' in name:
                                    _hessian_t0 = time.perf_counter()
                                    diag_hessian = exact_hessian_diag(
                                        loss, param,
                                        block_size=getattr(self.args, 'hessian_block_size', 1024),
                                    )
                                    exact_hessian_seconds += time.perf_counter() - _hessian_t0
                                    # Store saliency scores
                                    saliency_scores[name] = (0.5 * diag_hessian * (param ** 2)).detach()

                    # Preserve the paper update ordering. The cross-model
                    # similarity term writes gradients to every model, so all
                    # optimizers must be cleared before each model's backward.
                    for optimizer in model_optim:
                        optimizer.zero_grad()

                    loss.backward()  # Backpropagation

                    model_optim[model_idx].step()  # Update model

                if (i + 1) % 100 == 0:
                    avg_losses = [torch.stack(losses).mean().item() for losses in train_loss]
                    print(f"\titers: {i + 1}, epoch: {epoch + 1} | loss for each model: {avg_losses}")
                    speed = (time.time() - time_now) / iter_count
                    print('\tspeed: {:.4f}s/iter'.format(speed))
                    iter_count = 0
                    time_now = time.time()    

            epoch_elapsed = time.time() - epoch_time
            phase_seconds[phase] += epoch_elapsed
            print("Epoch: {} cost time: {}".format(epoch+1, epoch_elapsed))

            # Validation and early stopping          
            train_loss_avg = [torch.stack(losses).mean().item() for losses in train_loss]
            vali_loss_avg = [self.vali(vali_loader, criterion, model) for model in self.models]  # Pass each model
            test_loss_avg = [self.vali(test_loader, criterion, model) for model in self.models]  # Pass each model

            self.t_loss_tracker.append(train_loss_avg)
            self.v_loss_tracker.append(vali_loss_avg)
            self.s_loss_tracker.append(test_loss_avg)
            
            print(f"Epoch: {epoch + 1}, Train Loss: {train_loss_avg}, Vali Loss: {vali_loss_avg}, Test Loss: {test_loss_avg}")
            early_stopping(vali_loss_avg, self.models, ckpt_base, phase)  # Early stopping on model[0] as reference
            if early_stopping.early_stop:
                print("Early stopping")
                break

            # Adjust learning rates for each optimizer
            if getattr(self.args, 'method', None) != 'sparse_vd':
                for optimizer in model_optim:
                    adjust_learning_rate(optimizer, epoch + 1, self.args)

        # Save all M models separately
        for idx, model in enumerate(self.models):
            best_model_path = f"{ckpt_base}_model_{idx}.pth"
            model.load_state_dict(torch.load(best_model_path))
            state_dict = model.module.state_dict() if isinstance(model, DataParallel) else model.state_dict()
            torch.save(state_dict, best_model_path)  # Save each model's state dict     
        
        # ------------------------------------------------------------------
        #                 FINALISE   R U N   S U M M A R Y
        # ------------------------------------------------------------------
        # Dataset & split sizes -------------------------------------------
        self._run_stats["dataset"]       = self.args.dataset
        self._run_stats["train_samples"] = len(train_data_normal)
        self._run_stats["val_samples"]   = len(vali_data_normal)
        self._run_stats["test_samples"]  = len(test_data_normal)

        # Final-epoch errors (average CE losses already tracked) ----------
        # Each entry is a list of length = num_models
        self._run_stats["train_error"] = self.t_loss_tracker[-1]
        self._run_stats["val_error"]   = self.v_loss_tracker[-1]
        self._run_stats["test_error"]  = self.s_loss_tracker[-1]

        # ----------  accuracy on last epoch  ----------
        train_acc = [self._calc_accuracy(train_loader_normal, m) for m in self.models]
        val_acc   = [self._calc_accuracy(vali_loader_normal,  m) for m in self.models]
        test_acc  = [self._calc_accuracy(test_loader_normal,   m) for m in self.models]

        self._run_stats["train_acc"] = train_acc
        self._run_stats["val_acc"]   = val_acc
        self._run_stats["test_acc"]  = test_acc

        self._run_stats["train_err"] = [100 - a for a in train_acc]
        self._run_stats["val_err"]   = [100 - a for a in val_acc]
        self._run_stats["test_err"]  = [100 - a for a in test_acc]

        # Parameter counts & Ising statistics -----------------------------
        # Full parameter count (unaffected by masking; pruning is tracked
        # separately below via ising_dropped / total_potential).
        total_params = sum(p.numel() for p in self.models[0].parameters())
        self._run_stats["num_parameters"] = total_params
        self._run_stats["ising_expected_dropped"]  = getattr(self, "ising_expec_params", 0)
        self._run_stats["ising_dropped"]  = getattr(self, "ising_params", 0)

        sparse_vd_dropped = 0
        sparse_vd_total = 0
        for module in self.models[0].modules():
            if isinstance(module, SparseVDLinear):
                pruned, total = module.sparsity_stats()
                sparse_vd_dropped += pruned
                sparse_vd_total += total

        self._run_stats["sparse_vd_dropped"] = sparse_vd_dropped
        self._run_stats["sparse_vd_sparsity"] = (
            sparse_vd_dropped / sparse_vd_total if sparse_vd_total else 0.0
        )
        self._run_stats["sparse_vd_final_kl_weight"] = getattr(
            self, "_sparse_vd_kl_weight", 0.0
        )
        self._run_stats["total_potential"] = (
            sparse_vd_total
            if sparse_vd_total
            else getattr(self, "total_maskable", 0)
        )
        self._run_stats["pilot_sec"] = phase_seconds["pilot"]
        self._run_stats["ising_sec"] = phase_seconds["ising"]
        self._run_stats["fine_tuning_sec"] = phase_seconds["fine-tuning"]
        self._run_stats["exact_hessian_sec"] = exact_hessian_seconds
        prior_reference_n = float(getattr(self.args, 'prior_reference_n', 300.0))
        prior_reference_weight_decay = float(
            getattr(
                self.args,
                'prior_reference_weight_decay',
                getattr(self.args, 'kl_pen', 1e-6),
            )
        )
        prior_variance = self._ising_prior_variance()
        self._run_stats["prior_reference_n"] = prior_reference_n
        self._run_stats["prior_reference_weight_decay"] = prior_reference_weight_decay
        self._run_stats["prior_variance"] = prior_variance
        self._run_stats["prior_std"] = float(np.sqrt(prior_variance))

        self._run_stats["final_layer_mask_mode"] = final_layer_mask_mode

        # Ablation-only diagnostics: preserve the historical output schema otherwise.
        if hasattr(self.args, "ising_structural_arm") and self.args.ising_epochs > 0:
            import json
            expected, total, layers = expected_mask_sparsity(self.models[0])
            if total != self._run_stats["total_potential"]:
                raise RuntimeError("Averaged-mask count differs from total_potential")
            self._run_stats["structural_multiplier"] = structural_multiplier(structural_arm)
            self._run_stats["split_seed"] = int(self.args.split_seed)
            self._run_stats["posterior_expected_dropped"] = expected
            self._run_stats["posterior_expected_dropped_pct"] = 100.0 * expected / total
            self._run_stats["posterior_layer_sparsity_json"] = json.dumps(layers, sort_keys=True)

        return self.models
