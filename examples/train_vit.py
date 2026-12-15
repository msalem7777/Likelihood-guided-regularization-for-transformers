"""Train one configurable ViT, not an experimental sweep."""
from argparse import ArgumentParser, Namespace
from pathlib import Path
import random
import sys

import numpy as np
import torch
from torchvision import datasets

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from main.VisionTransformer_Trainer import VisionTransformerTrainer
from utils.dual_checkpoint import restore_snapshot
from utils.ising_traversal import validate_depth

# Default architecture geometry is a convenience; it can be overridden.
DATASETS = {
    "mnist": (datasets.MNIST, 60000, 28, 7, 64, 8, 10),
    "fashionmnist": (datasets.FashionMNIST, 60000, 28, 7, 64, 8, 10),
    "cifar10": (datasets.CIFAR10, 50000, 32, 4, 128, 16, 10),
    "cifar100": (datasets.CIFAR100, 50000, 32, 4, 128, 16, 100),
}


def parser():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=DATASETS, default="mnist")
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--embed-dim", type=int)
    p.add_argument("--num-heads", type=int)
    p.add_argument("--patch-size", type=int)
    p.add_argument("--train-samples", type=int, default=300)
    p.add_argument("--pilot-epochs", type=int, default=1)
    p.add_argument("--ising-epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=20)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--delta", type=float, default=0.5)
    p.add_argument("--posterior-log-std", type=float, default=-4.0)
    p.add_argument("--mc-samples", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--data-root", type=Path, default=Path.home()/"lgr_data")
    p.add_argument("--output", type=Path, required=True)
    return p


def build_args(options):
    """Build the trainer's existing Namespace without campaign dependencies."""
    _, total, image, patch, embed, heads, classes = DATASETS[options.dataset]
    depth = validate_depth(options.depth)
    patch = patch if options.patch_size is None else options.patch_size
    embed = embed if options.embed_dim is None else options.embed_dim
    heads = heads if options.num_heads is None else options.num_heads
    if patch < 1 or image % patch or heads < 1 or embed < 2 or embed % heads:
        raise ValueError("Patch size must divide image size; heads must divide embedding width")
    if not 0 < options.train_samples < total - total//10:
        raise ValueError("Training count must leave a nonempty validation and test split")
    if min(options.pilot_epochs, options.ising_epochs, options.batch_size, options.mc_samples) < 1:
        raise ValueError("Epoch counts, batch size and MC samples must be positive")
    if not 0 < options.delta < 1 or not np.isfinite(options.learning_rate) or options.learning_rate <= 0:
        raise ValueError("Require 0 < delta < 1 and positive finite learning rate")
    if not np.isfinite(options.posterior_log_std):
        raise ValueError("Posterior log standard deviation must be finite")
    use_gpu = options.device != "cpu" and torch.cuda.is_available()
    if options.device == "cuda" and not use_gpu:
        raise RuntimeError("CUDA was requested but is unavailable")
    # The loader takes int(total * fraction). A quarter-count offset avoids
    # rounding just below an integer boundary without changing actual counts.
    val_count = total - total//10 - options.train_samples
    output = options.output.resolve()
    return Namespace(dataset=options.dataset, data_path=str(options.data_root.resolve()/options.dataset),
        img_size=image, patch_size=patch, embed_dim=embed, num_heads=heads,
        depth=depth, num_classes=classes, use_gpu=use_gpu, gpu=0,
        device=torch.device("cuda:0" if use_gpu else "cpu"), use_multi_gpu=False,
        device_ids=[0], num_models=1, method="ising_lm", dropout=0.0, p_bayes=0.0,
        train_epochs=options.pilot_epochs, ising_epochs=options.ising_epochs, addtl_ft=0,
        ising_type="LM_saliency_scores", ising_batch=False,
        ising_structural_arm="counteracting", ising_structural_normalization="incoming",
        final_layer_mask_mode="full", final_layer_likelihood_mode="paired_gaussian",
        dropconnect_delta=options.delta, posterior_log_std=options.posterior_log_std,
        prior_reference_n=300, prior_reference_weight_decay=1e-6,
        kl_pen=1e-6, lambda_weight1=1e-6, lambda_weight2=1e-6,
        learning_rate=options.learning_rate, lradj="type4", drop_thresh=0.5,
        batch_size=options.batch_size, num_workers=0, mc_samples=options.mc_samples,
        split_seed=options.seed, sim_seed=options.seed,
        val_split=(val_count+0.25)/total, test_split=0.10,
        checkpoints=str(output/"checkpoints"), path=str(output),
        disable_early_stopping=True)


def main():
    options = parser().parse_args()
    args = build_args(options)
    random.seed(options.seed)
    np.random.seed(options.seed)
    torch.manual_seed(options.seed)
    if args.use_gpu:
        torch.cuda.manual_seed_all(options.seed)
    # Never overwrite a user's previous fit.
    options.output.resolve().mkdir(parents=True, exist_ok=False)
    DATASETS[args.dataset][0](root=args.data_path, train=True, download=True)
    trainer = VisionTransformerTrainer(args)
    trainer.train()
    restore_snapshot(trainer, Path(args.checkpoints)/"best_validation.pth")
    trainer.evaluate(save_pred=False)
    print(f"Saved checkpoints and local metrics in {options.output.resolve()}")


if __name__ == "__main__":
    main()
