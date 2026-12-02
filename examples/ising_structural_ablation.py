"""Matched structural-sign ablation using the final paper reproduction runner.

Indices 0--8: CIFAR-10, N=5000, delta=0.5, three seeds, three arms.
Indices 9--17: same experiment with delta=0.1.
The dataset and training count may be overridden for follow-up studies, but
use a separate output root for each dataset and training count.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from examples.reviewer_experiments import RunSpec, build_args
from examples.paper_full_reproduction import (
    PAPER_DATASET_SIZES, run_one, validate_completed_run,
)
from utils.ising_structure import STRUCTURAL_MULTIPLIERS, structural_multiplier

ARMS = ("legacy", "corrected", "independent")
DELTAS = (0.5, 0.1)
SEEDS = (0, 1, 2)
METRICS = ("accuracy", "ece", "mce", "brier", "posterior_expected_dropped_pct",
           "val_acc", "train_wall_sec")


@dataclass(frozen=True)
class AblationSpec(RunSpec):
    """Record the treatment arm in both metrics.csv and spec.json."""
    structural_arm: str = "legacy"


def build_matrix(dataset="cifar10", train_samples=5000):
    """Match the paper's three seeds and use both published baseline deltas."""
    if dataset not in PAPER_DATASET_SIZES or train_samples not in PAPER_DATASET_SIZES[dataset]:
        raise ValueError(f"Not a paper dataset/size combination: {dataset}/{train_samples}")
    return [AblationSpec(
        study="ising_structural_ablation", dataset=dataset,
        train_samples=train_samples, seed=seed, method="ising_lm",
        pilot_epochs=1, ising_epochs=70, fine_tune_epochs=0,
        dropconnect_delta=delta, posterior_log_std=-4.0,
        mc_samples=128, calibration_mc=100, calibration_bins=15,
        structural_arm=arm,
    ) for delta in DELTAS for seed in SEEDS for arm in ARMS]


def ablation_args(spec, stage_directory, *, data_path=None):
    """Reuse the canonical argument builder; only the signed field is varied."""
    args = build_args(spec, stage_directory)
    args.ising_structural_arm = spec.structural_arm
    structural_multiplier(spec.structural_arm)
    args.final_layer_mask_mode = "full"
    if data_path is not None:
        args.data_path = str(data_path)
    return args


def read_completed(index, spec, output_root):
    """Validate the canonical artifacts and the extra ablation diagnostics."""
    validate_completed_run(index, spec, output_root)
    path = output_root / "runs" / f"run_{index:04d}" / "metrics.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    if row["final_layer_mask_mode"] != "full":
        raise ValueError(f"Wrong final-layer mask mode in {path}")
    if int(row["structural_multiplier"]) != structural_multiplier(spec.structural_arm):
        raise ValueError(f"Wrong structural multiplier in {path}")
    if int(row["split_seed"]) != spec.seed:
        raise ValueError(f"Wrong split seed in {path}")
    for key in METRICS:
        if not math.isfinite(float(row[key])):
            raise ValueError(f"Nonfinite {key} in {path}")
    if not 0 <= float(row["posterior_expected_dropped_pct"]) <= 100:
        raise ValueError(f"Invalid expected sparsity in {path}")
    return row


def write_table(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean_sd(values):
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else ""


def summarize(specs, output_root):
    """Report only matched complete triplets; never silently mix incomplete arms."""
    rows = []
    missing = []
    for index, spec in enumerate(specs):
        if not (output_root / "runs" / f"run_{index:04d}").exists():
            missing.append(index)
            continue
        rows.append(read_completed(index, spec, output_root))
    output_root.mkdir(parents=True, exist_ok=True)
    write_table(output_root / "all_completed_runs.csv", rows)
    lookup = {(float(r["dropconnect_delta"]), int(r["seed"]), r["structural_arm"]): r for r in rows}
    arm_rows, difference_rows, pair_rows = [], [], []
    for delta in DELTAS:
        matched = [seed for seed in SEEDS if all((delta, seed, arm) in lookup for arm in ARMS)]
        if not matched:
            continue
        for seed in matched:
            reference = lookup[(delta, seed, "legacy")]
            for arm in ARMS[1:]:
                current = lookup[(delta, seed, arm)]
                # Same data partition, nominal train size, and test size across arms.
                for k in ("train_samples", "val_samples", "test_samples", "split_seed"):
                    if reference[k] != current[k]:
                        raise ValueError(f"Unmatched partition metadata: {delta}, {seed}, {arm}, {k}")
                pair_rows.append({"delta": delta, "seed": seed, "arm": arm, **{
                    f"{m}_minus_legacy": float(current[m]) - float(reference[m]) for m in METRICS
                }})
        for arm in ARMS:
            group = [lookup[(delta, seed, arm)] for seed in matched]
            summary = {"delta": delta, "arm": arm, "matched_seeds": len(matched)}
            for m in METRICS:
                summary[f"{m}_mean"], summary[f"{m}_sd"] = mean_sd([float(r[m]) for r in group])
            arm_rows.append(summary)
            if arm != "legacy":
                diff = {"delta": delta, "arm_minus_legacy": arm, "matched_seeds": len(matched)}
                for m in METRICS:
                    values = [float(lookup[(delta, seed, arm)][m]) - float(lookup[(delta, seed, "legacy")][m]) for seed in matched]
                    diff[f"{m}_difference_mean"], diff[f"{m}_difference_sd"] = mean_sd(values)
                difference_rows.append(diff)
    write_table(output_root / "matched_arm_summary.csv", arm_rows)
    write_table(output_root / "paired_differences.csv", pair_rows)
    write_table(output_root / "paired_difference_summary.csv", difference_rows)
    print(json.dumps({"completed": len(rows), "total": len(specs), "missing_indices": missing,
                      "matched_arm_summary": arm_rows, "paired_difference_summary": difference_rows}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="cifar10", choices=tuple(PAPER_DATASET_SIZES))
    parser.add_argument("--train-samples", type=int, default=5000)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--data-path", type=Path, help="Existing torchvision data root for the selected dataset")
    parser.add_argument("--run-index", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--validate-only", action="store_true")
    mode.add_argument("--summarize", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true", help="Explicitly allow CPU training")
    cli = parser.parse_args()
    specs = build_matrix(cli.dataset, cli.train_samples)
    output_root = (cli.output_root or Path(f"ising_structural_ablation_{cli.dataset}_n{cli.train_samples}")).resolve()
    if cli.summarize:
        summarize(specs, output_root)
        return
    if cli.run_index is None:
        if cli.validate_only:
            parser.error("--validate-only requires --run-index")
        print(json.dumps([{"global_index": i, **asdict(s)} for i, s in enumerate(specs)], indent=2))
        return
    if not 0 <= cli.run_index < len(specs):
        parser.error(f"--run-index must be between 0 and {len(specs)-1}")
    spec = specs[cli.run_index]
    if cli.dry_run:
        print(json.dumps({"global_index": cli.run_index, **asdict(spec)}, indent=2))
        return
    if cli.validate_only:
        read_completed(cli.run_index, spec, output_root)
        print(f"Validated completed run {cli.run_index:04d}")
        return
    import torch
    if not torch.cuda.is_available() and not cli.allow_cpu:
        raise RuntimeError("No CUDA GPU detected. Use an allocated GPU or explicitly pass --allow-cpu.")
    data_path = cli.data_path.resolve() if cli.data_path is not None else None
    directory = run_one(cli.run_index, spec, output_root,
                        args_builder=lambda s, d: ablation_args(s, d, data_path=data_path))
    read_completed(cli.run_index, spec, output_root)
    print(f"Completed and validated run {cli.run_index:04d}: {directory}", flush=True)


if __name__ == "__main__":
    main()
