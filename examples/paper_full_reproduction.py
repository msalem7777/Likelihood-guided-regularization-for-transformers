"""Run the complete paper experiment grid plus Sparse Variational Dropout.

This runner deliberately reuses the reviewer-ready ``RunSpec`` and
``build_args`` implementation so the corrected likelihood-guided algorithm,
model construction, training schedules, and Sparse VD policy remain defined in
one place.  It adds the complete ten-split paper grid, the five metrics reported
in the paper, calibration metrics, and per-sample prediction artifacts.

Every array task writes into a private staging directory.  The directory is
renamed atomically only after all artifacts pass validation, so interrupted
attempts are preserved under ``incomplete/`` and can never masquerade as a
completed run or overwrite an earlier result.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
os.chdir(REPO_ROOT)
sys.path.insert(0, str(REPO_ROOT))

from examples.reviewer_experiments import (
    RunSpec,
    build_args,
    hardware_metadata,
    seed_everything,
)
from main.VisionTransformer_Trainer import VisionTransformerTrainer
from utils.metrics import multiclass_calibration_metrics


PAPER_DATASET_SIZES: dict[str, tuple[int, ...]] = {
    "mnist": (300, 6_000, 18_000),
    "fashionmnist": (300, 6_000, 18_000),
    "cifar10": (250, 5_000, 15_000),
    "cifar100": (250, 5_000, 15_000),
}
PAPER_REGULARIZATION_VALUES = (0.1, 0.5)
PAPER_METHODS = ("ising_lm", "dropout", "dropconnect")
PAPER_SEEDS = tuple(range(10))
EXPECTED_RUNS = 840


def build_paper_matrix() -> list[RunSpec]:
    """Return 720 paper-table runs followed by 120 Sparse VD runs."""
    specs: list[RunSpec] = []

    for dataset, training_sizes in PAPER_DATASET_SIZES.items():
        for train_samples in training_sizes:
            for regularization in PAPER_REGULARIZATION_VALUES:
                for method in PAPER_METHODS:
                    for seed in PAPER_SEEDS:
                        common = dict(
                            study="paper_full_reproduction",
                            dataset=dataset,
                            train_samples=train_samples,
                            seed=seed,
                            method=method,
                            calibration_mc=100,
                        )
                        if method == "ising_lm":
                            spec = RunSpec(
                                **common,
                                pilot_epochs=1,
                                ising_epochs=70,
                                dropconnect_delta=regularization,
                            )
                        elif method == "dropout":
                            spec = RunSpec(
                                **common,
                                pilot_epochs=71,
                                ising_epochs=0,
                                dropconnect_delta=0.0,
                                dropout=regularization,
                            )
                        else:
                            spec = RunSpec(
                                **common,
                                pilot_epochs=71,
                                ising_epochs=0,
                                dropconnect_delta=0.0,
                                p_bayes=regularization,
                            )
                        specs.append(spec)

    # Sparse VD has no 0.1/0.5 parameter.  One matched run per dataset, size,
    # and split is reused as the baseline in both regularization tables.
    for dataset, training_sizes in PAPER_DATASET_SIZES.items():
        is_mnist_family = dataset in ("mnist", "fashionmnist")
        schedule = (
            "author_mnist_linear_to_zero"
            if is_mnist_family
            else "author_cifar_linear_after_100"
        )
        for train_samples in training_sizes:
            for seed in PAPER_SEEDS:
                specs.append(
                    RunSpec(
                        study="paper_full_reproduction",
                        dataset=dataset,
                        train_samples=train_samples,
                        seed=seed,
                        method="sparse_vd",
                        pilot_epochs=200,
                        ising_epochs=0,
                        dropconnect_delta=0.0,
                        sparse_vd_log_alpha_clip=8.0,
                        sparse_vd_train_clip=is_mnist_family,
                        sparse_vd_kl_delay_epochs=5,
                        sparse_vd_kl_warmup_epochs=15,
                        sparse_vd_lr_schedule=schedule,
                        calibration_mc=100,
                    )
                )

    if len(specs) != EXPECTED_RUNS:
        raise RuntimeError(f"Built {len(specs)} runs; expected {EXPECTED_RUNS}.")
    return specs


def paper_regularization(spec: RunSpec) -> float | None:
    """Return the table hyperparameter, or None for Sparse VD."""
    if spec.method == "ising_lm":
        return spec.dropconnect_delta
    if spec.method == "dropout":
        return spec.dropout
    if spec.method == "dropconnect":
        return spec.p_bayes
    return None


def macro_one_vs_rest_metrics(
    predicted: np.ndarray,
    true: np.ndarray,
    num_classes: int,
) -> dict[str, float]:
    """Compute the five paper metrics using macro one-vs-rest averaging.

    "Macro" means that every class contributes equally, regardless of how many
    test examples belong to it.  False-positive rate is computed independently
    for each class as FP/(FP+TN), then averaged across classes.
    """
    predicted = np.asarray(predicted, dtype=np.int64)
    true = np.asarray(true, dtype=np.int64)
    if predicted.shape != true.shape or predicted.ndim != 1:
        raise ValueError("predicted and true must be matching one-dimensional arrays")

    recalls: list[float] = []
    precisions: list[float] = []
    f1_scores: list[float] = []
    false_positive_rates: list[float] = []

    for class_index in range(num_classes):
        predicted_positive = predicted == class_index
        actual_positive = true == class_index
        true_positive = int(np.sum(predicted_positive & actual_positive))
        false_positive = int(np.sum(predicted_positive & ~actual_positive))
        false_negative = int(np.sum(~predicted_positive & actual_positive))
        true_negative = int(np.sum(~predicted_positive & ~actual_positive))

        recall_denominator = true_positive + false_negative
        precision_denominator = true_positive + false_positive
        fpr_denominator = false_positive + true_negative

        recall = true_positive / recall_denominator if recall_denominator else 0.0
        precision = true_positive / precision_denominator if precision_denominator else 0.0
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        fpr = false_positive / fpr_denominator if fpr_denominator else 0.0

        recalls.append(recall)
        precisions.append(precision)
        f1_scores.append(f1)
        false_positive_rates.append(fpr)

    return {
        "accuracy": float(np.mean(predicted == true)),
        "recall_macro": float(np.mean(recalls)),
        "precision_macro": float(np.mean(precisions)),
        "f1_macro": float(np.mean(f1_scores)),
        "fpr_macro": float(np.mean(false_positive_rates)),
    }


def _write_csv(path: Path, row: dict[str, object]) -> None:
    """Write one metrics row inside a private staging directory."""
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)


def _save_prediction_artifact(
    path: Path,
    *,
    true: np.ndarray,
    deterministic_predicted: np.ndarray,
    deterministic_probabilities: np.ndarray,
    mc_predicted: np.ndarray,
    mc_mean_probabilities: np.ndarray,
    mc_vote_entropy_bits: np.ndarray,
) -> None:
    """Save all arrays required to recreate entropy and calibration figures."""
    clipped = np.clip(mc_mean_probabilities, 1e-12, 1.0)
    predictive_entropy_bits = -np.sum(clipped * np.log2(clipped), axis=1)
    mc_correct = mc_predicted == true

    arrays = {
        "true_label": np.asarray(true, dtype=np.int16),
        "deterministic_predicted_label": np.asarray(
            deterministic_predicted, dtype=np.int16
        ),
        "deterministic_probabilities": np.asarray(
            deterministic_probabilities, dtype=np.float32
        ),
        "mc_predicted_label": np.asarray(mc_predicted, dtype=np.int16),
        "mc_mean_probabilities": np.asarray(mc_mean_probabilities, dtype=np.float32),
        "mc_vote_entropy_bits": np.asarray(mc_vote_entropy_bits, dtype=np.float32),
        "mc_predictive_entropy_bits": np.asarray(
            predictive_entropy_bits, dtype=np.float32
        ),
        "mc_correct": np.asarray(mc_correct, dtype=np.uint8),
    }
    for name, array in arrays.items():
        if not np.all(np.isfinite(array)):
            raise FloatingPointError(f"Prediction artifact {name} contains NaN or Inf")

    with path.open("xb") as handle:
        np.savez_compressed(handle, **arrays)


def run_one(
    global_index: int,
    spec: RunSpec,
    output_root: Path,
    *,
    args_builder: Callable[[RunSpec, Path], argparse.Namespace] = build_args,
) -> Path:
    """Train one specification and atomically publish its completed directory."""
    final_parent = output_root / "runs"
    incomplete_parent = output_root / "incomplete"
    final_parent.mkdir(parents=True, exist_ok=True)
    incomplete_parent.mkdir(parents=True, exist_ok=True)

    final_directory = final_parent / f"run_{global_index:04d}"
    if final_directory.exists():
        raise FileExistsError(f"Completed directory already exists: {final_directory}")

    job_id = os.environ.get("SLURM_JOB_ID", "manual")
    stage_directory = incomplete_parent / (
        f"run_{global_index:04d}_job_{job_id}_pid_{os.getpid()}_{time.time_ns()}"
    )
    stage_directory.mkdir()

    try:
        seed_everything(spec.seed)
        args = args_builder(spec, stage_directory)
        args.path = str(stage_directory / "trainer_artifacts")

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        trainer = VisionTransformerTrainer(args)
        training_started = time.perf_counter()
        trainer.train()
        train_wall_sec = time.perf_counter() - training_started

        deterministic_started = time.perf_counter()
        deterministic_frame = trainer.predict_with_probs()[0]
        deterministic_test_sec = time.perf_counter() - deterministic_started

        true = deterministic_frame["true_label"].to_numpy(dtype=np.int64)
        deterministic_predicted = deterministic_frame["pred_label"].to_numpy(
            dtype=np.int64
        )
        probability_columns = [
            f"prob_class_{class_index}" for class_index in range(args.num_classes)
        ]
        deterministic_probabilities = deterministic_frame[probability_columns].to_numpy(
            dtype=float
        )

        mc_started = time.perf_counter()
        mc_frame = trainer.predict_mc_posterior_weight_sampling_quantiles(
            n_mc=spec.calibration_mc,
            n_quantiles=2,
            chunk_size=512,
        )[0]
        mc_test_sec = time.perf_counter() - mc_started

        mc_probability_columns = [
            f"mc_prob_mean_class_{class_index}"
            for class_index in range(args.num_classes)
        ]
        mc_mean_probabilities = mc_frame[mc_probability_columns].to_numpy(dtype=float)
        mc_true = mc_frame["true_label"].to_numpy(dtype=np.int64)
        if not np.array_equal(true, mc_true):
            raise RuntimeError("Deterministic and Monte Carlo test-label order differs")
        calibration = multiclass_calibration_metrics(
            mc_mean_probabilities,
            true,
            n_bins=spec.calibration_bins,
        )

        # The historical paper analysis computed Accuracy, Recall, Precision,
        # F1, and FPR from the modal class across 100 posterior samples.
        mc_predicted = mc_frame["mc_pred_mode"].to_numpy(dtype=np.int64)
        mc_vote_entropy_bits = mc_frame["mc_pred_entropy"].to_numpy(dtype=float)
        paper_metrics = macro_one_vs_rest_metrics(
            mc_predicted,
            true,
            args.num_classes,
        )

        _save_prediction_artifact(
            stage_directory / "predictions.npz",
            true=true,
            deterministic_predicted=deterministic_predicted,
            deterministic_probabilities=deterministic_probabilities,
            mc_predicted=mc_predicted,
            mc_mean_probabilities=mc_mean_probabilities,
            mc_vote_entropy_bits=mc_vote_entropy_bits,
        )

        stats = trainer.get_run_stats()
        flattened_stats = {
            key: (value[0] if isinstance(value, list) else value)
            for key, value in stats.items()
        }
        metrics: dict[str, object] = {
            "global_index": global_index,
            "paper_regularization": paper_regularization(spec),
            **asdict(spec),
            **paper_metrics,
            **flattened_stats,
            "final_test_accuracy": 100.0 * paper_metrics["accuracy"],
            "train_wall_sec": train_wall_sec,
            "deterministic_test_sec": deterministic_test_sec,
            "mc_test_sec": mc_test_sec,
            "ece": calibration["ece"],
            "mce": calibration["mce"],
            "brier": calibration["brier"],
            "peak_gpu_gib": (
                torch.cuda.max_memory_allocated() / 1024**3
                if torch.cuda.is_available()
                else 0.0
            ),
            **hardware_metadata(),
        }
        _write_csv(stage_directory / "metrics.csv", metrics)
        with (stage_directory / "spec.json").open("x", encoding="utf-8") as handle:
            json.dump(
                {
                    "global_index": global_index,
                    "paper_regularization": paper_regularization(spec),
                    **asdict(spec),
                },
                handle,
                indent=2,
                sort_keys=True,
            )
            handle.write("\n")

        stage_directory.rename(final_directory)
        return final_directory
    except Exception:
        print(
            f"Incomplete attempt preserved without modification: {stage_directory}",
            flush=True,
        )
        raise


def validate_completed_run(
    global_index: int,
    spec: RunSpec,
    output_root: Path,
) -> None:
    """Validate one completed directory without modifying it."""
    directory = output_root / "runs" / f"run_{global_index:04d}"
    metrics_path = directory / "metrics.csv"
    predictions_path = directory / "predictions.npz"
    spec_path = directory / "spec.json"
    for path in (metrics_path, predictions_path, spec_path):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty completed artifact: {path}")

    with metrics_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1:
        raise ValueError(f"{metrics_path} contains {len(rows)} rows; expected one")
    row = rows[0]
    if int(row["global_index"]) != global_index:
        raise ValueError(f"{metrics_path} has the wrong global_index")
    for key, expected_value in asdict(spec).items():
        if str(row[key]) != str(expected_value):
            raise ValueError(
                f"{metrics_path}: {key}={row[key]!r}; expected {expected_value!r}"
            )

    required_finite = (
        "accuracy",
        "recall_macro",
        "precision_macro",
        "f1_macro",
        "fpr_macro",
        "final_test_accuracy",
        "train_wall_sec",
        "deterministic_test_sec",
        "mc_test_sec",
        "ece",
        "mce",
        "brier",
        "peak_gpu_gib",
    )
    for key in required_finite:
        value = float(row[key])
        if not math.isfinite(value):
            raise FloatingPointError(f"{metrics_path}: {key} is nonfinite")

    with np.load(predictions_path) as artifact:
        required_arrays = {
            "true_label",
            "deterministic_predicted_label",
            "deterministic_probabilities",
            "mc_predicted_label",
            "mc_mean_probabilities",
            "mc_vote_entropy_bits",
            "mc_predictive_entropy_bits",
            "mc_correct",
        }
        if set(artifact.files) != required_arrays:
            raise ValueError(
                f"{predictions_path} arrays differ from the required artifact schema"
            )
        sample_count = artifact["true_label"].shape[0]
        if sample_count == 0:
            raise ValueError(f"{predictions_path} contains no test samples")
        for name in required_arrays:
            array = artifact[name]
            if array.shape[0] != sample_count:
                raise ValueError(f"{predictions_path}: {name} has inconsistent rows")
            if not np.all(np.isfinite(array)):
                raise FloatingPointError(f"{predictions_path}: {name} is nonfinite")


def matrix_summary(specs: list[RunSpec]) -> dict[str, object]:
    return {
        "total": len(specs),
        "by_method": dict(sorted(Counter(spec.method for spec in specs).items())),
        "by_dataset": dict(sorted(Counter(spec.dataset for spec in specs).items())),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", default="paper_full_results")
    parser.add_argument("--run-index", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    cli = parse_args()
    specs = build_paper_matrix()

    if cli.run_index is None:
        if cli.validate_only:
            raise SystemExit("--validate-only requires --run-index")
        print(json.dumps(matrix_summary(specs), indent=2, sort_keys=True))
        print(f"Validated complete paper matrix: {len(specs)} runs; no training started.")
        return

    if not 0 <= cli.run_index < len(specs):
        raise SystemExit(
            f"--run-index must be in [0, {len(specs) - 1}]; received {cli.run_index}"
        )

    spec = specs[cli.run_index]
    output_root = Path(cli.output_root)
    if cli.dry_run:
        print(
            json.dumps(
                {
                    "global_index": cli.run_index,
                    "paper_regularization": paper_regularization(spec),
                    **asdict(spec),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return
    if cli.validate_only:
        validate_completed_run(cli.run_index, spec, output_root)
        print(f"Validated completed run {cli.run_index:04d}.")
        return

    final_directory = run_one(cli.run_index, spec, output_root)
    validate_completed_run(cli.run_index, spec, output_root)
    print(f"Completed and validated run {cli.run_index:04d}: {final_directory}")


if __name__ == "__main__":
    main()
