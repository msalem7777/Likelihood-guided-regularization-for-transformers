"""Run the proposed-method sensitivity study at every paper training size.

The study varies one factor at a time around the reported default
``dropconnect_delta=0.5`` and ``posterior_log_std=-4``.  It contains 234 runs:

* 13 dataset/training-size conditions from the submitted paper, including
  CIFAR-100 with 40,000 training examples;
* 6 one-factor-at-a-time parameter settings; and
* 3 matched random seeds.

The two components of BBBLinear's Gaussian-mixture posterior share one
conditional standard deviation.  Consequently ``posterior_log_std`` is the
model's spike-and-slab variance sensitivity parameter; this runner does not
invent separate component variances or change the variational family.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from examples.paper_full_reproduction import (
    RunSpec,
    matrix_summary,
    run_one,
    validate_completed_run,
)
from examples.reviewer_experiments import DATASET_TOTALS, build_args


SENSITIVITY_DATASET_SIZES: dict[str, tuple[int, ...]] = {
    "mnist": (300, 6_000, 18_000),
    "fashionmnist": (300, 6_000, 18_000),
    "cifar10": (250, 5_000, 15_000),
    "cifar100": (250, 5_000, 15_000, 40_000),
}
SENSITIVITY_CONFIGS: tuple[tuple[float, float], ...] = (
    (0.10, -4.0),
    (0.25, -4.0),
    (0.50, -4.0),
    (0.75, -4.0),
    (0.50, -5.0),
    (0.50, -3.0),
)
SENSITIVITY_SEEDS = (0, 1, 2)
EXPECTED_SENSITIVITY_RUNS = 234


def _fraction_for_exact_floor_count(count: int, total: int) -> float:
    """Return a fraction for which ``int(total * fraction) == count``.

    The data loader converts split fractions to counts with ``int``.  Moving
    one floating-point step into the valid interval avoids boundary rounding
    such as CIFAR-100 40,000 becoming 40,001 training examples.
    """
    if not 0 <= count < total:
        raise ValueError(f"count must be in [0, {total}); received {count}")
    fraction = math.nextafter(count / total, 1.0)
    observed = int(total * fraction)
    if observed != count:
        raise ArithmeticError(
            f"Could not represent exact floor count {count}/{total}; got {observed}."
        )
    return fraction


def exact_split_counts(dataset: str, train_samples: int) -> tuple[int, int, int]:
    """Return the intended exact train/validation/test counts."""
    total = DATASET_TOTALS[dataset]
    test_samples = total // 10
    validation_samples = total - test_samples - train_samples
    if validation_samples < 0:
        raise ValueError(
            f"train_samples={train_samples} leaves a negative validation split "
            f"for {dataset}."
        )
    return train_samples, validation_samples, test_samples


def build_sensitivity_args(spec: RunSpec, output_root: Path) -> argparse.Namespace:
    """Build trainer arguments with exact integer split counts."""
    args = build_args(spec, output_root)
    train_samples, validation_samples, test_samples = exact_split_counts(
        spec.dataset, spec.train_samples
    )
    total = DATASET_TOTALS[spec.dataset]
    args.val_split = _fraction_for_exact_floor_count(validation_samples, total)
    args.test_split = _fraction_for_exact_floor_count(test_samples, total)

    observed_validation = int(total * args.val_split)
    observed_test = int(total * args.test_split)
    observed_train = total - observed_validation - observed_test
    if (observed_train, observed_validation, observed_test) != (
        train_samples,
        validation_samples,
        test_samples,
    ):
        raise ArithmeticError("Exact split construction failed.")
    return args


def build_sensitivity_matrix() -> list[RunSpec]:
    """Return the immutable 234-entry all-size sensitivity matrix."""
    specs: list[RunSpec] = []
    for dataset, training_sizes in SENSITIVITY_DATASET_SIZES.items():
        for train_samples in training_sizes:
            for dropconnect_delta, posterior_log_std in SENSITIVITY_CONFIGS:
                for seed in SENSITIVITY_SEEDS:
                    specs.append(
                        RunSpec(
                            study="paper_sensitivity_all_sizes",
                            dataset=dataset,
                            train_samples=train_samples,
                            seed=seed,
                            method="ising_lm",
                            pilot_epochs=1,
                            ising_epochs=70,
                            dropconnect_delta=dropconnect_delta,
                            posterior_log_std=posterior_log_std,
                            calibration_mc=100,
                        )
                    )
    if len(specs) != EXPECTED_SENSITIVITY_RUNS:
        raise RuntimeError(
            f"Built {len(specs)} sensitivity runs; "
            f"expected {EXPECTED_SENSITIVITY_RUNS}."
        )
    return specs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        default="paper_sensitivity_all_sizes_results",
        help="Unique result root for this hardware replica.",
    )
    parser.add_argument("--run-index", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    cli = parse_args()
    specs = build_sensitivity_matrix()
    if cli.run_index is None:
        if cli.validate_only:
            raise SystemExit("--validate-only requires --run-index")
        print(json.dumps(matrix_summary(specs), indent=2, sort_keys=True))
        print(
            "Validated all-size sensitivity matrix: "
            f"{len(specs)} runs; no training started."
        )
        return

    if not 0 <= cli.run_index < len(specs):
        raise SystemExit(
            f"--run-index must be in [0, {len(specs) - 1}]; "
            f"received {cli.run_index}"
        )
    spec = specs[cli.run_index]
    output_root = Path(cli.output_root)
    if cli.dry_run:
        args = build_sensitivity_args(spec, output_root)
        total = DATASET_TOTALS[spec.dataset]
        print(
            json.dumps(
                {
                    "global_index": cli.run_index,
                    **asdict(spec),
                    "loader_train_samples": total
                    - int(total * args.val_split)
                    - int(total * args.test_split),
                    "loader_validation_samples": int(total * args.val_split),
                    "loader_test_samples": int(total * args.test_split),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return
    if cli.validate_only:
        validate_completed_run(cli.run_index, spec, output_root)
        print(f"Validated completed sensitivity run {cli.run_index:04d}.")
        return

    final_directory = run_one(
        cli.run_index,
        spec,
        output_root,
        args_builder=build_sensitivity_args,
    )
    validate_completed_run(cli.run_index, spec, output_root)
    print(
        f"Completed and validated sensitivity run {cli.run_index:04d}: "
        f"{final_directory}"
    )


if __name__ == "__main__":
    main()
