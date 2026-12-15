"""Matched 1,012-run outgoing-normalization experiment (both structural signs).

The old driver and result roots remain available. The two arms use the same
historical 506 specifications, including all seeds and evaluation protocols.
Bias means and paired fixed-scale Gaussian weight draws are enabled in both.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from examples import paper_full_reproduction as paper
from examples import paper_sensitivity_all_sizes as sensitivity
from examples import reviewer_experiments as reviewer
from main.VisionTransformer_Trainer import VisionTransformerTrainer
from utils.ising_structure import structural_multiplier


@dataclass(frozen=True)
class RerunSpec(reviewer.RunSpec):
    """Make the structural treatment and mask granularity part of the artifact."""
    structural_arm: str = "corrected"
    structural_normalization: str = "outgoing"
    final_layer_likelihood_mode: str = "paired_gaussian"
    final_layer_mask_mode: str = "full"
    evaluation_protocol: str = "paper"


@dataclass(frozen=True)
class Task:
    group: str
    index: int
    spec: RerunSpec
    exclusive_gpu: bool = True

    @property
    def key(self):
        return f"{self.group}__{self.index:04d}"

    def output_root(self, root):
        return root / self.group

    def directory(self, root):
        return self.output_root(root) / "runs" / f"run_{self.index:04d}"


def convert(spec, **overrides):
    return RerunSpec(**(asdict(spec) | overrides))


def build_tasks():
    """Use the exact archived study matrices, filtering only unaffected cells."""
    tasks = []
    for i, spec in enumerate(paper.build_paper_matrix()):
        if spec.method == "ising_lm":
            tasks.append(Task("main", i, convert(spec)))
    for i, spec in enumerate(sensitivity.build_sensitivity_matrix()):
        # The final manuscript excludes CIFAR-100 / 40,000.
        if spec.train_samples in paper.PAPER_DATASET_SIZES[spec.dataset]:
            tasks.append(Task("sensitivity", i, convert(spec)))
    for study in ("warmstart_cifar10", "warmstart_cifar10_fixed_ising"):
        for i, spec in enumerate(reviewer.build_study(study)):
            tasks.append(Task(study, i, convert(spec, evaluation_protocol="reviewer")))

    # Timing and diagonal-Hessian studies are intentionally not rerun.
    counts = Counter(t.group for t in tasks)
    assert counts == {"main": 240, "sensitivity": 216,
                      "warmstart_cifar10": 25, "warmstart_cifar10_fixed_ising": 25}, counts
    assert len({t.key for t in tasks}) == len(tasks)
    # The existing structural multiplier +1 is counteracting; -1 is reinforcing.
    # Prefix the group with the treatment so identical historical run indices
    # cannot collide on disk or in the shared work queue.
    base_tasks = tasks
    tasks = []
    for label, arm in (("counteracting", "legacy"), ("reinforcing", "corrected")):
        for t in base_tasks:
            tasks.append(Task(f"{label}__{t.group}", t.index,
                              RerunSpec(**(asdict(t.spec) | {"structural_arm": arm}))))
    assert len(tasks) == 1012
    assert len({t.key for t in tasks}) == len(tasks)
    return tasks


def build_args(task, spec, stage):
    """Preserve archived argument builders, changing only the signed field/mode."""
    builder = sensitivity.build_sensitivity_args if task.group.split("__", 1)[-1] == "sensitivity" else reviewer.build_args
    args = builder(spec, stage)
    args.ising_structural_arm = spec.structural_arm
    args.ising_structural_normalization = spec.structural_normalization
    args.final_layer_likelihood_mode = spec.final_layer_likelihood_mode
    args.final_layer_mask_mode = spec.final_layer_mask_mode
    # Existing datasets are shared read-only; do not download on 8 workers.
    args.data_path = str(ROOT / spec.dataset)
    args.path = str(stage / "trainer_artifacts")
    total = reviewer.DATASET_TOTALS[spec.dataset]
    observed_test = int(total * args.test_split)
    observed_val = int(total * args.val_split)
    assert observed_test == total // 10
    assert total - observed_test - observed_val == spec.train_samples
    assert args.split_seed == args.sim_seed == spec.seed
    return args


def save_json_atomic(path, value):
    temp = path.with_name(path.name + f".tmp.{os.getpid()}.{time.time_ns()}")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temp, path)


def write_rows(path, rows):
    """Write union-of-fields CSV; avoid mixing schemas or exposing partial files."""
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    temp = path.with_name(path.name + f".tmp.{os.getpid()}.{time.time_ns()}")
    with temp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def reviewer_run(task, root):
    """Mirror reviewer.run_one's deterministic accuracy and MC calibration.

    Use the patched trainer and canonical atomic staging layout, not the old
    append-only CSV implementation. In particular, do not silently switch the
    warm-start accuracy definition to the paper's modal-MC decision rule.
    """
    spec = task.spec
    out = task.output_root(root)
    final = task.directory(root)
    final.parent.mkdir(parents=True, exist_ok=True)
    incomplete = out / "incomplete"
    incomplete.mkdir(parents=True, exist_ok=True)
    if final.exists():
        raise FileExistsError(final)
    stage = incomplete / f"run_{task.index:04d}_{os.environ.get('SLURM_JOB_ID','manual')}_{os.getpid()}_{time.time_ns()}"
    stage.mkdir()
    reviewer.seed_everything(spec.seed)
    args = build_args(task, spec, stage)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    trainer = VisionTransformerTrainer(args)
    started = time.perf_counter()
    trainer.train()
    train_sec = time.perf_counter() - started
    started = time.perf_counter()
    acc = trainer.evaluate(return_metrics=True)[0]
    deterministic_sec = time.perf_counter() - started
    started = time.perf_counter()
    calibration = trainer.evaluate_calibration(n_mc=spec.calibration_mc,
                                               n_bins=spec.calibration_bins)[0]
    mc_sec = time.perf_counter() - started
    stats = {k: (v[0] if isinstance(v, list) else v)
             for k, v in trainer.get_run_stats().items()}
    row = {"global_index": task.index, **asdict(spec), **stats,
           "accuracy": float(acc) / 100., "final_test_accuracy": float(acc),
           "train_wall_sec": train_sec, "deterministic_test_sec": deterministic_sec,
           "mc_test_sec": mc_sec, **calibration,
           "peak_gpu_gib": (torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else 0.0),
           **reviewer.hardware_metadata()}
    write_rows(stage / "metrics.csv", [row])
    save_json_atomic(stage / "spec.json", {"global_index": task.index, **asdict(spec)})
    # Validate before publishing; the prior attempts remain separate on failure.
    validate_row(task, row)
    stage.rename(final)
    return final


def validate_row(task, row):
    spec = task.spec
    for k, v in asdict(spec).items():
        if str(row[k]) != str(v):
            raise ValueError(f"{task.key}: {k}: {row[k]!r} != {v!r}")
    assert int(row["global_index"]) == task.index
    total = reviewer.DATASET_TOTALS[spec.dataset]
    assert int(row["val_samples"]) == total - total//10 - spec.train_samples
    assert int(row["test_samples"]) == total//10
    if spec.ising_epochs:
        assert int(row["structural_multiplier"]) == structural_multiplier(spec.structural_arm), task.key
        assert int(row["split_seed"]) == spec.seed
        assert 0 <= float(row["posterior_expected_dropped_pct"]) <= 100
        assert json.loads(row["posterior_layer_sparsity_json"])
    for k in ("accuracy", "ece", "mce", "brier", "train_wall_sec", "peak_gpu_gib", "val_acc"):
        assert math.isfinite(float(row[k])), (task.key, k)
    assert 0 <= float(row["accuracy"]) <= 1
    assert 0 <= float(row["ece"]) <= 1 and 0 <= float(row["mce"]) <= 1
    assert 0 <= float(row["brier"]) <= 2 + 1e-6


def read_completed(task, root, full_validation=False):
    directory = task.directory(root)
    with (directory / "metrics.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    row = rows[0]
    validate_row(task, row)
    saved = json.loads((directory / "spec.json").read_text())
    for k, v in asdict(task.spec).items():
        assert saved[k] == v, (task.key, k)
    assert int(saved["global_index"]) == task.index
    if full_validation and task.spec.evaluation_protocol == "paper":
        paper.validate_completed_run(task.index, task.spec, task.output_root(root))
    return row


def run_task(task, root):
    if task.directory(root).exists():
        read_completed(task, root, full_validation=True)
        print(f"SKIP validated {task.key}", flush=True)
        return
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Each training process must see exactly one allocated GPU")
    if "L40S" not in torch.cuda.get_device_name(0):
        raise RuntimeError(f"Expected L40S, got {torch.cuda.get_device_name(0)}")
    if task.spec.evaluation_protocol == "paper":
        directory = paper.run_one(task.index, task.spec, task.output_root(root),
                                  args_builder=lambda s, d: build_args(task, s, d))
    else:
        directory = reviewer_run(task, root)
    read_completed(task, root, full_validation=True)
    print(f"VALIDATED {task.key}: {directory}", flush=True)


def runtime_hint(task):
    """Scheduling hints only (not experiment results or promised runtimes)."""
    s = task.spec
    if s.method == "ising_diag":
        return 1000.
    family = "mnist" if s.dataset in ("mnist", "fashionmnist") else s.dataset
    times = {"mnist": {300: 140, 6000: 600, 18000: 1600},
             "cifar10": {250: 170, 5000: 600, 15000: 1500},
             "cifar100": {250: 250, 5000: 1900, 15000: 4200}}
    return times[family][s.train_samples] * (s.pilot_epochs + s.ising_epochs) / 71


def plan_rows(tasks):
    return [{"key": t.key, "group": t.group, "index": t.index,
             "exclusive_gpu": t.exclusive_gpu, "runtime_hint_sec": runtime_hint(t),
             **asdict(t.spec)} for t in tasks]


def summarize(tasks, root, full_validation=False):
    rows, pending, invalid = [], [], []
    for t in tasks:
        if not t.directory(root).exists():
            pending.append(t.key)
            continue
        try:
            rows.append({"key": t.key, "group": t.group,
                         **read_completed(t, root, full_validation)})
        except Exception as e:
            invalid.append({"key": t.key, "error": repr(e)})
    write_rows(root / "all_completed_runs.csv", rows)
    groups = defaultdict(list)
    keys = ("group", "dataset", "train_samples", "method", "dropconnect_delta",
            "posterior_log_std", "pilot_epochs", "ising_epochs", "structural_arm",
            "structural_normalization", "final_layer_likelihood_mode", "final_layer_mask_mode", "evaluation_protocol")
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    summary = []
    for key, rr in sorted(groups.items()):
        item = dict(zip(keys, key)) | {"completed_seeds": len(rr)}
        for metric in ("accuracy", "recall_macro", "precision_macro", "f1_macro", "fpr_macro",
                       "ece", "mce", "brier", "posterior_expected_dropped_pct", "val_acc",
                       "val_error", "train_wall_sec", "deterministic_test_sec", "mc_test_sec",
                       "peak_gpu_gib", "pilot_sec", "ising_sec", "exact_hessian_sec"):
            values = [float(r[metric]) for r in rr if r.get(metric) not in (None, "")]
            if values:
                item[metric + "_mean"] = statistics.mean(values)
                item[metric + "_sd"] = statistics.stdev(values) if len(values) > 1 else ""
        summary.append(item)
    write_rows(root / "outgoing_summary.csv", summary)
    # Expose a validation-only matched comparison, so sign selection need not
    # inspect the held-out test metrics in the ordinary summary.
    pairs = defaultdict(dict)
    for row in rows:
        arm, study = row["group"].split("__", 1) if "__" in row["group"] else (row["structural_arm"], row["group"])
        pairs[(study, int(row["global_index"]))][arm] = row
    validation_rows = []
    for (study, index), pair in sorted(pairs.items()):
        if set(pair) != {"counteracting", "reinforcing"}:
            continue
        c, r = pair["counteracting"], pair["reinforcing"]
        validation_rows.append({
            "study": study, "global_index": index,
            **{k: c[k] for k in ("dataset", "train_samples", "seed", "dropconnect_delta", "posterior_log_std", "pilot_epochs", "ising_epochs")},
            "counteracting_val_acc": float(c["val_acc"]),
            "reinforcing_val_acc": float(r["val_acc"]),
            "reinforcing_minus_counteracting_val_acc": float(r["val_acc"]) - float(c["val_acc"]),
            "counteracting_val_error": float(c["val_error"]),
            "reinforcing_val_error": float(r["val_error"]),
            "reinforcing_minus_counteracting_val_error": float(r["val_error"]) - float(c["val_error"]),
        })
    write_rows(root / "validation_comparison.csv", validation_rows)
    status = {"total": len(tasks), "completed": len(rows), "pending": len(pending),
              "by_group_completed": dict(Counter(r["group"] for r in rows)),
              "invalid": invalid, "pending_keys": pending}
    save_json_atomic(root / "status.json", status)
    print(json.dumps({k:v for k,v in status.items() if k != "pending_keys"}, indent=2))
    return status


def preflight(tasks, root):
    """Validate source patch, all grids/splits, and dataset roots without training."""
    assert structural_multiplier("corrected") == -1
    assert structural_multiplier("legacy") == 1
    source = (ROOT / "main/VisionTransformer_Trainer.py").read_text()
    assert "scale_structural_field(" in source and "ising_structural_arm" in source
    assert source.count("dim=normalization_dim, keepdim=True") == 4
    assert "masked_weights.add_(sample_final_layer_noise(final_layer, M))" in source
    assert "logits_base.add_(final_layer.mean_bias.view(1, 1, C))" in source
    assert len(tasks) == 1012
    for t in tasks:
        args = build_args(t, t.spec, root / "preflight_unused")
        assert args.ising_structural_normalization == "outgoing"
        assert args.final_layer_likelihood_mode == "paired_gaussian"
        assert args.ising_structural_arm == t.spec.structural_arm
    for dataset in paper.PAPER_DATASET_SIZES:
        if not (ROOT / dataset).is_dir():
            raise FileNotFoundError(f"Missing data directory: {ROOT / dataset}")
    root.mkdir(parents=True, exist_ok=True)
    plan = plan_rows(tasks)
    plan_file = root / "plan.json"
    if plan_file.exists() and json.loads(plan_file.read_text()) != plan:
        raise RuntimeError("Existing output root has a different plan; choose a new root")
    save_json_atomic(plan_file, plan)
    files = ["main/VisionTransformer_Trainer.py", "transformer_layers/bbb_linear.py",
             "utils/ising_structure.py", "examples/paper_full_reproduction.py",
             "examples/paper_sensitivity_all_sizes.py", "examples/reviewer_experiments.py",
             "examples/p3_outgoing_rerun.py", "scripts/p3_outgoing_worker.py", "scripts/p3_outgoing_single.sbatch",
             "tests/smoke_p3_outgoing.py", "tests/smoke_p3_corrected_rerun.py"]
    # Also hash imported model, loader and utility source files.
    files += [str(p.relative_to(ROOT)) for folder in ("main", "transformer_layers", "utils", "data_loader")
              for p in (ROOT / folder).rglob("*.py")]
    hashes = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in sorted(set(files))}
    hash_file = root / "source_sha256.json"
    if hash_file.exists() and json.loads(hash_file.read_text()) != hashes:
        raise RuntimeError("Source changed since this results root was initialized; inspect before resuming")
    save_json_atomic(hash_file, hashes)
    # Do not silently skip an invalid published directory on a resumed launch.
    for t in tasks:
        if t.directory(root).exists():
            read_completed(t, root, full_validation=True)
    print(json.dumps(dict(Counter(t.group for t in tasks)), indent=2))
    print(f"PREFLIGHT PASS: {len(tasks)} tasks; all split counts and seeds verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=ROOT / "p3_outgoing_paired_results")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--preflight", action="store_true")
    modes.add_argument("--plan", action="store_true")
    modes.add_argument("--run", metavar="TASK_KEY")
    modes.add_argument("--summarize", action="store_true")
    parser.add_argument("--full-validation", action="store_true")
    cli = parser.parse_args()
    root = cli.output_root.resolve()
    tasks = build_tasks()
    if cli.preflight:
        preflight(tasks, root)
    elif cli.plan:
        print(json.dumps(plan_rows(tasks), indent=2))
    elif cli.run:
        task = {t.key:t for t in tasks}[cli.run]
        run_task(task, root)
    else:
        summarize(tasks, root, cli.full_validation)


if __name__ == "__main__":
    main()
