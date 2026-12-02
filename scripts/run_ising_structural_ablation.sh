#!/usr/bin/env bash
# Run inside an existing Falcon GPU allocation; do not cancel/end the allocation.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
DATASET="${DATASET:-cifar10}"
TRAIN_SAMPLES="${TRAIN_SAMPLES:-5000}"
OUTPUT_ROOT="${OUTPUT_ROOT:-ising_structural_ablation_${DATASET}_n${TRAIN_SAMPLES}}"
START_IDX="${START_IDX:-0}"
END_IDX="${END_IDX:-8}"
PYTHON="${PYTHON:-python}"
if ! [[ "$START_IDX" =~ ^[0-9]+$ && "$END_IDX" =~ ^[0-9]+$ ]] || (( START_IDX > END_IDX || END_IDX > 17 )); then
    echo 'Require 0 <= START_IDX <= END_IDX <= 17' >&2
    exit 2
fi
mkdir -p "$OUTPUT_ROOT/logs"
args=(--dataset "$DATASET" --train-samples "$TRAIN_SAMPLES" --output-root "$OUTPUT_ROOT")
if [[ -n "${DATA_PATH:-}" ]]; then args+=(--data-path "$DATA_PATH"); fi
"$PYTHON" -c 'import torch; assert torch.cuda.is_available(), "No CUDA GPU visible"; print(torch.cuda.get_device_name(0))'
for i in $(seq "$START_IDX" "$END_IDX"); do
    printf -v run '%04d' "$i"
    # A completed run is immutable: validate and skip; never overwrite it.
    if [[ -e "$OUTPUT_ROOT/runs/run_$run" ]]; then
        "$PYTHON" examples/ising_structural_ablation.py "${args[@]}" --run-index "$i" --validate-only
        continue
    fi
    echo "START index=$i $(date --iso-8601=seconds)"
    "$PYTHON" examples/ising_structural_ablation.py "${args[@]}" --run-index "$i" 2>&1 | tee -a "$OUTPUT_ROOT/logs/run_${run}_${SLURM_JOB_ID:-manual}.log"
    echo "DONE index=$i $(date --iso-8601=seconds)"
done
# Summarize completed matched triplets, preserving individual results and checkpoints.
"$PYTHON" examples/ising_structural_ablation.py "${args[@]}" --summarize
