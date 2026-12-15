#!/usr/bin/env bash
# Invoke on Falcon login node. Each session waits for one existing job to drain.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OLD="$HOME/Likelihood-guided-regularization-for-transformers_fullmask_20260830"
OUT="${OUTPUT_ROOT:-$ROOT/results}"
[[ -s "$OUT/plan.json" ]] || { echo 'Run preflight first' >&2; exit 2; }
[[ -f "$OLD/p3_outgoing_paired_results/PAUSE_NEW_RUNS" ]] || { echo 'Outgoing queue must remain paused' >&2; exit 2; }
mkdir -p "$ROOT/slurm_logs"
for j in "$@"; do
    [[ "$j" =~ ^[0-9]+$ ]] || { echo "Invalid job ID: $j" >&2; exit 2; }
    if tmux has-session -t "=p3_final_$j" 2>/dev/null; then echo "Already launched: $j"; continue; fi
    state=$(squeue -h -j "$j" -u "$USER" -o '%T' || true)
    if [[ "$state" != RUNNING && "$state" != PENDING ]]; then echo "Skip $j: current state '$state'"; continue; fi
    log="$ROOT/slurm_logs/handoff_${j}.log"
    printf -v cmd 'exec %q -u %q --job %q --old-root %q --output-root %q >> %q 2>&1' "$HOME/.venvs/coldread/bin/python" "$ROOT/scripts/p3_final_handoff.py" "$j" "$OLD" "$OUT" "$log"
    tmux new-session -d -s "p3_final_$j" -c "$ROOT" "$cmd"
    echo "Handoff session p3_final_$j ($state); log=$log"
done
