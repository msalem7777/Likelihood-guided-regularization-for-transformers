#!/usr/bin/env bash
#SBATCH --account=iwave2
#SBATCH --partition=l40s_normal_q
#SBATCH --gres=gpu:l40s:1
#SBATCH --array=0-7%8
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --job-name=p3_corrected
#SBATCH --output=slurm_logs/p3_corrected_%A_%a.out
#SBATCH --error=slurm_logs/p3_corrected_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the patched repository root}"
source "$HOME/.venvs/coldread/bin/activate"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
# Limit CPU BLAS threads; the
# archived trainer's minibatch size and four DataLoader workers are unchanged.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
OUT="${OUTPUT_ROOT:-$PWD/p3_corrected_fullcxd_results}"
nvidia-smi
# Preflight is performed once BEFORE sbatch on the login node. Every worker
# consumes the same plan and writes its own log/atomic claim.
[[ -s "$OUT/plan.json" ]] || { echo "Run --preflight before sbatch" >&2; exit 2; }
python -u scripts/p3_rerun_worker.py --output-root "$OUT"
