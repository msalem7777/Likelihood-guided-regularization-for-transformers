#!/usr/bin/env bash
#SBATCH --account=iwave2
#SBATCH --partition=l40s_normal_q
#SBATCH --gres=gpu:l40s:1
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --job-name=p3_final
#SBATCH --output=slurm_logs/p3_final_%j.out
#SBATCH --error=slurm_logs/p3_final_%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the new source tree}"
source "$HOME/.venvs/coldread/bin/activate"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -u scripts/p3_final_worker.py --output-root "${OUTPUT_ROOT:?Set OUTPUT_ROOT to the preflight result root}"
