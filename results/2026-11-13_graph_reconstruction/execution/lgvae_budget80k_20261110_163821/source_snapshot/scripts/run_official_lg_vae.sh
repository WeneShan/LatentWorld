#!/usr/bin/env bash
# Run inside an existing, verified Slurm GPU allocation/step.
set -euo pipefail
project_dir=/gpfs/work/cpt/haoranzheng23/LatentWorld
cd "$project_dir"
: "${SLURM_JOB_ID:?A verified GPU allocation is required}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
exec "$project_dir/.venv/bin/python" -u scripts/train_official_lg_vae.py "$@"
