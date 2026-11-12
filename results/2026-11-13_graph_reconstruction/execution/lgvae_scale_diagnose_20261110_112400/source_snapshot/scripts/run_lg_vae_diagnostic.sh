#!/usr/bin/env bash
set -euo pipefail
project_dir=/gpfs/work/cpt/haoranzheng23/LatentWorld
cd "$project_dir"
: "${SLURM_JOB_ID:?verified Slurm allocation required}"
result_dir=${1:?new diagnostic result path required}
unset PYTHONHOME
export PYTHONPATH="$project_dir/src" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
hostname
nvidia-smi --query-gpu=uuid,name,memory.used --format=csv,noheader
exec "$project_dir/.venv/bin/python" -u scripts/diagnose_lg_vae_decoder.py \
    --source "$project_dir/runs/lg_vae_data500_20261104_180600" \
    --config "$project_dir/configs/lg_vae_decoder_diagnostic.json" --output "$result_dir"
