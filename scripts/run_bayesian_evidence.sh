#!/bin/bash
set -euo pipefail
project_dir=/gpfs/work/cpt/haoranzheng23/LatentWorld
cd "$project_dir"
dataset=${1:?public observation dataset required}
output=${2:?new independent output directory required}
shift 2
unset PYTHONHOME
export PYTHONPATH="$project_dir/src:$project_dir/.deps/lg_vae"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
printf 'SLURM_JOB_ID=%s SLURM_STEP_ID=%s CUDA_VISIBLE_DEVICES=%s\n' \
  "${SLURM_JOB_ID-}" "${SLURM_STEP_ID-}" "${CUDA_VISIBLE_DEVICES-}"
exec "$project_dir/.venv/bin/python" -u scripts/train_bayesian_evidence.py \
  --dataset "$dataset" --output "$output" \
  --source "$project_dir/runs/lg_vae_data500_20261104_180600" \
  --baseline "$project_dir/runs/lg_relation_evidence_flow_20261113_040400" \
  --config "$project_dir/configs/lg_bayesian_evidence.json" \
  --max-seconds 3600 "$@"
