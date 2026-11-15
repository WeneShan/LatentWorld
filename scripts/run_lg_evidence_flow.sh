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
/usr/bin/env | /usr/bin/grep -E '^(SLURM_JOB_ID|SLURM_STEP_ID|SLURM_STEP_GPUS|CUDA_VISIBLE_DEVICES)='
/usr/bin/nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used --format=csv,noheader
exec "$project_dir/.venv/bin/python" -u scripts/train_lg_evidence_flow.py \
  --dataset "$dataset" --output "$output" \
  --source "$project_dir/runs/lg_vae_data500_20261104_180600" \
  --config "$project_dir/configs/lg_relation_evidence_flow.json" \
  --max-seconds 14400 "$@"
