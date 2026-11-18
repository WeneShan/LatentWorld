#!/bin/bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"
unset PYTHONHOME
export PYTHONPATH="$project_dir/src:$project_dir/.deps/lg_vae:$project_dir/.deps/discrete_flow"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
printf 'job=%s step=%s gpu=%s\n' "${SLURM_JOB_ID-}" "${SLURM_STEP_ID-}" "${CUDA_VISIBLE_DEVICES-}"
nvidia-smi --query-gpu=uuid,name,memory.total,memory.used --format=csv,noheader
exec "$project_dir/.venv/bin/python" -u scripts/run_joint_benchmark.py "$@"
