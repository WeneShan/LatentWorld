#!/usr/bin/env bash
#SBATCH --job-name=lw-upgrade3-docked
#SBATCH --account=gordonboateng_fyp
#SBATCH --partition=gpu4090,gpu3090,gpudebug
#SBATCH --qos=gpudebug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=20G
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/work/cpt/haoranzheng23/LatentWorld/outputs/slurm/%x-%j.out
#SBATCH --error=/gpfs/work/cpt/haoranzheng23/LatentWorld/outputs/slurm/%x-%j.err

set -euo pipefail
project_dir=/gpfs/work/cpt/haoranzheng23/LatentWorld
cd "$project_dir"
unset PYTHONHOME
export PYTHONPATH="$project_dir/scripts:$project_dir/src:$project_dir/.deps/lg_vae:$project_dir/.deps/discrete_flow"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2

nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used --format=csv,noheader
"$project_dir/.venv/bin/python" -u scripts/run_upgrade3_homer.py \
  --homer-root /gpfs/work/cpt/haoranzheng23/dataset/HOMER_PLUS \
  --run "$project_dir/runs/upgrade3_homer_docked_20261204" \
  --patrol-per-step 2 \
  --dock-gap 18 \
  --clock-blind \
  --gate-l1 0.004 \
  --gate-warmup 600
