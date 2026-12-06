#!/usr/bin/env bash
#SBATCH --job-name=lw-v4-ablation
#SBATCH --account=yushanpan_fyp
#SBATCH --partition=gpudebug
#SBATCH --qos=gpudebug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=36G
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/work/cpt/jiachenhou23/LatentWorld/outputs/slurm/%x-%j.out
#SBATCH --error=/gpfs/work/cpt/jiachenhou23/LatentWorld/outputs/slurm/%x-%j.err

set -euo pipefail

project_dir=/gpfs/work/cpt/jiachenhou23/LatentWorld
python_bin="$project_dir/.venv/bin/python"

mkdir -p "$project_dir/outputs/slurm"
cd "$project_dir"
unset PYTHONHOME
export PYTHONPATH="$project_dir/scripts:$project_dir/src:$project_dir/.deps/lg_vae:$project_dir/.deps/discrete_flow"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

echo "=== Job $SLURM_JOB_ID started on $(hostname) at $(date -Iseconds) ==="
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used --format=csv,noheader

"$python_bin" -u scripts/run_v4_ablation_and_q12_2color.py \
  --source-run "$project_dir/runs/b2_confirmatory_20261205" \
  --mrf-run "$project_dir/runs/b2_mrf_q12_20261205" \
  --run-dir "$project_dir/runs/v4_ablation_20261206" \
  --out-dir "$project_dir/results/2026-12-06_v4_ablation_and_2color" \
  --workers 14

echo "=== Job $SLURM_JOB_ID finished at $(date -Iseconds) ==="
