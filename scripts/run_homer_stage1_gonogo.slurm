#!/usr/bin/env bash
#SBATCH --job-name=lw-stage1-gonogo
#SBATCH --account=yushanpan_fyp
#SBATCH --partition=gpudebug
#SBATCH --qos=gpudebug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/work/cpt/jiachenhou23/LatentWorld/outputs/slurm/%x-%j.out
#SBATCH --error=/gpfs/work/cpt/jiachenhou23/LatentWorld/outputs/slurm/%x-%j.err

set -euo pipefail

project_dir=/gpfs/work/cpt/jiachenhou23/LatentWorld
python_bin="$project_dir/.venv/bin/python"

cd "$project_dir"
unset PYTHONHOME
export PYTHONPATH="$project_dir/scripts:$project_dir/src:$project_dir/.deps/lg_vae:$project_dir/.deps/discrete_flow"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2

echo "=== Job $SLURM_JOB_ID started on $(hostname) at $(date -Iseconds) ==="
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used --format=csv,noheader

"$python_bin" -u scripts/run_homer_interactive_srf.py \
  --homer-root /gpfs/work/cpt/jiachenhou23/datasets/HOMER_PLUS \
  --run "$project_dir/runs/stage1_gonogo_20261205" \
  --cache-dir "$project_dir/runs/stage1_native_cache" \
  --sensors native_closed transparent \
  --patrol-per-step 2 \
  --dock-gap 18 \
  --clock-blind \
  --gate-l1 0.004 \
  --gate-warmup 600

echo "=== Job $SLURM_JOB_ID finished at $(date -Iseconds) ==="
