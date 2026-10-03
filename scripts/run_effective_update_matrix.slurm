#!/usr/bin/env bash
# Effective observed-update matrix; no test/truth/Bottleneck/Flow.
#SBATCH --job-name=lw-updates
#SBATCH --account=gordonboateng_fyp
#SBATCH --partition=gpu3090
#SBATCH --qos=1gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --no-requeue
#SBATCH --output=/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/slurm/%x-%j.out
#SBATCH --error=/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/slurm/%x-%j.err

set -euo pipefail
project_dir=/gpfs/work/cpt/haoranzheng23/LatentWorld
run_dir=$project_dir/runs/effective_update_matrix_active2_seed0
cd "$project_dir"
source "$project_dir/scripts/activate.sh"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SLURM_EXPORT_ENV=ALL PYTHONHASHSEED=0
exec srun --gpus=1 --ntasks=1 --cpus-per-task=2 --export=ALL \
  "$project_dir/.venv/bin/python" -u -m latentworld.effective_update_matrix run \
  --run "$run_dir"
