#!/usr/bin/env bash
# Evaluation-only differential trace; no training, test, truth, Bottleneck, or Flow.
#SBATCH --job-name=lw-path-diff
#SBATCH --account=gordonboateng_fyp
#SBATCH --partition=gpu3090
#SBATCH --qos=1gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/slurm/%x-%j.out
#SBATCH --error=/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/slurm/%x-%j.err

set -euo pipefail
project_dir=/gpfs/work/cpt/haoranzheng23/LatentWorld
source "$project_dir/scripts/activate.sh"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SLURM_EXPORT_ENV=ALL PYTHONHASHSEED=0
output=$project_dir/runs/exact_path_diff_active1_seed0.json
exec srun --gpus=1 --ntasks=1 --cpus-per-task=1 --export=ALL \
  "$project_dir/.venv/bin/python" -u -m latentworld.exact_path_diff \
  --full-checkpoint "$project_dir/runs/corrected_hardroute_direct_active3_seed0/phase_a_full/checkpoint.pt" \
  --output "$output"
