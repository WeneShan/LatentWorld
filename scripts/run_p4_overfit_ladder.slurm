#!/usr/bin/env bash
# Complete P4 Direct 1/8/64 observed-query overfit ladder.
# No test split, simulator truth, Bottleneck, or Flow.
#SBATCH --job-name=lw-p4-overfit
#SBATCH --account=gordonboateng_fyp
#SBATCH --partition=gpu3090
#SBATCH --qos=1gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/slurm/%x-%j.out
#SBATCH --error=/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/slurm/%x-%j.err

set -euo pipefail
project_dir=/gpfs/work/cpt/haoranzheng23/LatentWorld
run_dir=$project_dir/runs/p4_overfit_ladder_active1_seed0
source "$project_dir/scripts/activate.sh"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SLURM_EXPORT_ENV=ALL PYTHONHASHSEED=0
mkdir -p "$run_dir"
exec srun --gpus=1 --ntasks=1 --cpus-per-task=1 --export=ALL \
  "$project_dir/.venv/bin/python" -u -m latentworld.p4_overfit_ladder run \
  --run "$run_dir" --config "$project_dir/configs/corrected_hardroute_direct.json" \
  --updates 1000
