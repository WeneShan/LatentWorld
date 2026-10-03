#!/usr/bin/env bash
# Corrected full Direct Reader: count only observed, gradient-bearing updates.
# No Bottleneck, Flow, simulator truth, or test split.
#SBATCH --job-name=lw-direct-budget
#SBATCH --account=gordonboateng_fyp
#SBATCH --partition=gpu3090
#SBATCH --qos=1gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=02:10:00
#SBATCH --no-requeue
#SBATCH --output=/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/slurm/%x-%j.out
#SBATCH --error=/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/slurm/%x-%j.err

set -euo pipefail
project_dir=/gpfs/work/cpt/haoranzheng23/LatentWorld
run_dir=$project_dir/runs/corrected_hardroute_direct_active1_seed0
source "$project_dir/scripts/activate.sh"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SLURM_EXPORT_ENV=ALL PYTHONHASHSEED=0
exec srun --gpus=1 --ntasks=1 --cpus-per-task=1 --export=ALL \
  "$project_dir/.venv/bin/python" -u -m latentworld.hardroute_pipeline run \
  --run "$run_dir" --config "$project_dir/configs/corrected_hardroute_direct.json"
