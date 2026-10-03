#!/usr/bin/env bash
# Actual P4 Direct hard-route delta ladder; stop at first failed gate.
# No Bottleneck, Flow, simulator truth, or test split.
#SBATCH --job-name=lw-hard-delta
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
run_dir=$project_dir/runs/hardroute_delta_active4_seed0
source "$project_dir/scripts/activate.sh"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SLURM_EXPORT_ENV=ALL PYTHONHASHSEED=0
exec srun --gpus=1 --ntasks=1 --cpus-per-task=1 --export=ALL \
  "$project_dir/.venv/bin/python" -u -m latentworld.hardroute_delta_pipeline run \
  --run "$run_dir" --config "$project_dir/configs/hardroute_delta.json"
