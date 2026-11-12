#!/usr/bin/env bash
# P0-P3 privileged-state ladder.  This script never starts Flow training.
# Usage: sbatch scripts/run_privileged_ladder.slurm --stage p1 --output runs/...
# P0 is CPU-safe and can also be run directly through activate.sh.
#SBATCH --job-name=lw-priv-ladder
#SBATCH --account=gordonboateng_fyp
#SBATCH --partition=gpu3090
#SBATCH --qos=1gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --no-requeue
#SBATCH --output=/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/slurm/%x-%j.out
#SBATCH --error=/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/slurm/%x-%j.err
set -euo pipefail
project_dir=/gpfs/work/cpt/haoranzheng23/LatentWorld
source "$project_dir/scripts/activate.sh"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SLURM_EXPORT_ENV=ALL
export PYTHONHASHSEED=0
dataset=${LATENTWORLD_DATA_ROOT:-/gpfs/work/cpt/haoranzheng23/dataset/latentworld}/trajectories/pilot_v1
config=$project_dir/configs/belief_v4.json
stage=${LADDER_STAGE:-p0}
output=${LADDER_OUTPUT:-}
forward=()
while (($#)); do
  case "$1" in
    --stage) stage="$2"; shift 2 ;;
    --output) output="$2"; shift 2 ;;
    *) forward+=("$1"); shift ;;
  esac
done
output=${output:-$project_dir/runs/privileged_ladder_${stage}_$(date +%Y%m%d_%H%M%S)}
exec srun --gpus=1 --ntasks=1 --cpus-per-task=4 --export=ALL \
  "$project_dir/.venv/bin/python" -u -m latentworld.privileged_ladder \
  --stage "$stage" --dataset "$dataset" --config "$config" --output "$output" "${forward[@]}"
