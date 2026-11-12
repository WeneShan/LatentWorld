#!/usr/bin/env bash
# Stage A only: privileged full-state Teacher for LatentWorld v4.
# Flow is intentionally not started until teacher.pt passes gate.json.
#SBATCH --job-name=lw-belief-teacher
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
output=${BELIEF_TEACHER_OUTPUT:-$project_dir/runs/belief_v4_teacher}
exec srun --gpus=1 --ntasks=1 --cpus-per-task=4 --export=ALL \
  "$project_dir/.venv/bin/python" -u -m latentworld.belief_training \
  --dataset "$dataset" --config "$project_dir/configs/belief_v4.json" --output "$output" "$@"
