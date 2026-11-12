#!/usr/bin/env bash
# Stage C: differentiable short rollouts after a passed Stage-B artifact.
#SBATCH --job-name=lw-belief-rollout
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
teacher=${BELIEF_TEACHER_CHECKPOINT:?Set BELIEF_TEACHER_CHECKPOINT to a passed teacher.pt}
flow=${BELIEF_FLOW_CHECKPOINT:?Set BELIEF_FLOW_CHECKPOINT to a passed flow student.pt}
output=${BELIEF_ROLLOUT_OUTPUT:-$project_dir/runs/belief_v4_rollout}
exec srun --gpus=1 --ntasks=1 --cpus-per-task=4 --export=ALL \
  "$project_dir/.venv/bin/python" -u -m latentworld.belief_training \
  --phase rollout --dataset "$dataset" --teacher "$teacher" --flow "$flow" \
  --config "$project_dir/configs/belief_v4.json" --output "$output" "$@"
