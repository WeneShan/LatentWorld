#!/usr/bin/env bash
# Conditional Flow stage.  This job refuses to start unless the Teacher gate passed.
#SBATCH --job-name=lw-hybrid-flow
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
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SLURM_EXPORT_ENV=ALL PYTHONHASHSEED=0
dataset=${LATENTWORLD_DATA_ROOT:-/gpfs/work/cpt/haoranzheng23/dataset/latentworld}/trajectories/pilot_v1
config=$project_dir/configs/belief_hybrid.json
teacher_checkpoint=${HYBRID_TEACHER_CHECKPOINT:?Set HYBRID_TEACHER_CHECKPOINT to a passed teacher.pt}
output=${HYBRID_FLOW_OUTPUT:-$project_dir/runs/hybrid_flow_$(date +%Y%m%d_%H%M%S)}
exec srun --gpus=1 --ntasks=1 --cpus-per-task=4 --export=ALL \
  "$project_dir/.venv/bin/python" -u -m latentworld.hybrid_training \
  --phase flow --dataset "$dataset" --config "$config" \
  --teacher-checkpoint "$teacher_checkpoint" --output "$output" "$@"
