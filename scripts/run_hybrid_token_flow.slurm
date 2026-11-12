#!/usr/bin/env bash
#SBATCH --job-name=lw-token-flow
#SBATCH --account=gordonboateng_fyp
#SBATCH --partition=gpu3090
#SBATCH --qos=1gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --no-requeue
#SBATCH --output=/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/slurm/%x-%j.out
#SBATCH --error=/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/slurm/%x-%j.err
set -euo pipefail
project_dir=/gpfs/work/cpt/haoranzheng23/LatentWorld
source "$project_dir/scripts/activate.sh"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SLURM_EXPORT_ENV=ALL PYTHONHASHSEED=0
dataset=${HYBRID_TOKEN_DATASET:-/gpfs/work/cpt/haoranzheng23/dataset/latentworld/trajectories/hybrid_token_v2_200}
config=$project_dir/configs/hybrid_tokens_v2.json
teacher_checkpoint=${HYBRID_TOKEN_TEACHER_CHECKPOINT:?Set HYBRID_TOKEN_TEACHER_CHECKPOINT to a passed teacher.pt}
output=${HYBRID_TOKEN_FLOW_OUTPUT:-$project_dir/runs/hybrid_token_flow_$(date +%Y%m%d_%H%M%S)}
exec srun --gpus=1 --ntasks=1 --cpus-per-task=4 --export=ALL \
  "$project_dir/.venv/bin/python" -u -m latentworld.hybrid_token_training \
  --phase flow --dataset "$dataset" --config "$config" \
  --teacher-checkpoint "$teacher_checkpoint" --output "$output" "$@"
