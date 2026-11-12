#!/usr/bin/env bash
#SBATCH --job-name=direct-flow-v3
#SBATCH --account=yushanpan_fyp
#SBATCH --partition=gpu4090
#SBATCH --qos=2gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/slurm/direct-flow-v3-%j.out
#SBATCH --error=/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/slurm/direct-flow-v3-%j.err

set -euo pipefail

project_dir=/gpfs/work/cpt/haoranzheng23/LatentWorld
dataset_dir=/gpfs/work/cpt/haoranzheng23/dataset/latentworld/trajectories/pilot_v1
output_dir="$project_dir/runs/direct_flow_v3_$(date +%Y%m%d_%H%M%S)"

echo "=========================================="
echo "Direct Flow V3 Training (RTX 4090)"
echo "=========================================="
echo "Job ID:  $SLURM_JOB_ID"
echo "Node:    $SLURM_NODELIST"
echo "Start:   $(date)"
echo "Output:  $output_dir"
echo "Changes vs V2: memory_dropout=0.1, weight_decay=0.1, state_weight=1.0,"
echo "               max_training_steps=8, early_stopping_patience=5"
echo "=========================================="

source "$project_dir/scripts/activate.sh"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SLURM_EXPORT_ENV=ALL

exec srun --gpus=1 --ntasks=1 --cpus-per-task=4 --export=ALL \
  "$project_dir/.venv/bin/python" -u -m latentworld.direct_flow_v3.cli train \
  --config  "$project_dir/configs/direct_flow_v3.json" \
  --dataset "$dataset_dir" \
  --output  "$output_dir" \
  --updates 10000 \
  --time-limit $((2 * 3600))
