#!/usr/bin/env bash
#SBATCH --job-name=direct-flow-v2
#SBATCH --account=yushanpan_fyp
#SBATCH --partition=gpu3090
#SBATCH --qos=1gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/slurm/direct-flow-v2-%j.out
#SBATCH --error=/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/slurm/direct-flow-v2-%j.err

set -euo pipefail

project_dir=/gpfs/work/cpt/haoranzheng23/LatentWorld
dataset_dir=/gpfs/work/cpt/haoranzheng23/dataset/latentworld/trajectories/pilot_v1
output_dir="$project_dir/runs/direct_flow_v2_$(date +%Y%m%d_%H%M%S)"

echo "=========================================="
echo "Direct Flow V2 Training"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node:   $SLURM_NODELIST"
echo "Start:  $(date)"
echo "Output: $output_dir"
echo "=========================================="

source "$project_dir/scripts/activate.sh"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SLURM_EXPORT_ENV=ALL

exec srun --gpus=1 --ntasks=1 --cpus-per-task=4 --export=ALL \
  "$project_dir/.venv/bin/python" -u -m latentworld.direct_flow_v2.cli train \
  --config  "$project_dir/configs/direct_flow_v2.json" \
  --dataset "$dataset_dir" \
  --output  "$output_dir" \
  --updates 10000 \
  --time-limit $((3 * 3600))
