#!/usr/bin/env bash
#SBATCH --job-name=direct-flow
#SBATCH --account=yushanpan_fyp
#SBATCH --partition=gpu3090
#SBATCH --qos=1gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/slurm/direct-flow-%j.out
#SBATCH --error=/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/slurm/direct-flow-%j.err

set -euo pipefail

project_dir=/gpfs/work/cpt/haoranzheng23/LatentWorld

echo "=========================================="
echo "Direct Flow Training"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Start time: $(date)"
echo "=========================================="

# 激活环境
source "$project_dir/scripts/activate.sh"

# 设置离线模式
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export SLURM_EXPORT_ENV=ALL

# 运行训练
exec srun --gpus=1 --ntasks=1 --cpus-per-task=4 --export=ALL \
  "$project_dir/.venv/bin/python" -u -m latentworld.direct_flow.cli train \
  --config "$project_dir/configs/direct_flow.json" \
  --dataset "$project_dir/../dataset/latentworld/trajectories/pilot_v1" \
  --output "$project_dir/runs/direct_flow_$(date +%Y%m%d_%H%M%S)" \
  --updates 5000 \
  --time-limit $((3 * 3600))
