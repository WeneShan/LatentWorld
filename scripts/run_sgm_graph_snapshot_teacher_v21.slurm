#!/usr/bin/env bash
#SBATCH --job-name=lw-sgm-snapshot-v21
#SBATCH --account=gordonboateng_fyp
#SBATCH --partition=gpu3090
#SBATCH --qos=1gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/slurm/%x-%j.out
#SBATCH --error=/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/slurm/%x-%j.err

set -euo pipefail
project=/gpfs/work/cpt/haoranzheng23/LatentWorld
artifacts=/gpfs/work/cpt/haoranzheng23/dataset/latentworld/sgm_agent_graph_memory_v1
output=$project/runs/sgm_graph_snapshot_teacher_v2_1
cd "$project"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$project/src"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
"$project/.venv/bin/python" -u scripts/train_sgm_graph_snapshot_teacher_v21.py \
  --artifacts "$artifacts" --output "$output" \
  --config configs/sgm_agent_graph_snapshot_teacher_v2_1.json
