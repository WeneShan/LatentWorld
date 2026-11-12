#!/usr/bin/env bash
# Train Flow Matching only after the graph-memory Teacher gate passes.
#SBATCH --job-name=lw-sgm-graph-flow
#SBATCH --account=gordonboateng_fyp
#SBATCH --partition=gpu4090
#SBATCH --qos=1gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=2-00:00:00
#SBATCH --output=/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/slurm/%x-%j.out
#SBATCH --error=/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/slurm/%x-%j.err

set -euo pipefail
project=/gpfs/work/cpt/haoranzheng23/LatentWorld
artifacts=/gpfs/work/cpt/haoranzheng23/dataset/latentworld/sgm_agent_graph_memory_v1
teacher=$project/runs/sgm_graph_memory_teacher_v1/teacher.pt
output=$project/runs/sgm_graph_flow_v1
mkdir -p "$project/runs/slurm" "$output"
cd "$project"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$project/src"
"$project/.venv/bin/python" -u scripts/train_sgm_graph_flow.py \
  --artifacts "$artifacts" --teacher "$teacher" --output "$output" \
  --updates 10000 --unroll 8 --flow-width 256 --flow-heads 8 --flow-depth 4 \
  --noise-sigma 1.0 --lr 3e-4 --weight-decay 1e-4 \
  --checkpoint-every 250
