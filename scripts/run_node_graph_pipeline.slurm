#!/usr/bin/env bash
#SBATCH --job-name=lw-node-graph-flow
#SBATCH --account=gordonboateng_fyp
#SBATCH --partition=gpu3090
#SBATCH --qos=1gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --signal=USR1@300
#SBATCH --output=/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/slurm/%x-%j.out
#SBATCH --error=/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/slurm/%x-%j.err
set -euo pipefail
project=/gpfs/work/cpt/haoranzheng23/LatentWorld
cd "$project"
export PYTHONPATH="$project/src"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
output="$project/runs/node_graph_pipeline_${SLURM_JOB_ID}"
nvidia-smi --query-gpu=uuid,name,memory.total,memory.used --format=csv
srun "$project/.venv/bin/python" -u scripts/train_node_graph_pipeline.py \
  --artifacts /gpfs/work/cpt/haoranzheng23/dataset/latentworld/sgm_agent_graph_memory_v1 \
  --output "$output" --config configs/sgm_node_graph_pipeline.json
