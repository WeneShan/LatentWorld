#!/usr/bin/env bash
# Replays the upstream SGM Agent graph updater and writes graph-memory traces.
#SBATCH --job-name=lw-sgm-agent-graph
#SBATCH --account=gordonboateng_fyp
#SBATCH --partition=gpu4090
#SBATCH --qos=1gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --output=/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/slurm/%x-%j.out
#SBATCH --error=/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/slurm/%x-%j.err

set -euo pipefail
project=/gpfs/work/cpt/haoranzheng23/LatentWorld
dataset=/gpfs/work/cpt/haoranzheng23/dataset/latentworld/trajectories/pilot_v1
output=/gpfs/work/cpt/haoranzheng23/dataset/latentworld/sgm_agent_graph_memory_v1
sgm_root=/gpfs/work/cpt/haoranzheng23/reproduce/SGM
mkdir -p "$project/runs/slurm" "$output"
cd "$project"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$project/src"
"$sgm_root/.venv/bin/python" -u scripts/extract_sgm_agent_memory.py \
  --dataset "$dataset" --output "$output" --sgm-root "$sgm_root"
