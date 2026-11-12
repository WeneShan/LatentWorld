#!/usr/bin/env bash
# Train the graph-preservation Teacher.  It does not use HEAT/NEP scores.
#SBATCH --job-name=lw-sgm-graph-teacher
#SBATCH --account=gordonboateng_fyp
#SBATCH --partition=gpu4090
#SBATCH --qos=1gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=5-00:00:00
#SBATCH --output=/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/slurm/%x-%j.out
#SBATCH --error=/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/slurm/%x-%j.err

set -euo pipefail
project=/gpfs/work/cpt/haoranzheng23/LatentWorld
artifacts=/gpfs/work/cpt/haoranzheng23/dataset/latentworld/sgm_agent_graph_memory_v1
output=$project/runs/sgm_graph_memory_teacher_v1
mkdir -p "$project/runs/slurm" "$output"
cd "$project"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$project/src"
"$project/.venv/bin/python" -u scripts/train_sgm_graph_memory.py \
  --artifacts "$artifacts" --output "$output" \
  --updates 10000 --unroll 8 --slots 32 --latent-dim 256 \
  --input-code-dim 32 --width 256 --heads 8 --negative-edges 256 \
  --value-weight 0.05 --lr 3e-4 --weight-decay 1e-4 \
  --checkpoint-every 250 --eval-stride 5 \
  --min-f1 0.70 --min-recall 0.80 \
  --min-intervention-gap 0.10 --min-foreign-gap 0.05 \
  --auto-resume --require-gate
