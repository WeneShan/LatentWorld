#!/usr/bin/env bash
# Train only the v2 graph-snapshot Teacher.  Flow is intentionally not
# submitted by this script; it requires a later manual gate review.
#SBATCH --job-name=lw-sgm-snapshot-teacher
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
output=$project/runs/sgm_graph_snapshot_teacher_v2
mkdir -p "$project/runs/slurm" "$output"
cd "$project"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$project/src"
"$project/.venv/bin/python" -u scripts/train_sgm_graph_snapshot_teacher.py \
  --artifacts "$artifacts" --output "$output" \
  --updates 10000 --slots 32 --latent-dim 512 --input-code-dim 64 \
  --width 512 --heads 8 --depth 2 --negative-edges 64 --negative-nodes 64 \
  --record-dropout 0.05 --rank-weight 0.5 --attribute-weight 0.1 \
  --contrast-weight 0.5 --diversity-weight 0.01 --pair-margin 0.2 \
  --lr 2e-4 --weight-decay 1e-4 --checkpoint-every 250 --eval-stride 5 \
  --min-node-f1 0.90 --min-edge-f1 0.80 --min-dynamic-edge-f1 0.75 \
  --min-pair-accuracy 0.90 --min-intervention-gap 0.10 \
  --min-foreign-gap 0.05 --max-positive-rate 0.98 --min-slot-std 0.01 \
  --auto-resume --require-gate
