#!/usr/bin/env bash
# Adapter rerun after correcting the HEAT-probability KD target.
# This job does not launch Flow; the gate remains authoritative.
#SBATCH --job-name=lw-sgm-latent-v2
#SBATCH --account=yushanpan_fyp
#SBATCH --partition=gpu3090
#SBATCH --qos=2gpu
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
artifacts=/gpfs/work/cpt/haoranzheng23/dataset/latentworld/sgm_heat_latent_teacher_v1/hidden
output=/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/sgm_heat_latent_teacher_v2
python_bin="$project/.venv/bin/python"
mkdir -p "$project/runs/slurm" "$output"
cd "$project"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$project/src"

"$python_bin" -u scripts/train_sgm_latent_teacher.py \
  --artifacts "$artifacts" --output "$output" \
  --slots 64 --latent-dim 512 --adapter-width 256 --decoder-width 256 \
  --reference-dim 64 --heads 8 --updates 2000 \
  --min-accuracy 0.80 --min-ndcg 0.90 --min-intervention-gap 0.10 \
  --cache --require-gate
