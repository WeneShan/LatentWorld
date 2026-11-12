#!/usr/bin/env bash
# Train the recursive predictive adapter.  Flow remains separately gated.
#SBATCH --job-name=lw-sgm-predictive-adapter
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
artifacts=/gpfs/work/cpt/haoranzheng23/dataset/latentworld/sgm_heat_recursive_v2/hidden
output=$project/runs/sgm_predictive_adapter_v2
python_bin=$project/.venv/bin/python
mkdir -p "$project/runs/slurm" "$output"
cd "$project"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$project/src"
"$python_bin" -u scripts/train_predictive_adapter.py \
  --artifacts "$artifacts" --output "$output" \
  --updates 5000 --unroll 8 --slots 64 --fast-slots 32 \
  --latent-dim 512 --adapter-width 256 --decoder-width 256 \
  --reference-dim 64 --heads 8 --future-weight 0.5 \
  --rate-weight 0.001 --slow-gate-weight 0.01 --heat-weight 0.05 \
  --min-accuracy 0.80 --min-ndcg 0.90 --min-intervention-gap 0.10 \
  --cache --require-gate
