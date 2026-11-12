#!/usr/bin/env bash
# Export typed schema-v2 records for the recursive predictive adapter.
#SBATCH --job-name=lw-sgm-recursive-extract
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
dataset=/gpfs/work/cpt/haoranzheng23/dataset/latentworld/trajectories/hybrid_token_v2_200
output=/gpfs/work/cpt/haoranzheng23/dataset/latentworld/sgm_heat_recursive_v2/hidden
checkpoint=/gpfs/work/cpt/haoranzheng23/dataset/latentworld/sgm_heat_latent_teacher_v1/heat/heat.pt
sgm_python=/gpfs/work/cpt/haoranzheng23/reproduce/SGM/.venv/bin/python
mkdir -p "$project/runs/slurm" "$output"
cd "$project"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$project/src:$project/vendor/sgm"
"$sgm_python" -u scripts/sgm_full_state_teacher.py extract \
  --dataset "$dataset" --output "$output" --checkpoint "$checkpoint" \
  --splits train val --schema v2
