#!/usr/bin/env bash
# SGM HEAT must run with the pinned SGM interpreter (torch-geometric 2.3).
# This job intentionally does not start Flow; it only creates frozen hidden
# states for the separate LatentWorld adapter stage.
#SBATCH --job-name=lw-sgm-heat-teacher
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
output=/gpfs/work/cpt/haoranzheng23/dataset/latentworld/sgm_heat_latent_teacher_v1
sgm_python=/gpfs/work/cpt/haoranzheng23/reproduce/SGM/.venv/bin/python
mkdir -p "$project/runs/slurm" "$output"
cd "$project"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$project/src:$project/vendor/sgm"
export FYP_TEXT_CACHE_DIR=/gpfs/work/cpt/haoranzheng23/dataset/latentworld/cache/sgm_text
export FYP_TEXT_MODEL_PATH=/gpfs/work/cpt/haoranzheng23/dataset/modeling_env_dynamics/models/all-MiniLM-L6-v2
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

"$sgm_python" -u scripts/sgm_full_state_teacher.py train \
  --dataset "$dataset" --output "$output/heat" --epochs 2
"$sgm_python" -u scripts/sgm_full_state_teacher.py extract \
  --dataset "$dataset" --output "$output/hidden" --checkpoint "$output/heat/heat.pt" \
  --splits train val
