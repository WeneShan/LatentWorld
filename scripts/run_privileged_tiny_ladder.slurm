#!/usr/bin/env bash
# Tiny P1 overfit ladder: fixed 1, 8, and 64 state/time rows.
# This is a diagnostic only; it never starts P2 or Flow.
#SBATCH --job-name=lw-priv-tiny
#SBATCH --account=gordonboateng_fyp
#SBATCH --partition=gpu3090
#SBATCH --qos=1gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --no-requeue
#SBATCH --output=/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/slurm/%x-%j.out
#SBATCH --error=/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/slurm/%x-%j.err
set -euo pipefail
project_dir=/gpfs/work/cpt/haoranzheng23/LatentWorld
source "$project_dir/scripts/activate.sh"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SLURM_EXPORT_ENV=ALL PYTHONHASHSEED=0
dataset=${LATENTWORLD_DATA_ROOT:-/gpfs/work/cpt/haoranzheng23/dataset/latentworld}/trajectories/pilot_v1
config=$project_dir/configs/belief_v4.json
stamp=$(date +%Y%m%d_%H%M%S)
updates=${TINY_UPDATES:-1000}
for n in 1 8 64; do
  output=$project_dir/runs/privileged_p1_tiny${n}_${stamp}
  set +e
  srun --exclusive --gpus=1 --ntasks=1 --cpus-per-task=4 --export=ALL \
    "$project_dir/.venv/bin/python" -u -m latentworld.privileged_ladder \
    --stage p1 --dataset "$dataset" --config "$config" --output "$output" \
    --device cuda --updates "$updates" --train-scenes 1 --val-scenes 1 --sample-limit "$n"
  rc=$?
  set -e
  echo "tiny sample_limit=$n exit=$rc output=$output" | tee -a "$project_dir/runs/slurm/tiny-${SLURM_JOB_ID}.summary"
  if ((rc != 0)); then
    echo "tiny ladder stopped at sample_limit=$n" | tee -a "$project_dir/runs/slurm/tiny-${SLURM_JOB_ID}.summary"
    break
  fi
done
