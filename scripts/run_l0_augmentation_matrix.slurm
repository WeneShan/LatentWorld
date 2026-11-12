#!/usr/bin/env bash
# L0 budget × augmentation matrix for exact P4 Direct path.
# A0 is a hard gate; A1-A4 run only if A0 canonical train >= 95%.
#SBATCH --job-name=lw-l0-aug
#SBATCH --account=gordonboateng_fyp
#SBATCH --partition=gpu3090
#SBATCH --qos=1gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --no-requeue
#SBATCH --output=/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/slurm/%x-%j.out
#SBATCH --error=/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/slurm/%x-%j.err

set -euo pipefail
project_dir=/gpfs/work/cpt/haoranzheng23/LatentWorld
run_dir=$project_dir/runs/l0_augmentation_matrix_active1_seed0
source "$project_dir/scripts/activate.sh"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SLURM_EXPORT_ENV=ALL PYTHONHASHSEED=0
cd "$project_dir"
exec srun --gpus=1 --ntasks=1 --cpus-per-task=2 --export=ALL \
  "$project_dir/.venv/bin/python" -u -m latentworld.l0_augmentation_matrix \
  --config "$project_dir/configs/l0_augmentation_matrix.json" \
  --output "$run_dir"
