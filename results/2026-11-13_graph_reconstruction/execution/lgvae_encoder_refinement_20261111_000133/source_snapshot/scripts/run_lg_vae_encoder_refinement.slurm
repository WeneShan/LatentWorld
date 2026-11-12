#!/usr/bin/env bash
#SBATCH --job-name=lgvae-encoder-only
#SBATCH --account=yushanpan_fyp
#SBATCH --partition=gpu4090,gpu3090
#SBATCH --qos=2gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --no-requeue
#SBATCH --output=/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/slurm/lgvae-encoder-only-%j.out
#SBATCH --error=/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/slurm/lgvae-encoder-only-%j.err
set -euo pipefail
project_dir=/gpfs/work/cpt/haoranzheng23/LatentWorld
cd "$project_dir"
source_dir=${1:?completed 80000-step source required}
output_dir=${2:?independent output directory required}
unset PYTHONHOME
export PYTHONPATH="$project_dir/src" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
printf 'SLURM_JOB_ID=%s SLURM_STEP_ID=%s CUDA_VISIBLE_DEVICES=%s\n' "${SLURM_JOB_ID-}" "${SLURM_STEP_ID-}" "${CUDA_VISIBLE_DEVICES-}"
hostname
nvidia-smi --query-gpu=uuid,name,memory.total,memory.used --format=csv,noheader
exec "$project_dir/.venv/bin/python" -u scripts/train_lg_vae_refinement.py \
    --source "$source_dir" --output "$output_dir" \
    --config "$project_dir/configs/lg_vae_encoder_refinement.json" --max-seconds "${TRAIN_MAX_SECONDS:-9000}"
