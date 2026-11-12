#!/usr/bin/env bash
#SBATCH --job-name=lgvae-budget80k
#SBATCH --account=yushanpan_fyp
#SBATCH --partition=gpu3090
#SBATCH --qos=2gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --output=/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/slurm/lgvae-budget80k-%j.out
#SBATCH --error=/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/slurm/lgvae-budget80k-%j.err
set -euo pipefail
project_dir=/gpfs/work/cpt/haoranzheng23/LatentWorld
cd "$project_dir"
source_dir=${1:?original completed run required}
result_dir=${2:?new result directory required}
unset PYTHONHOME
export PYTHONPATH="$project_dir/src" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
hostname
nvidia-smi --query-gpu=uuid,name,memory.total,memory.used --format=csv,noheader
exec /bin/bash "$project_dir/scripts/run_official_lg_vae.sh" \
    --config "$project_dir/configs/lg_vae_sgm_1000_80k.json" \
    --artifacts /gpfs/work/cpt/haoranzheng23/dataset/latentworld/sgm_agent_graph_memory_1000_20261110 \
    --extend-from "$source_dir" --output "$result_dir" --max-seconds 10800
