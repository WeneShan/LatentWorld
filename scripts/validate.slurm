#!/usr/bin/env bash
#SBATCH --job-name=latentworld-check
#SBATCH --account=gordonboateng_fyp
#SBATCH --partition=gpu3090
#SBATCH --qos=gpudebug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/slurm/%x-%j.out
#SBATCH --error=/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/slurm/%x-%j.err
set -euo pipefail
export PYTHONHASHSEED=0 SLURM_EXPORT_ENV=ALL
srun --gpus=1 --ntasks=1 --cpus-per-task=1 --export=ALL bash /gpfs/work/cpt/haoranzheng23/LatentWorld/scripts/bootstrap.sh "$@" --validate-only
