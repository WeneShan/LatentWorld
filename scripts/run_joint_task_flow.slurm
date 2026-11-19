#!/bin/bash
#SBATCH --job-name=lw-task-joint
#SBATCH --account=gordonboateng_fyp
#SBATCH --partition=gpu4090,gpu3090
#SBATCH --qos=1gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --mem=40G
#SBATCH --time=2-00:00:00
#SBATCH --output=/gpfs/work/cpt/haoranzheng23/LatentWorld/logs/joint_task_flow/%j.out
#SBATCH --error=/gpfs/work/cpt/haoranzheng23/LatentWorld/logs/joint_task_flow/%j.err
set -euo pipefail
cd /gpfs/work/cpt/haoranzheng23/LatentWorld
unset PYTHONHOME
export PYTHONPATH="$PWD/src:$PWD/.deps/lg_vae:$PWD/.deps/discrete_flow"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader
exec .venv/bin/python -u scripts/train_joint_task_flow.py \
    --output "$PWD/runs/task_joint_${SLURM_JOB_ID}" \
    --confirmation "$PWD/../dataset/joint_confirmation_${SLURM_JOB_ID}"
