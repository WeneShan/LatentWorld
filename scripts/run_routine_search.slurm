#!/bin/bash
#SBATCH --job-name=lw-routines
#SBATCH --account=gordonboateng_fyp
#SBATCH --partition=gpu4090,gpu3090
#SBATCH --qos=1gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --mem=20G
#SBATCH --time=04:00:00
set -euo pipefail
run_dir=$1
data_dir=$2
cd "$run_dir/source"
unset PYTHONHOME
export PYTHONPATH="$PWD/scripts:$PWD/src:$PWD/.deps/lg_vae:$PWD/.deps/discrete_flow"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec 9>"$run_dir/experiment.lock"
flock -n 9
echo "Experiment $SLURM_JOB_ID.${SLURM_STEP_ID:-batch} on $(hostname)"
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader
exec .venv/bin/python -u scripts/run_routine_search.py experiment --run "$run_dir" --dataset "$data_dir"
