#!/usr/bin/env bash
#SBATCH --job-name=lw-stage3
#SBATCH --account=yushanpan_fyp
#SBATCH --partition=gpudebug
#SBATCH --qos=gpudebug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=36G
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/work/cpt/jiachenhou23/LatentWorld/outputs/slurm/%x-%j.out
#SBATCH --error=/gpfs/work/cpt/jiachenhou23/LatentWorld/outputs/slurm/%x-%j.err

set -euo pipefail

project_dir=/gpfs/work/cpt/jiachenhou23/LatentWorld
python_bin="$project_dir/.venv/bin/python"

mkdir -p "$project_dir/outputs/slurm"
cd "$project_dir"
unset PYTHONHOME
export PYTHONPATH="$project_dir/scripts:$project_dir/src:$project_dir/.deps/lg_vae:$project_dir/.deps/discrete_flow"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

echo "=== Job $SLURM_JOB_ID started on $(hostname) at $(date -Iseconds) ==="
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used --format=csv,noheader

"$python_bin" -u scripts/run_stage3_sensitivity_and_replay.py \
  --source-run "$project_dir/runs/b2_confirmatory_20261205" \
  --stage2-run "$project_dir/runs/b2_stage2_20261205" \
  --stage1-run "$project_dir/runs/stage1_gonogo_20261205" \
  --homer-root "/gpfs/work/cpt/jiachenhou23/datasets/HOMER_PLUS" \
  --homer-cache "$project_dir/runs/stage1_native_cache" \
  --vh-template "/gpfs/work/cpt/jiachenhou23/datasets/rail_tasksim_homer/example_graphs/CustomScene2_graph.json" \
  --run "$project_dir/runs/stage3_20261205" \
  --eval-workers 14

echo "=== Job $SLURM_JOB_ID finished at $(date -Iseconds) ==="
