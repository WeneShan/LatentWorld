#!/usr/bin/env bash
#SBATCH --job-name=lw-v5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=outputs/slurm/v5-%A_%a.out
#SBATCH --error=outputs/slurm/v5-%A_%a.err

set -euo pipefail

project_dir="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
python_bin="$project_dir/.venv/bin/python"

mkdir -p "$project_dir/outputs/slurm" "$project_dir/runs/v5_shared_fits"
cd "$project_dir"
unset PYTHONHOME
export PYTHONPATH="$project_dir/src:$project_dir/scripts:$project_dir/.deps/lg_vae:$project_dir/.deps/discrete_flow"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

task=${SLURM_ARRAY_TASK_ID:?use array indices 0 through 9}
(( task >= 0 && task < 10 ))
seed=$((41 + task / 2))
shard=$((task % 2))

echo "=== Job ${SLURM_JOB_ID} (task=${task}, seed=${seed}, shard=${shard}/2) started on $(hostname) at $(date -Iseconds) ==="
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used --format=csv,noheader

for study in e1_e3 e2_q12 e4_homer e5_timing; do
    echo "--- Starting ${study} (seed=${seed}, shard=${shard}) at $(date -Iseconds) ---"
    "$python_bin" -u "scripts/v5_run_${study}.py" \
        --seed "$seed" \
        --shard-idx "$shard" \
        --num-shards 2 \
        --fit-dir "$project_dir/runs/v5_shared_fits"
    echo "--- Finished ${study} (seed=${seed}, shard=${shard}) at $(date -Iseconds) ---"
done

echo "=== Job ${SLURM_JOB_ID} (task=${task}) ALL STUDIES COMPLETED at $(date -Iseconds) ==="
