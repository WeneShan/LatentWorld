#!/usr/bin/env bash
#SBATCH --job-name=lw-v5-satpack
#SBATCH --partition=sat3090
#SBATCH --qos=sat8gpus
#SBATCH --array=0-2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=28G
#SBATCH --time=06:00:00
#SBATCH --output=outputs/slurm/%x-%A_%a.out
#SBATCH --error=outputs/slurm/%x-%A_%a.err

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

case "${SLURM_ARRAY_TASK_ID}" in
    0) tasks=(0 1 2) ;;
    1) tasks=(3 4 5) ;;
    2) tasks=(6 7) ;;
    *) echo "Unexpected SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}" >&2; exit 2 ;;
esac

echo "=== Satpack Job ${SLURM_JOB_ID} (pack=${SLURM_ARRAY_TASK_ID}, tasks=${tasks[*]}) started on $(hostname) at $(date -Iseconds) ==="
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used --format=csv,noheader

for study in e1_e3 e2_q12; do
    echo "=== Starting ${study} for tasks (${tasks[*]}) at $(date -Iseconds) ==="
    pids=()
    for task in "${tasks[@]}"; do
        seed=$((41 + task / 2))
        shard=$((task % 2))
        "$python_bin" -u "scripts/v5_run_${study}.py" \
            --seed "$seed" \
            --shard-idx "$shard" \
            --num-shards 2 \
            --fit-dir "$project_dir/runs/v5_shared_fits" \
            > "$project_dir/outputs/slurm/satpack-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}-${study}-s${seed}-p${shard}.log" 2>&1 &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do
        wait "$pid"
    done
    echo "=== Completed ${study} for tasks (${tasks[*]}) at $(date -Iseconds) ==="
done

echo "=== Satpack Job ${SLURM_JOB_ID} (pack=${SLURM_ARRAY_TASK_ID}) COMPLETED at $(date -Iseconds) ==="
