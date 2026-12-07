#!/usr/bin/env bash
#SBATCH --job-name=lw-v5-fastlane
#SBATCH --partition=gpudebug
#SBATCH --qos=gpudebug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=28G
#SBATCH --time=01:00:00
#SBATCH --output=outputs/slurm/%x-%j.out
#SBATCH --error=outputs/slurm/%x-%j.err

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

echo "=== Fastlane Job $SLURM_JOB_ID started on $(hostname) at $(date -Iseconds) ==="
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used --format=csv,noheader

# Phase 1: Run E4 (HOMER+) and E2 (Q=12) across all 10 shards in parallel
for study in e4_homer e2_q12; do
    echo "=== Starting parallel 10-shard wave for ${study} at $(date -Iseconds) ==="
    pids=()
    for task in {0..9}; do
        seed=$((41 + task / 2))
        shard=$((task % 2))
        "$python_bin" -u "scripts/v5_run_${study}.py" \
            --seed "$seed" \
            --shard-idx "$shard" \
            --num-shards 2 \
            --fit-dir "$project_dir/runs/v5_shared_fits" \
            > "$project_dir/outputs/slurm/fastlane-${SLURM_JOB_ID}-${study}-s${seed}-p${shard}.log" 2>&1 &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do
        wait "$pid"
    done
    echo "=== Completed all 10 shards for ${study} at $(date -Iseconds) ==="
done

# Phase 2: Run E5 wall-clock timing strictly SEQUENTIALLY (1 worker at a time, zero contention!)
echo "=== Starting uncontended sequential E5 timing at $(date -Iseconds) ==="
for task in {0..9}; do
    seed=$((41 + task / 2))
    shard=$((task % 2))
    "$python_bin" -u scripts/v5_run_e5_timing.py \
        --seed "$seed" \
        --shard-idx "$shard" \
        --num-shards 2 \
        --fit-dir "$project_dir/runs/v5_shared_fits"
done

# Phase 3: Aggregate completed studies
for study in e4_homer e2_q12 e5_timing; do
    "$python_bin" -u "scripts/v5_run_${study}.py" \
        --aggregate \
        --num-shards 2 \
        --fit-dir "$project_dir/runs/v5_shared_fits"
done

echo "=== Fastlane Job $SLURM_JOB_ID COMPLETED & AGGREGATED at $(date -Iseconds) ==="
