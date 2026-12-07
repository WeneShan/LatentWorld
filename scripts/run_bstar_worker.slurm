#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00

set -euo pipefail

PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="$PROJECT_DIR/.venv/bin/python"

cd "$PROJECT_DIR"
unset PYTHONHOME
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONPATH="src:scripts:.deps/lg_vae:.deps/discrete_flow"

MODE="${1:?Specify worker mode: fresh_shard | fresh_pack | pack_all | e5_first_pack | e4_all | e5_all}"

run_e5_one_homogeneous_host() {
    if [[ -n "${BSTAR_TIMING_HOST:-}" && "$(hostname)" != "$BSTAR_TIMING_HOST" ]]; then
        return 0
    fi
    local CLAIM_DIR="$PROJECT_DIR/logs/bstar_slurm/claims"
    local E5_DIR="$PROJECT_DIR/results/2026-12-07_bstar_e5_timing/shards"
    mkdir -p "$CLAIM_DIR" "$E5_DIR"
    for s in 45 44 43 42; do
        local FINAL_E5="$E5_DIR/seed${s}-part0000-of0001.jsonl"
        local CLAIM_E5="$CLAIM_DIR/e5-seed${s}.claimdir"
        if [[ -f "$FINAL_E5" ]]; then
            continue
        fi
        if ! mkdir "$CLAIM_E5" 2>/dev/null; then
            continue
        fi
        echo "[$(date -Is)] Claimed E5 seed=$s on homogeneous host $(hostname)"
        if "$PYTHON_BIN" -B -u scripts/bstar_run_e5_timing.py --seed "$s" --num-shards 1 --shard-idx 0 --threads 1; then
            echo "[$(date -Is)] Completed E5 seed=$s on $(hostname)"
        else
            local rc=$?
            rmdir "$CLAIM_E5" 2>/dev/null || true
            exit "$rc"
        fi
        break
    done
}

run_e4_pack() {
    local CLAIM_DIR="$PROJECT_DIR/logs/bstar_slurm/claims"
    local SHARD_DIR="$PROJECT_DIR/results/2026-12-07_bstar_e4_occlusion/shards"
    mkdir -p "$CLAIM_DIR" "$SHARD_DIR"
    for s in 45 44 43 42; do
        local FINAL_FILE="$SHARD_DIR/seed${s}-part0000-of0001.jsonl"
        local CLAIM_PATH="$CLAIM_DIR/e4-seed${s}.claimdir"
        if [[ -f "$FINAL_FILE" ]]; then
            continue
        fi
        if ! mkdir "$CLAIM_PATH" 2>/dev/null; then
            continue
        fi
        echo "[$(date -Is)] Claimed E4 seed=$s on $(hostname)"
        if "$PYTHON_BIN" -B -u scripts/bstar_run_e4_occlusion_filter.py --seed "$s" --num-shards 1 --shard-idx 0 --threads 1; then
            echo "[$(date -Is)] Completed E4 seed=$s on $(hostname)"
        else
            local rc=$?
            rmdir "$CLAIM_PATH" 2>/dev/null || true
            exit "$rc"
        fi
        break
    done
}

run_fresh_pack() {
    local NUM_SHARDS="${1:-3}"
    local CLAIM_DIR="$PROJECT_DIR/logs/bstar_slurm/claims"
    local SHARD_DIR="$PROJECT_DIR/results/2026-12-07_bstar_fresh_e1_e2/shards"
    mkdir -p "$CLAIM_DIR" "$SHARD_DIR"
    echo "[$(date -Is)] Starting work-stealing fresh_pack (num_shards=$NUM_SHARDS) on $(hostname)"
    for p in $(seq 0 $((NUM_SHARDS - 1))); do
        for s in 41 42 43 44 45; do
            local FINAL_FILE
            local CLAIM_PATH
            FINAL_FILE=$(printf "%s/seed%d-part%04d-of%04d.jsonl" "$SHARD_DIR" "$s" "$p" "$NUM_SHARDS")
            CLAIM_PATH=$(printf "%s/seed%d-part%04d-of%04d.claimdir" "$CLAIM_DIR" "$s" "$p" "$NUM_SHARDS")
            if [[ -f "$FINAL_FILE" ]]; then
                continue
            fi
            if ! mkdir "$CLAIM_PATH" 2>/dev/null; then
                continue
            fi
            echo "[$(date -Is)] Claimed seed=$s shard=$p/$NUM_SHARDS on $(hostname)"
            if "$PYTHON_BIN" -B -u scripts/bstar_run_fresh_e1_e2.py \
                --benchmark both \
                --seed "$s" \
                --num-shards "$NUM_SHARDS" \
                --shard-idx "$p" \
                --threads 1; then
                echo "[$(date -Is)] Completed seed=$s shard=$p/$NUM_SHARDS on $(hostname)"
            else
                local rc=$?
                rmdir "$CLAIM_PATH" 2>/dev/null || true
                exit "$rc"
            fi
        done
    done
    echo "[$(date -Is)] fresh_pack finished scanning all shards on $(hostname)"
}

if [[ "$MODE" == "fresh_shard" ]]; then
    SEED="${2:?Specify seed}"
    NUM_SHARDS="${3:?Specify num_shards}"
    SHARD_IDX="${4:?Specify shard_idx}"
    echo "[$(date -Is)] Starting B* fresh_e1_e2 seed=$SEED shard=$SHARD_IDX/$NUM_SHARDS on $(hostname)"
    "$PYTHON_BIN" -B -u scripts/bstar_run_fresh_e1_e2.py \
        --benchmark both \
        --seed "$SEED" \
        --num-shards "$NUM_SHARDS" \
        --shard-idx "$SHARD_IDX" \
        --threads 1
    echo "[$(date -Is)] Finished B* fresh_e1_e2 seed=$SEED shard=$SHARD_IDX/$NUM_SHARDS"
elif [[ "$MODE" == "fresh_pack" ]]; then
    run_fresh_pack "${2:-3}"
elif [[ "$MODE" == "e5_first_pack" ]]; then
    run_e5_one_homogeneous_host
    run_fresh_pack "${2:-3}"
    run_e4_pack
elif [[ "$MODE" == "pack_all" ]]; then
    run_e4_pack
    run_fresh_pack "${2:-3}"
    run_e4_pack
    run_e5_one_homogeneous_host
elif [[ "$MODE" == "e4_all" ]]; then
    echo "[$(date -Is)] Starting B* e4_occlusion_filter all seeds on $(hostname)"
    for s in 41 42 43 44 45; do
        echo "[$(date -Is)] Running E4 seed=$s"
        "$PYTHON_BIN" -B -u scripts/bstar_run_e4_occlusion_filter.py --seed "$s" --num-shards 1 --shard-idx 0 --threads 1
    done
    "$PYTHON_BIN" -B -u scripts/bstar_run_e4_occlusion_filter.py --aggregate --num-shards 1 --threads 1
    echo "[$(date -Is)] Finished and aggregated B* e4_occlusion_filter"
elif [[ "$MODE" == "e5_all" ]]; then
    echo "[$(date -Is)] Starting B* e5_timing all seeds on uncontended $(hostname)"
    for s in 41 42 43 44 45; do
        echo "[$(date -Is)] Running E5 seed=$s"
        "$PYTHON_BIN" -B -u scripts/bstar_run_e5_timing.py --seed "$s" --num-shards 1 --shard-idx 0 --threads 1
    done
    "$PYTHON_BIN" -B -u scripts/bstar_run_e5_timing.py --aggregate --num-shards 1 --threads 1
    echo "[$(date -Is)] Finished and aggregated B* e5_timing"
else
    echo "Unknown mode: $MODE" >&2
    exit 2
fi
