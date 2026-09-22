#!/usr/bin/env bash
export LATENTWORLD_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export LATENTWORLD_DATA_ROOT="${LATENTWORLD_DATA_ROOT:-/gpfs/work/cpt/haoranzheng23/dataset/latentworld}"
export SGM_PYTHON="${SGM_PYTHON:-/gpfs/work/cpt/haoranzheng23/reproduce/SGM/.venv/bin/python}"
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
source "$LATENTWORLD_ROOT/.venv/bin/activate"
export PYTHONPATH="$LATENTWORLD_ROOT/src"
export HF_HOME="$LATENTWORLD_DATA_ROOT/cache/huggingface"
export TMPDIR="$LATENTWORLD_DATA_ROOT/cache/tmp"
mkdir -p "$TMPDIR"
export MPLCONFIGDIR="$LATENTWORLD_DATA_ROOT/cache/matplotlib"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1
cd "$LATENTWORLD_ROOT"
