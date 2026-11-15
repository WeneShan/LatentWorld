#!/bin/bash
set -euo pipefail
cd /gpfs/work/cpt/haoranzheng23/LatentWorld
unset PYTHONHOME
export PYTHONPATH=/gpfs/work/cpt/haoranzheng23/LatentWorld/src
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export FYP_DATA_ROOT=/gpfs/work/cpt/haoranzheng23/dataset/modeling_env_dynamics
export FYP_ROOT=/gpfs/work/cpt/haoranzheng23/LatentWorld/vendor/sgm
export FYP_TEXT_MODEL_PATH=/gpfs/work/cpt/haoranzheng23/dataset/modeling_env_dynamics/models/all-MiniLM-L6-v2
export FYP_TEXT_CACHE_DIR=/gpfs/work/cpt/haoranzheng23/dataset/latentworld/cache/sgm_text
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
/gpfs/work/cpt/haoranzheng23/reproduce/SGM/.venv/bin/python -u scripts/collect_relation_evidence.py collect --output /gpfs/work/cpt/haoranzheng23/dataset/latentworld/relation_evidence_v1_20261113_035000 --train 20 --val 5 --steps 40
/gpfs/work/cpt/haoranzheng23/reproduce/SGM/.venv/bin/python -u scripts/collect_relation_evidence.py extract --output /gpfs/work/cpt/haoranzheng23/dataset/latentworld/relation_evidence_v1_20261113_035000
