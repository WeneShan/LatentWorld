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
printf 'SLURM_JOB_ID=%s SLURM_STEP_ID=%s CUDA_VISIBLE_DEVICES=%s\n' "${SLURM_JOB_ID-}" "${SLURM_STEP_ID-}" "${CUDA_VISIBLE_DEVICES-}"
/gpfs/work/cpt/haoranzheng23/reproduce/SGM/.venv/bin/python -u scripts/collect_relation_evidence.py collect --output /gpfs/work/cpt/haoranzheng23/dataset/latentworld/relation_evidence200_20261113_160841 --extend-from /gpfs/work/cpt/haoranzheng23/dataset/latentworld/relation_evidence_v1_20261113_035000 --train 200 --val 5 --steps 40
/gpfs/work/cpt/haoranzheng23/reproduce/SGM/.venv/bin/python -u scripts/collect_relation_evidence.py extract --output /gpfs/work/cpt/haoranzheng23/dataset/latentworld/relation_evidence200_20261113_160841
export PYTHONPATH=/gpfs/work/cpt/haoranzheng23/LatentWorld/src:/gpfs/work/cpt/haoranzheng23/LatentWorld/.deps/lg_vae
exec /gpfs/work/cpt/haoranzheng23/LatentWorld/.venv/bin/python -u scripts/train_bayesian_evidence.py --dataset /gpfs/work/cpt/haoranzheng23/dataset/latentworld/relation_evidence200_20261113_160841 --output /gpfs/work/cpt/haoranzheng23/LatentWorld/runs/lg_bayesian_evidence200_20261113_160841 --source /gpfs/work/cpt/haoranzheng23/LatentWorld/runs/lg_vae_data500_20261104_180600 --baseline /gpfs/work/cpt/haoranzheng23/LatentWorld/runs/lg_bayesian_evidence_20261113_132719 --config /gpfs/work/cpt/haoranzheng23/LatentWorld/configs/lg_bayesian_evidence_200.json --comparison-mode scaling --max-seconds 1800
