#!/bin/bash
set -euo pipefail
cd /gpfs/work/cpt/haoranzheng23/LatentWorld
unset PYTHONHOME
export PYTHONPATH=/gpfs/work/cpt/haoranzheng23/LatentWorld/src:/gpfs/work/cpt/haoranzheng23/LatentWorld/.deps/lg_vae
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
printf 'SLURM_JOB_ID=%s SLURM_STEP_ID=%s CUDA_VISIBLE_DEVICES=%s\n' "${SLURM_JOB_ID-}" "${SLURM_STEP_ID-}" "${CUDA_VISIBLE_DEVICES-}"
exec /gpfs/work/cpt/haoranzheng23/LatentWorld/.venv/bin/python -u scripts/train_bayesian_evidence.py --dataset /gpfs/work/cpt/haoranzheng23/dataset/latentworld/relation_evidence200_20261113_160841 --output /gpfs/work/cpt/haoranzheng23/LatentWorld/runs/lg_bayesian_evidence200_resume_20261115_190326 --source /gpfs/work/cpt/haoranzheng23/LatentWorld/runs/lg_vae_data500_20261104_180600 --baseline /gpfs/work/cpt/haoranzheng23/LatentWorld/runs/lg_bayesian_evidence_20261113_132719 --config /gpfs/work/cpt/haoranzheng23/LatentWorld/configs/lg_bayesian_evidence_200.json --comparison-mode scaling --resume-checkpoint /gpfs/work/cpt/haoranzheng23/LatentWorld/runs/lg_bayesian_evidence200_20261113_160841/codec_last.pt --max-seconds 3600
