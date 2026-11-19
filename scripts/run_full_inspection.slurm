#!/bin/bash
#SBATCH --job-name=lw-full-inspect
#SBATCH --account=gordonboateng_fyp
#SBATCH --partition=gpu4090,gpu3090
#SBATCH --qos=1gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/gpfs/work/cpt/haoranzheng23/LatentWorld/logs/full_inspection/%j.out
#SBATCH --error=/gpfs/work/cpt/haoranzheng23/LatentWorld/logs/full_inspection/%j.err
set -euo pipefail
project=/gpfs/work/cpt/haoranzheng23/LatentWorld
cd "$project"
new_run="$project/runs/full_inspection_${SLURM_JOB_ID}"
old_run="$project/runs/joint_nep_300_3204536"
bash scripts/run_joint_benchmark.sh --config configs/joint_nep_300.json \
    --dataset ../dataset/joint_nep_300_3204536 --output "$new_run" \
    --max-seconds 27900 --full-inspection-evidence --reuse-nep-from "$old_run"
PYTHONPATH="$project/src" "$project/.venv/bin/python" scripts/compare_inspection_evidence.py "$old_run" "$new_run"
