#!/bin/bash
#SBATCH --job-name=lw-nep-joint-v2
#SBATCH --account=gordonboateng_fyp
#SBATCH --partition=gpu3090
#SBATCH --qos=1gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/gpfs/work/cpt/haoranzheng23/LatentWorld/logs/joint_nep_v2/%j.out
#SBATCH --error=/gpfs/work/cpt/haoranzheng23/LatentWorld/logs/joint_nep_v2/%j.err
set -euo pipefail
project_dir=/gpfs/work/cpt/haoranzheng23/LatentWorld
run_tag="joint_nep_v2_${SLURM_JOB_ID}"
exec /bin/bash "$project_dir/scripts/run_joint_benchmark.sh" \
  --config "$project_dir/configs/joint_nep_benchmark_v2.json" \
  --dataset "/gpfs/work/cpt/haoranzheng23/dataset/joint_nep_v2_20261116" \
  --output "$project_dir/runs/$run_tag" \
  --max-seconds 36000
