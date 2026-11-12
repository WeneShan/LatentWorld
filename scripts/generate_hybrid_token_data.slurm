#!/usr/bin/env bash
# SGM trajectory generation only; the model never receives the labels at deployment.
#SBATCH --job-name=lw-token-data
#SBATCH --account=gordonboateng_fyp
#SBATCH --partition=cpudebug
#SBATCH --qos=cpudebug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/slurm/%x-%j.out
#SBATCH --error=/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/slurm/%x-%j.err
set -euo pipefail
project_dir=/gpfs/work/cpt/haoranzheng23/LatentWorld
source "$project_dir/scripts/activate.sh"
output=${HYBRID_TOKEN_DATASET:-/gpfs/work/cpt/haoranzheng23/dataset/latentworld/trajectories/hybrid_token_v2_200}
if [ -e "$output/manifest.json" ]; then
  echo "Refusing to overwrite existing dataset: $output" >&2
  exit 3
fi
mkdir -p "$output"
exec "$SGM_PYTHON" -u -m latentworld.sgm_worker collect \
  --output "$output" --train 200 --val 40 --test 100 --steps 100 --probability 0.75
