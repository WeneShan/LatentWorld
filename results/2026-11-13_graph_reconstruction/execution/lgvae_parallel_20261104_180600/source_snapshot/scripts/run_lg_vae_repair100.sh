#!/usr/bin/env bash
# First arm: same 100 scenes / 10,000 graphs, auxiliary hard-edge loss only.
set -euo pipefail
project_dir=/gpfs/work/cpt/haoranzheng23/LatentWorld
cd "$project_dir"
: "${SLURM_JOB_ID:?requires verified Slurm allocation}"
result_dir=${1:?new result path required}
unset PYTHONHOME
export PYTHONPATH="$project_dir/src"
export PYTHONNOUSERSITE=1
hostname
nvidia-smi --query-gpu=uuid,name,memory.used --format=csv,noheader
exec /bin/bash "$project_dir/scripts/run_official_lg_vae.sh" \
  --config "$project_dir/configs/lg_vae_sgm_hard_edges.json" \
  --artifacts /gpfs/work/cpt/haoranzheng23/dataset/latentworld/sgm_agent_graph_memory_v1 \
  --output "$result_dir" --max-seconds 7200
