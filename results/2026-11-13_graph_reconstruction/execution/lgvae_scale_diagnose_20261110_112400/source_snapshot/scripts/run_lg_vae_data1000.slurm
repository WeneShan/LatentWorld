#!/usr/bin/env bash
#SBATCH --job-name=lgvae-data1000
#SBATCH --account=yushanpan_fyp
#SBATCH --partition=gpu4090,gpu3090
#SBATCH --qos=2gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --no-requeue
#SBATCH --output=/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/slurm/lgvae-data1000-%j.out
#SBATCH --error=/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/slurm/lgvae-data1000-%j.err
set -euo pipefail
project_dir=/gpfs/work/cpt/haoranzheng23/LatentWorld
cd "$project_dir"
dataset_dir=${1:?new dataset path required}
result_dir=${2:?new training result path required}
unset PYTHONHOME
export PYTHONPATH="$project_dir/src" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
hostname
nvidia-smi --query-gpu=uuid,name,memory.used --format=csv,noheader
"$project_dir/.venv/bin/python" -u - "$dataset_dir" <<'PY'
from pathlib import Path
import subprocess
import sys
from latentworld.common import ROOT, SGM_PYTHON, worker_environment
for mode in ('collect', 'extract'):
    command = [SGM_PYTHON, '-u', str(ROOT/'scripts/expand_sgm_graph_training.py'), mode,
        '--source', str(ROOT.parent/'dataset/latentworld/trajectories/pilot_v1'),
        '--base-artifacts', str(ROOT.parent/'dataset/latentworld/sgm_agent_graph_memory_v1'),
        '--output', str(Path(sys.argv[1]).resolve()), '--total-train', '1000',
        '--reuse-expanded', str(ROOT.parent/'dataset/latentworld/sgm_agent_graph_memory_500_20261104'),
        '--reuse-protocol', str(ROOT/'runs/lg_vae_data500_20261104_180600/protocol.json')]
    print({'stage':mode,'command':command},flush=True)
    subprocess.run(command,cwd=ROOT,env=worker_environment(),check=True)
PY
exec /bin/bash "$project_dir/scripts/run_official_lg_vae.sh" \
    --config "$project_dir/configs/lg_vae_sgm_1000.json" \
    --artifacts "$dataset_dir" --output "$result_dir" --max-seconds 18000
