#!/bin/bash
#SBATCH --job-name=lw-medium
#SBATCH --account=gordonboateng_fyp
#SBATCH --partition=gpu4090,gpu3090
#SBATCH --qos=1gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=6-00:00:00
set -euo pipefail
run_dir=$1
dataset_dir=$2
stage=$3
seed=${4:-41}
cd "$run_dir/source"
unset PYTHONHOME
export PYTHONPATH="$PWD/scripts:$PWD/src:$PWD/.deps/lg_vae:$PWD/.deps/discrete_flow"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader
if [[ "$stage" == jupyter ]]; then
    exec .venv/bin/python -u scripts/run_joint_medium_jupyter.py --run "$run_dir" --worker-dataset "$dataset_dir" --minutes "$4"
fi
if [[ "$stage" == pilot && -n "${5:-}" ]]; then
    .venv/bin/python - "$run_dir/pilot_job.json" <<'PYJOB'
import json,os,sys
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps(dict(job=os.environ['SLURM_JOB_ID'],step=os.environ['SLURM_STEP_ID'],node=os.uname().nodename)))
PYJOB
fi
.venv/bin/python -u scripts/run_joint_medium.py "$stage" --config "$PWD/configs/joint_medium.json" --dataset "$dataset_dir" --run "$run_dir" --seed "$seed"
if [[ "$stage" == pilot && -n "${5:-}" ]]; then
    test -f "$run_dir/pilot/technical_pass.json"
    scontrol release "$5"
fi
