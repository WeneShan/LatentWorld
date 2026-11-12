#!/usr/bin/env bash
# Safety wrapper: no Flow command is allowed to run unless the recursive
# predictive adapter gate explicitly authorizes it.  Replace the
# marked command only after the target cache and Flow implementation are ready.
#SBATCH --job-name=lw-sgm-flow
#SBATCH --account=yushanpan_fyp
#SBATCH --partition=gpu3090
#SBATCH --qos=2gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --output=/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/slurm/%x-%j.out
#SBATCH --error=/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/slurm/%x-%j.err

set -euo pipefail
project=/gpfs/work/cpt/haoranzheng23/LatentWorld
run="$project/runs/sgm_predictive_adapter_v2"
python_bin="$project/.venv/bin/python"
cd "$project"
export PYTHONPATH="$project/src"
export PYTHONUNBUFFERED=1

"$python_bin" - <<'PY'
import json
from pathlib import Path
gate = json.loads(Path("/gpfs/work/cpt/haoranzheng23/LatentWorld/runs/sgm_predictive_adapter_v2/gate.json").read_text())
if gate.get("flow_authorized") is not True or gate.get("passed") is not True:
    raise SystemExit("Teacher gate failed: refusing to start Flow")
print("Teacher gate passed; Flow stage may be started by an explicit training command.")
PY

# Intentionally no implicit Flow launch.  The target cache and a reviewed
# Flow entrypoint must be supplied explicitly after the gate passes.
