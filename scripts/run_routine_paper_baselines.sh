#!/bin/bash
set -euo pipefail
dst=$(realpath -m "$1")
parent=$(realpath "$2")
dataset=$(realpath "$3")
[[ "$dst" != "$parent" ]]
cd "$(dirname "$0")/.."
root=$PWD
unset PYTHONHOME
export PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$root/scripts:$root/src:$root/vendor/sgm"
export FYP_DATA_ROOT="$root/../dataset/modeling_env_dynamics" FYP_ROOT="$root/vendor/sgm"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
legacy="$root/../reproduce/SGM/.venv/bin/python"
mkdir -p "$dst/logs"
exec 9>"$dst/run.lock"
flock -n 9
if [[ ! -e "$dst/protocol.json" ]]; then
    "$root/.venv/bin/python" - "$parent/protocol.json" "$dst/protocol.json" <<'PY'
import json, sys
from pathlib import Path
cfg = json.loads(Path(sys.argv[1]).read_text())
cfg['methods'] += ['random','priors','frequentist','myopic','bayesian','hms_static','nep_mlp','nep_gcn','routine_oracle']
cfg['secondary_check_budgets'] = [5,6,7]
with open(sys.argv[2], 'x') as stream:
    json.dump(cfg, stream, indent=2)
PY
fi
if [[ ! -d "$dst/HMS/.git" ]]; then
    git clone --no-checkout https://github.com/StanfordVL/HMS.git "$dst/HMS"
    git -C "$dst/HMS" checkout --detach 06d24fefdfd91980d08479471a4f5a02402f1631
fi
echo "Slurm $SLURM_JOB_ID.${SLURM_STEP_ID:-batch} $(hostname) $(date -Iseconds)"
nvidia-smi --query-gpu=name,uuid,memory.free --format=csv,noheader
for seed in 41 42 43; do
    for method in nep_mlp nep_gcn; do
        if [[ ! -f "$dst/$seed/${method}_fit.json" ]]; then
            "$legacy" -u scripts/train_routine_nep.py fit --config "$dst/protocol.json" --dataset "$dataset" --run "$dst" --method "$method" --seed "$seed" >"$dst/logs/${method}_${seed}_fit.log" 2>&1
        fi
    done
done
export PYTHONPATH="$root/scripts:$root/src:$root/.deps/lg_vae:$root/.deps/discrete_flow"
exec "$root/.venv/bin/python" -u scripts/finish_routine_paper_baselines.py --run "$dst" --parent "$parent" --dataset "$dataset"
