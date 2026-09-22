#!/usr/bin/env bash
set -euo pipefail
project_dir=/gpfs/work/cpt/haoranzheng23/LatentWorld
base_python=/gpfs/spack/opt/linux-rocky8-icelake/gcc-8.5.0/python-3.10.10-typ5hp7mkhng7l732ramruyznkuiozqt/bin/python3.10
export LATENTWORLD_DATA_ROOT=/gpfs/work/cpt/haoranzheng23/dataset/latentworld
export TMPDIR="$LATENTWORLD_DATA_ROOT/cache/tmp"
export PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
unset PYTHONPATH PYTHONHOME HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
mkdir -p "$TMPDIR" "$project_dir/runs/bootstrap"
cd "$project_dir"
bootstrap_start=$(date +%s)
exec 9>"$project_dir/.bootstrap.lock"
flock 9
echo "BOOTSTRAP START $(date -Iseconds)"
test -x .venv/bin/python || "$base_python" -m venv .venv
"$base_python" scripts/download_models.py > "runs/bootstrap/models-${SLURM_JOB_ID:-local}.log" 2>&1 &
model_download_pid=$!
wheel_path="$LATENTWORLD_DATA_ROOT/wheels/torch-2.3.1+cu121-cp310-cp310-linux_x86_64.whl"
"$base_python" scripts/range_download.py \
  'https://download.pytorch.org/whl/cu121/torch-2.3.1%2Bcu121-cp310-cp310-linux_x86_64.whl' \
  "$wheel_path" --size 780963996 --sha256 f0deb5d2f932a68ed54625ba140eddbf2af22be978ee19b9b63c986add6425b2
.venv/bin/python -m pip install --no-compile --timeout 90 --retries 6 "$wheel_path"
.venv/bin/python -m pip install --no-compile --timeout 90 --retries 6 -r requirements.txt
# activate.sh adds src to PYTHONPATH. Rebuilding an editable installation is
# unnecessary here and needlessly downloads a fresh, unpinned build backend
# on every GPU allocation. All runtime dependencies were installed above.
.venv/bin/python -m pip freeze > requirements-lock.txt
wait "$model_download_pid"
echo "BOOTSTRAP COMPLETE $(date -Iseconds)"
if [[ "${1:-}" == "--assets-only" ]]; then
  exit 0
fi
bootstrap_end=$(date +%s)
export LATENTWORLD_BOOTSTRAP_SECONDS=$((bootstrap_end - bootstrap_start))
source scripts/activate.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec .venv/bin/python -u scripts/pipeline.py "$@"
