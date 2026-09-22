#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
export TMPDIR=/gpfs/work/cpt/haoranzheng23/dataset/latentworld/cache/tmp
mkdir -p "$TMPDIR"
test -x "$project_dir/.venv/bin/python" || python3.10 -m venv "$project_dir/.venv"
"$project_dir/.venv/bin/python" -m pip install --no-compile 'torch==2.3.1' --index-url https://download.pytorch.org/whl/cu121
"$project_dir/.venv/bin/python" -m pip install --no-compile -r "$project_dir/requirements.txt"
"$project_dir/.venv/bin/python" -m pip install --no-compile --no-deps -e "$project_dir"
"$project_dir/.venv/bin/python" -m pip freeze > "$project_dir/requirements-lock.txt"
