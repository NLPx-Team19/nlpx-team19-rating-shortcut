#!/usr/bin/env bash
# One command for everything. Needs Python 3.11 or newer; packages go into .venv-* here, not into your system.
#   bash run.sh demo     open the demo in your browser (CPU, downloads about 1 GB the first time)
#   bash run.sh check    recompute our final tables from the saved predictions and compare (CPU, a few minutes)
#   bash run.sh train    train all 18 models again in rerun/ (one GPU with 6 GB or more, about 4.5 h on a T4)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
command -v "$PY" >/dev/null || PY=python
"$PY" -c 'import sys; sys.exit(sys.version_info < (3, 11))' || { echo "Python 3.11 or newer is needed. Set PYTHON=/path/to/python3"; exit 1; }

venv() { # venv NAME pip-arguments...: made once, again if it did not finish
  local d=.venv-$1; shift
  if [ ! -f "$d/done" ]; then
    echo "installing packages into $d (first time only, takes a few minutes)..."
    "$PY" -m venv "$d"
    PATH="$PWD/$d/bin:$PWD/$d/Scripts:$PATH" python -m pip install --disable-pip-version-check "$@"
    touch "$d/done"
  fi
  export PATH="$PWD/$d/bin:$PWD/$d/Scripts:$PATH"
}

case "${1:-}" in
demo)
  shift
  extra=(); [ "$(uname -s)" = Linux ] && extra=(--extra-index-url https://download.pytorch.org/whl/cpu)
  torch=torch; [ "$(uname -s)" = Linux ] && torch="torch==2.14.1+cpu"
  venv demo ${extra[@]+"${extra[@]}"} "$torch" transformers==5.24.1
  exec python demo.py "$@" ;;
check)
  venv check -r requirements.txt
  before=$(cat results/main/summary.md results/inject/summary.md)
  python analyze_main.py results/main; echo; python analyze_inject.py; echo
  if [ "$before" = "$(cat results/main/summary.md results/inject/summary.md)" ]; then echo "SAME: every number matches the published tables."
  else echo "DIFFERENT from the published tables, see: git diff results"; exit 1; fi ;;
train)
  venv train -r requirements-gpu.txt
  python -c 'import torch, sys; ok = torch.cuda.is_available() or torch.xpu.is_available(); sys.exit(None if ok else "No GPU found. On Google Colab: Runtime > Change runtime type > T4 GPU.")'
  if [ ! -d rerun ]; then # a copy without our finished runs, so nothing is skipped and our results stay as they are
    mkdir rerun.new; git archive HEAD | tar -x -C rerun.new
    rm -f rerun.new/results/main/*_seed* rerun.new/results/main/summary.md rerun.new/results/inject/*
    mv rerun.new rerun
  fi
  cd rerun; bash run_main.sh; echo "Finished. Compare rerun/results/main/summary.md with results/main/summary.md." ;;
*) sed -n '2,5p' "$0"; exit 1 ;;
esac
