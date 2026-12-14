#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo 'Usage: bash model/benchmarking/environments/install_model_environment.sh NEW_VENV [PYTHON3.10]' >&2
  exit 2
fi
ne_env=$1
ne_python=${2:-python3.10}
if [[ -e "$ne_env" || -L "$ne_env" ]]; then
  echo "Choose a new environment path: $ne_env" >&2
  exit 2
fi
"$ne_python" -c 'import sys; assert sys.version_info[:2] == (3,10)'
"$ne_python" -m venv "$ne_env"
ne_pip=("$ne_env/bin/python" -m pip)
"${ne_pip[@]}" install 'pip==24.3.1' 'setuptools==75.8.0' 'wheel==0.45.1'
"${ne_pip[@]}" install 'torch==2.5.1' --index-url https://download.pytorch.org/whl/cpu
"${ne_pip[@]}" install nicheenergy
"${ne_pip[@]}" check
JAX_PLATFORMS=cpu "$ne_env/bin/python" -c 'from nicheenergy import NicheEnergy; print("NicheEnergy import OK")'
echo "Created CPU environment: $ne_env. GPU training requires the PyTorch CUDA build described in README.md."
