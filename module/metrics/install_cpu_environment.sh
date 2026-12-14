#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo 'Usage: bash module/metrics/install_cpu_environment.sh NEW_VENV [PYTHON3.10]' >&2
  exit 2
fi
ne_metric_env=$1
ne_python=${2:-python3.10}
ne_metrics=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
if [[ -e "$ne_metric_env" || -L "$ne_metric_env" ]]; then
  echo "Choose a new environment path: $ne_metric_env" >&2
  exit 2
fi
"$ne_python" -c 'import sys; assert sys.version_info[:2] == (3,10)'
"$ne_python" -m venv "$ne_metric_env"
ne_pip=("$ne_metric_env/bin/python" -m pip)
"${ne_pip[@]}" install 'pip==24.3.1' 'setuptools==75.8.0' 'wheel==0.45.1'
"${ne_pip[@]}" install 'torch==2.5.1' --index-url https://download.pytorch.org/whl/cpu
"${ne_pip[@]}" install -r "$ne_metrics/../../model/benchmarking/environments/model-cpu-lock.txt"
"${ne_pip[@]}" install --no-deps -r "$ne_metrics/metrics-extra-requirements.txt"
JAX_PLATFORMS=cpu "$ne_metric_env/bin/python" -c 'import scib_metrics; assert scib_metrics.__version__ == "0.5.6"; print("CPU metrics import OK")'
echo "Created independent CPU metric environment: $ne_metric_env"
