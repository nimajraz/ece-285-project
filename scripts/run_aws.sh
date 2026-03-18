#!/usr/bin/env bash
# Run full experiment on AWS (EC2 or SageMaker). Uses GPU if available.
set -e
cd "$(dirname "$0")/.."
PROJECT_ROOT="$(pwd)"
echo "Project root: $PROJECT_ROOT"

# Optional: virtualenv (uncomment if you want isolation)
# python3 -m venv venv && source venv/bin/activate

echo "=== Installing dependencies ==="
pip install -q -r requirements.txt
pip install -q remotezip inflate64

echo "=== Data: download PSML (real) or skip and use synthetic ==="
if [[ "${USE_SYNTHETIC:-0}" == "1" ]]; then
  echo "USE_SYNTHETIC=1: skipping download, will use synthetic data."
else
  python3 download_data.py || { echo "Download failed or no network; run with USE_SYNTHETIC=1 for synthetic."; exit 1; }
fi

echo "=== Running ablation (4 models, real PSML or synthetic) ==="
python3 run_weather_attn_ablation.py ${USE_SYNTHETIC:+--synthetic}

echo "=== Done. Results in $PROJECT_ROOT/results/ and $PROJECT_ROOT/checkpoints/ ==="
ls -la results/ checkpoints/ 2>/dev/null || true
