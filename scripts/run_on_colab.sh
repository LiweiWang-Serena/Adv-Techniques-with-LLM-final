#!/usr/bin/env bash
# Runs on the Colab GPU runtime: installs packages, then runs the pipeline.
# Usage: bash scripts/run_on_colab.sh <input csv relative to the project root> [run_id] [output dir]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
INPUT="${1:-data/input_data.csv}"
RUN_ID="${2:-run_$(date +%Y%m%d_%H%M%S)}"
OUT_DIR="${3:-$(dirname "$ROOT")/artifacts/$RUN_ID}"
mkdir -p "$OUT_DIR"

echo "[setup] project root: $ROOT"
echo "[setup] output dir:   $OUT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || echo "[setup] WARNING: no GPU visible"

echo "[setup] installing packages (unsloth, sentence-transformers, requests) ..."
pip install -q unsloth sentence-transformers requests 2>&1 | tail -n 5
python -c "import torch, sys; print('[setup] python', sys.version.split()[0], '| torch', torch.__version__, '| cuda', torch.cuda.is_available())"

if [ -z "${ICD_CLIENT_ID:-}" ] || [ -z "${ICD_CLIENT_SECRET:-}" ]; then
  echo "[setup] WARNING: ICD_CLIENT_ID / ICD_CLIENT_SECRET not set; step 4 (agent) will be skipped"
fi

EXTRA_ARGS=()
if [ -n "${LIMIT:-}" ]; then
  EXTRA_ARGS+=(--limit "$LIMIT")   # smoke test: only the first LIMIT inputs
  echo "[setup] LIMIT=$LIMIT (smoke test)"
fi

python "$ROOT/src/icd11_pipeline.py" \
  --input "$ROOT/$INPUT" \
  --config "$ROOT/config/pipeline_config.json" \
  --data-dir "$ROOT/data" \
  --out "$OUT_DIR" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} 2>&1 | tee "$OUT_DIR/pipeline.log"

echo "[done] artifacts written to $OUT_DIR"
