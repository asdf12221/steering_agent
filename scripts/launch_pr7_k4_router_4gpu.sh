#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=2

PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL="${MODEL:-meta-llama/Llama-3.2-3B-Instruct}"
DATA_DIR="${DATA_DIR:-$ROOT/datasets}"
OUT="${OUT:-$ROOT/results/pr7-k4-router-signal}"
GPU_MIB="${GPU_MIB:-21000}"
PR7_AUDIT_DIR="${PR7_AUDIT_DIR:-}"

# Strictly at most 4 GPUs by default
GPUS=(0 1 2 3)
TASKS=(syco refuse social code arithmetic game hallu logic bias)

LOCKS="$OUT/logs/queue_locks"
mkdir -p "$OUT/logs" "$LOCKS"
rm -rf "$LOCKS"/*

EXTRA_ARGS=()
REPORT_EXTRA=()
if [[ -n "$PR7_AUDIT_DIR" && -d "$PR7_AUDIT_DIR" ]]; then
  EXTRA_ARGS+=(--pr7-audit-dir "$PR7_AUDIT_DIR")
  REPORT_EXTRA+=(--pr7-audit-dir "$PR7_AUDIT_DIR")
fi

worker() {
  local gpu="$1"
  for task in "${TASKS[@]}"; do
    if mkdir "$LOCKS/$task" 2>/dev/null; then
      echo "[gpu$gpu] start $task at $(date)" >> "$OUT/logs/gpu${gpu}.log"
      CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON_BIN" -u scripts/run_pr7_k4_router_signal.py \
        --model "$MODEL" \
        --data-dir "$DATA_DIR" \
        --tasks "$task" \
        --methods local_contrast tf_contrast \
        --gpu-mib "$GPU_MIB" \
        --out "$OUT" \
        "${EXTRA_ARGS[@]}" \
        >> "$OUT/logs/gpu${gpu}.log" 2>&1

      CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON_BIN" -u scripts/run_pr7_k4_router_signal.py \
        --model "$MODEL" \
        --data-dir "$DATA_DIR" \
        --tasks "$task" \
        --methods opt_mid \
        --gpu-mib "$GPU_MIB" \
        --out "$OUT" \
        "${EXTRA_ARGS[@]}" \
        >> "$OUT/logs/gpu${gpu}.log" 2>&1
      echo "[gpu$gpu] done $task at $(date)" >> "$OUT/logs/gpu${gpu}.log"
    fi
  done
}

for g in "${GPUS[@]}"; do
  worker "$g" &
done
wait

"$PYTHON_BIN" -u scripts/report_pr7_k4_router_signal.py "$OUT" "${REPORT_EXTRA[@]}"
echo "ALL DONE at $(date)" > "$OUT/logs/ALL_DONE.flag"
