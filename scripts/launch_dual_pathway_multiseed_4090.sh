#!/usr/bin/env bash
# Bounded <=4 GPU multi-seed launcher with full held-out ablations & paired controls.
# Usage:
#   DATA_JSONL=/path/to/vsi_bench.jsonl VIDEO_ROOT=/path/to/videos \
#   MODEL=Qwen/Qwen3-VL-4B-Instruct QUESTION_TYPE=object_counting \
#   GPU_IDS="0 1 2 3" SEEDS="42 43 44 45" \
#   bash scripts/launch_dual_pathway_multiseed_4090.sh

set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen3-VL-4B-Instruct}"
DATA_JSONL="${DATA_JSONL:?Set DATA_JSONL to VSI-Bench/CV-Bench JSONL path}"
VIDEO_ROOT="${VIDEO_ROOT:-.}"
QUESTION_TYPE="${QUESTION_TYPE:-object_counting}"
OUT_ROOT="${OUT_ROOT:-results/dual-pathway-${QUESTION_TYPE}-multiseed-$(date +%Y%m%d-%H%M%S)}"
NUM_FRAMES="${NUM_FRAMES:-16}"
LAYERS="${LAYERS:-12 16 24}"
STRENGTHS="${STRENGTHS:-0.1 0.25 0.4}"
NULL_SAMPLES="${NULL_SAMPLES:-10}"

read -r -a GPU_LIST <<< "${GPU_IDS:-0 1 2 3}"
if [ "${#GPU_LIST[@]}" -gt 4 ]; then
  GPU_LIST=("${GPU_LIST[@]:0:4}")
fi
MAX_WORKERS="${#GPU_LIST[@]}"

read -r -a SEED_LIST <<< "${SEEDS:-42 43 44 45}"

mkdir -p "$OUT_ROOT"
echo "Running ${#SEED_LIST[@]} seeds (${SEED_LIST[*]}) for task=${QUESTION_TYPE} on <=${MAX_WORKERS} GPUs (${GPU_LIST[*]}) -> $OUT_ROOT"

FAILED=0
idx=0
while [ "$idx" -lt "${#SEED_LIST[@]}" ]; do
  PIDS=()
  for slot in $(seq 0 $((MAX_WORKERS - 1))); do
    if [ "$idx" -ge "${#SEED_LIST[@]}" ]; then
      break
    fi
    gpu="${GPU_LIST[$slot]}"
    seed="${SEED_LIST[$idx]}"
    out_dir="${OUT_ROOT}/seed-${seed}"
    mkdir -p "$out_dir"
    echo "[GPU ${gpu}] Starting seed=${seed} -> ${out_dir}"
    CUDA_VISIBLE_DEVICES="${gpu}" python3 scripts/run_dual_pathway_spatial.py \
      --data-jsonl "$DATA_JSONL" \
      --video-root "$VIDEO_ROOT" \
      --model "$MODEL" \
      --question-type "$QUESTION_TYPE" \
      --group-column scene_name \
      --seed "$seed" \
      --layers $LAYERS \
      --strengths $STRENGTHS \
      --num-frames "$NUM_FRAMES" \
      --null-control-samples "$NULL_SAMPLES" \
      --run-heldout-ablations \
      --out "$out_dir" \
      > "${out_dir}/stdout.log" 2> "${out_dir}/stderr.log" &
    PIDS+=($!)
    idx=$((idx + 1))
  done
  for pid in "${PIDS[@]}"; do
    if ! wait "$pid"; then
      FAILED=$((FAILED + 1))
    fi
  done
done

if [ "$FAILED" -eq 0 ]; then
  echo "Aggregating multi-seed results..."
  python3 scripts/summarize_dual_pathway_multiseed.py "$OUT_ROOT"
fi

echo "Completed all seeds (failed=${FAILED}). Summary at ${OUT_ROOT}/multiseed_summary.json"
exit "$FAILED"
