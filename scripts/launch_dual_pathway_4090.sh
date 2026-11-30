#!/usr/bin/env bash
# Bounded <=4 GPU launcher for Diagnosis-Driven Dual-Pathway Spatial Steering Agent.
# Usage:
#   DATA_JSONL=/path/to/vsi_bench.jsonl VIDEO_ROOT=/path/to/videos MODEL=Qwen/Qwen3-VL-4B-Instruct \
#   GPU_IDS="0 1 2 3" bash scripts/launch_dual_pathway_4090.sh

set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen3-VL-4B-Instruct}"
DATA_JSONL="${DATA_JSONL:?Set DATA_JSONL to VSI-Bench/CV-Bench JSONL path}"
VIDEO_ROOT="${VIDEO_ROOT:-.}"
OUT_ROOT="${OUT_ROOT:-results/dual-pathway-$(date +%Y%m%d-%H%M%S)}"
NUM_FRAMES="${NUM_FRAMES:-16}"
LAYERS="${LAYERS:-12 16 24}"
STRENGTHS="${STRENGTHS:-0.1 0.25 0.4}"

# Strictly cap concurrent GPU usage to at most 4 GPUs.
read -r -a GPU_LIST <<< "${GPU_IDS:-0 1 2 3}"
if [ "${#GPU_LIST[@]}" -gt 4 ]; then
  GPU_LIST=("${GPU_LIST[@]:0:4}")
fi
MAX_WORKERS="${#GPU_LIST[@]}"

TASKS=(
  "object_counting"
  "object_abs_distance"
  "object_size_estimation"
  "room_size_estimation"
  "object_rel_distance"
  "object_rel_direction_easy"
  "route_planning"
  "obj_appearance_order"
)

mkdir -p "$OUT_ROOT"
echo "Running ${#TASKS[@]} tasks using at most ${MAX_WORKERS} GPUs (${GPU_LIST[*]}) -> $OUT_ROOT"

FAILED=0
idx=0
while [ "$idx" -lt "${#TASKS[@]}" ]; do
  PIDS=()
  for slot in $(seq 0 $((MAX_WORKERS - 1))); do
    if [ "$idx" -ge "${#TASKS[@]}" ]; then
      break
    fi
    gpu="${GPU_LIST[$slot]}"
    task="${TASKS[$idx]}"
    out_dir="${OUT_ROOT}/${task}"
    mkdir -p "$out_dir"
    echo "[GPU ${gpu}] Starting task=${task} -> ${out_dir}"
    CUDA_VISIBLE_DEVICES="${gpu}" python3 scripts/run_dual_pathway_spatial.py \
      --data-jsonl "$DATA_JSONL" \
      --video-root "$VIDEO_ROOT" \
      --model "$MODEL" \
      --question-type "$task" \
      --group-column scene_name \
      --layers $LAYERS \
      --strengths $STRENGTHS \
      --num-frames "$NUM_FRAMES" \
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

echo "Completed all jobs (failed=${FAILED}). Results saved under ${OUT_ROOT}"
exit "$FAILED"
