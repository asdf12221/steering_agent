#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
scratch=${1:?Pass the task-specific scratch directory}
endpoint=${2:?Pass the resident planner socket}
out=${3:-results/qwen35-memory-qwen3vl4b-20261123}
py=${STEERING_PYTHON:-/home/jingyue/icml2027/.venv-vsibench/bin/python}
gpu_a=${STEERING_TARGET_GPU_A:-3}
gpu_b=${STEERING_TARGET_GPU_B:-4}
mkdir -p "$out"
exec 8>"$scratch/campaign.lock"
flock -n 8
export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR="$scratch"
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 TOKENIZERS_PARALLELISM=false
touch "$scratch/.active"
trap 'unlink "$scratch/.active"' EXIT
worker() {
  local gpu=$1 task rc failed=0
  shift
  for task in "$@"; do
    mkdir -p "$out/$task"
    printf '%s\n' "$gpu" > "$out/$task/gpu"
    printf 'Starting %s on GPU %s (resident planner)\n' "$task" "$gpu"
    rc=0
    CUDA_VISIBLE_DEVICES="$gpu" "$py" -u scripts/run_qwen35_memory_multiround.py \
      --dataset "$task" --out "$out/$task" --planner-socket "$endpoint" >> "$out/$task/run.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "$out/$task/exit_status"
    printf 'Finished %s, exit %s\n' "$task" "$rc"
    ((rc == 0)) || failed=1
    flock "$scratch/report.lock" python3 scripts/report_qwen35_react_multitask.py "$out" >/dev/null
  done
  return "$failed"
}
stage() {
  local label=$1 left=$2 right=$3 a b rc=0
  local -a tasks_a tasks_b
  read -r -a tasks_a <<< "$left"
  read -r -a tasks_b <<< "$right"
  printf 'Stage: %s\n' "$label"
  worker "$gpu_a" "${tasks_a[@]}" & a=$!
  worker "$gpu_b" "${tasks_b[@]}" & b=$!
  wait "$a" || rc=1
  wait "$b" || rc=1
  return "$rc"
}
stage basic "cv depth" "mmvp distance"
stage intermediate "vsi ssi" "3dsr perception"
stage advanced "spacecast flow" "mmsi multihop"
