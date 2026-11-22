#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out="$PWD/results/auto-steering-v1-multitask-20261122"
mkdir -p "$out"
exec 8>"$out/launch.lock"
flock -n 8
scratch=$(mktemp -d /tmp/codex-icml2027-auto-steering-gpu-XXXXXXXX)
touch "$scratch/.active"
trap 'unlink "$scratch/.active"; rmdir "$scratch/torchinductor_$USER" "$scratch" 2>/dev/null || true' EXIT
export TMPDIR="$scratch" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 TOKENIZERS_PARALLELISM=false
python=/home/jingyue/icml2027/.venv-vsibench/bin/python
printf '%s\n' "$$" > "$out/launch.pid"
run_group() {
  local gpu=$1 task dir rc failed=0
  shift
  export CUDA_VISIBLE_DEVICES="$gpu"
  for task in "$@"; do
    dir="$out/$task"
    mkdir -p "$dir"
    [[ ! -s "$dir/agent/comparison.json" ]] || continue
    printf '%s\n' "$gpu" > "$dir/gpu"
    attempt="$dir/agent"
    if [[ -d "$attempt" ]] && [[ -n $(ls -A "$attempt") ]]; then
      mv "$attempt" "$dir/interrupted-$(date +%Y%m%d-%H%M%S)"
    fi
    printf 'GPU %s starting %s\n' "$gpu" "$task"
    rc=0
    "$python" -u scripts/run_auto_steering_multitask.py --dataset "$task" --out "$attempt" >> "$dir/run.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "$dir/exit_status"
    printf 'GPU %s finished %s (exit %s)\n' "$gpu" "$task" "$rc"
    ((rc == 0)) || failed=1
  done
  return "$failed"
}
run_group 0 ssi & a=$!
run_group 1 vsi depth & b=$!
run_group 2 spacecast mmvp & c=$!
run_group 3 3dsr cv & d=$!
run_group 4 mmsi perception & e=$!
run_group 5 multihop distance flow & f=$!
rc=0
for pid in "$a" "$b" "$c" "$d" "$e" "$f"; do wait "$pid" || rc=1; done
exit "$rc"
