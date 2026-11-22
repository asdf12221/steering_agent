#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if (($# != 3)); then
  echo "Usage: $0 GPU_ID GPU_ID GPU_ID" >&2
  exit 2
fi
[[ "$1" != "$2" && "$1" != "$3" && "$2" != "$3" ]]
out="$PWD/results/frozen-toolbox-multitask-20261122"
python=/home/jingyue/icml2027/.venv-vsibench/bin/python
expected=e9c455df2627343f5578a85b2307c7a513025bbe
repo=third_party/steering_agent-e9c455d
[[ $(git -C "$repo" rev-parse HEAD) == "$expected" ]]
[[ -z $(git -C "$repo" status --porcelain) ]]
exec 8>"$out/launch.lock"
flock -n 8
scratch=$(mktemp -d /tmp/codex-icml2027-frozen-gpu-XXXXXXXX)
touch "$scratch/.active"
trap 'unlink "$scratch/.active"; rmdir "$scratch" 2>/dev/null || true' EXIT
export TMPDIR="$scratch" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 TOKENIZERS_PARALLELISM=false
printf '%s\n' "$$" > "$out/launch.pid"
run_group() {
  local gpu=$1 task dir rc failed=0
  shift
  export CUDA_VISIBLE_DEVICES="$gpu"
  "$python" -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"'
  for task in "$@"; do
    dir="$out/seed-42/$task"
    mkdir -p "$dir"
    [[ ! -s "$dir/metrics.json" ]] || continue
    # A prepare-only invocation predating the one-line policy path fix may
    # have left a different runner digest; keep its manifest for audit.
    if [[ -s "$dir/protocol.json" && ! -e "$dir/run.log" ]]; then
      cp -n "$dir/protocol.json" "$dir/preflight_protocol.json" || true
      unlink "$dir/protocol.json"
    fi
    printf '%s\n' "$gpu" > "$dir/gpu"
    printf 'GPU %s starting %s\n' "$gpu" "$task"
    rc=0
    "$python" -u scripts/run_frozen_multitask.py --dataset "$task" --threads 3 --out "$dir" >> "$dir/run.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "$dir/exit_status"
    printf 'GPU %s finished %s (exit %s)\n' "$gpu" "$task" "$rc"
    ((rc == 0)) || failed=1
  done
  return "$failed"
}
run_group "$1" 3dsr vsi distance mmvp & a=$!
run_group "$2" spacecast cv depth multihop & b=$!
run_group "$3" mmsi flow ssi perception & c=$!
rc=0
for pid in "$a" "$b" "$c"; do wait "$pid" || rc=1; done
exit "$rc"
