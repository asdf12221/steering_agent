#!/usr/bin/env bash
set -euo pipefail
out=$(cd "$(dirname "$0")" && pwd)
root=/home/jingyue/icml2027
repo=$1
shift
test "$(git -C "$repo" rev-parse HEAD)" = "$(cat "$out/source_commit.txt")"
test -z "$(git -C "$repo" status --porcelain)"
exec 8>"$out/replication.lock"
flock -n 8
scratch=$(mktemp -d /tmp/codex-icml2027-cas-v3-workers-XXXXXXXX)
touch "$scratch/.active"
trap 'unlink "$scratch/.active"; rmdir "$scratch" 2>/dev/null || true' EXIT
printf '%s\n' "$$" > "$out/replication.pid"
cd "$repo"
run_one() {
  local seed=$1 tag=$2 script=$3 gpu=$4 rc=0
  local dir="$out/seed-$seed/$tag"
  mkdir -p "$dir"
  if [[ -s "$dir/metrics.json" && $(cat "$dir/exit_status" 2>/dev/null) == 0 ]]; then return; fi
  printf '%s\n' "$gpu" > "$dir/gpu"
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu" HF_HUB_OFFLINE=1 \
    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 TOKENIZERS_PARALLELISM=false TMPDIR="$scratch" \
    "$root/.venv-vsibench/bin/python" -u "scripts/$script" \
    --dataset "$tag" --seed "$seed" --data-root "$root/datasets" \
    --model "$root/projects/image-token-selector/models/Qwen3-VL-4B-Instruct" \
    --out "$dir" >> "$dir/run.log" 2>&1 || rc=$?
  printf '%s\n' "$rc" > "$dir/exit_status"
  return "$rc"
}
# Give the next job to whichever worker has finished.
cursor="$scratch/cursor"
printf '0\n' > "$cursor"
mapfile -t tasks < "$out/runs.tsv"
worker() {
  local gpu=$1 idx seed tag script reference rc=0
  while true; do
    exec 9>"$scratch/queue.lock"
    flock 9
    read -r idx < "$cursor"
    printf '%s\n' "$((idx+1))" > "$cursor"
    flock -u 9
    exec 9>&-
    (( idx < ${#tasks[@]} )) || break
    IFS=$'\t' read -r seed tag script reference <<< "${tasks[idx]}"
    run_one "$seed" "$tag" "$script" "$gpu" || rc=$?
  done
  return "$rc"
}
pids=()
for gpu in "$@"; do worker "$gpu" & pids+=("$!"); done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=$?; done
exit "$rc"
