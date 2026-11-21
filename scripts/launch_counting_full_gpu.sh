#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "$0")/.."
if [[ $# -ne 2 || ! $1 =~ ^[0-9]+$ || ! $2 =~ ^[0-9]+$ || $1 == "$2" ]]; then
  echo "Usage: $0 VSI_GPU CV_GPU (two distinct numeric device IDs)" >&2
  exit 2
fi
root=/home/jingyue/icml2027
out=results/counting-full-gpu-20261122
tmp=$(mktemp -d /tmp/codex-icml2027-cas-gpu-XXXXXXXX)
touch "$tmp/.active"
mkdir "$tmp/logs"
run() {
  local dataset=$1 gpu=$2 status=0
  mkdir -p "$out/$dataset"
  if [[ -f "$out/$dataset/exit_status" ]]; then
    echo "$dataset already has an exit status; inspect before resuming" >&2
    return 2
  fi
  CUDA_VISIBLE_DEVICES="$gpu" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
    PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false TMPDIR="$tmp" \
    "$root/.venv-vsibench/bin/python" -u scripts/run_counting_full.py \
    --dataset "$dataset" --data-root "$root/datasets" \
    --model "$root/projects/image-token-selector/models/Qwen3-VL-4B-Instruct" \
    --out "$out/$dataset" > "$tmp/logs/$dataset.log" 2>&1 || status=$?
  tr '\r' '\n' < "$tmp/logs/$dataset.log" > "$out/$dataset/run.log"
  printf '%s\n' "$status" > "$out/$dataset/exit_status"
  return "$status"
}
printf 'Live logs: %s/logs\n' "$tmp"
export TORCHINDUCTOR_CACHE_DIR="$tmp/torchinductor"
run vsi "$1" &
vsi_pid=$!
run cv "$2" &
cv_pid=$!
status=0
wait "$vsi_pid" || status=$?
wait "$cv_pid" || status=$?
python3 scripts/summarize_counting_full.py "$out"
rm -- "$tmp/.active" "$tmp/logs/vsi.log" "$tmp/logs/cv.log"
rmdir -- "$tmp/logs"
if [[ -d "$TORCHINDUCTOR_CACHE_DIR" ]]; then
  rm -r -- "$TORCHINDUCTOR_CACHE_DIR"
fi
rmdir -- "$tmp"
exit "$status"
