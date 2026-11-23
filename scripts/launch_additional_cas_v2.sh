#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# != 4 || $(printf '%s\n' "$@" | sort -u | wc -l) != 4 ]]; then
  echo "Usage: $0 GPU_SSI GPU_MMVP GPU_PERCEPTION GPU_MULTIHOP" >&2
  exit 2
fi
root=/home/jingyue/icml2027
out=results/additional-cas-v2-20261122
scratch=$(mktemp -d /tmp/codex-icml2027-additional-cas-XXXXXXXX)
touch "$scratch/.active"
trap 'unlink "$scratch/.active"; rmdir "$scratch" 2>/dev/null || true' EXIT
run_one() {
  local ds=$1 seed=$2 gpu=$3 rc=0 d="$out/seed-$2/$1"
  mkdir -p "$d"
  if [[ -s "$d/metrics.json" && $(cat "$d/exit_status" 2>/dev/null) == 0 ]]; then return; fi
  CUDA_VISIBLE_DEVICES="$gpu" CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 \
    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 TOKENIZERS_PARALLELISM=false TMPDIR="$scratch" \
    "$root/.venv-vsibench/bin/python" -u scripts/run_additional_cas_v2.py \
    --dataset "$ds" --seed "$seed" --data-root "$root/datasets" \
    --model "$root/projects/image-token-selector/models/Qwen3-VL-4B-Instruct" \
    --out "$d" >> "$d/run.log" 2>&1 || rc=$?
  printf '%s\n' "$rc" > "$d/exit_status"
  return "$rc"
}
tasks=(ssi mmvp perception multihop)
gpus=("$@")
pids=()
for idx in "${!tasks[@]}"; do
  (rc=0; for seed in 42 43; do run_one "${tasks[idx]}" "$seed" "${gpus[idx]}" || rc=$?; done; exit "$rc") &
  pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=$?; done
exit "$rc"
