#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -ne 4 || $(printf '%s\n' "$@" | sort -u | wc -l) -ne 4 ]]; then
  echo "Usage: $0 GPU_FOR_43 GPU_FOR_44 GPU_FOR_45 GPU_FOR_46" >&2
  exit 2
fi
root=/home/jingyue/icml2027
out=results/counting-cas-v2-stability-20261122
mkdir -p "$out"
scratch=$(mktemp -d /tmp/codex-icml2027-cas-stability-run-XXXXXXXX)
touch "$scratch/.active"
trap 'rm -f "$scratch/.active"' EXIT
run_pair() {
  local seed=$1 gpu=$2 dataset log rc
  for dataset in vsi cv; do
    log="$out/seed-$seed/$dataset"
    mkdir -p "$log"
    if [[ -s "$log/metrics.json" ]] && [[ $(cat "$log/exit_status" 2>/dev/null) == 0 ]]; then
      continue
    fi
    rc=0
    CUDA_VISIBLE_DEVICES="$gpu" CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
      OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false TMPDIR="$scratch" \
      "$root/.venv-vsibench/bin/python" -u scripts/run_counting_cas_v2.py \
      --dataset "$dataset" --data-root "$root/datasets" \
      --model "$root/projects/image-token-selector/models/Qwen3-VL-4B-Instruct" \
      --out "$log" --seed "$seed" > "$log/run.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "$log/exit_status"
    if [[ $rc != 0 ]]; then return "$rc"; fi
  done
}
pids=()
for seed in 43 44 45 46; do
  run_pair "$seed" "$1" &
  pids+=("$!")
  shift
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=$?; done
exit "$rc"
