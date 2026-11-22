#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
scratch=${1:?Task scratch directory required}
out=results/qwen35-research-57bc275-20261123
endpoint=/tmp/codex-icml2027-planner-lhOZzBhx/planner.sock
mkdir -p "$out"
exec 9>"$out/.campaign.lock"
flock -n 9
export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR="$scratch"
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 TOKENIZERS_PARALLELISM=false
touch "$scratch/.active"
trap 'unlink "$scratch/.active"' EXIT
worker() {
  local gpu=$1 task rc used
  shift
  for task in "$@"; do
    [[ ! -f "$out/$task/test_metrics.json" ]] || continue
    while true; do
      used=$(nvidia-smi --id="$gpu" --query-gpu=memory.used --format=csv,noheader,nounits) || used=99999
      if [[ "$used" =~ ^[0-9]+$ && "$used" -lt 100 ]]; then break; fi
      sleep 15
    done
    mkdir -p "$out/$task"
    printf '%s\n' "$gpu" > "$out/$task/gpu"
    printf 'Starting %s on GPU %s at %s\n' "$task" "$gpu" "$(date -Is)"
    rc=0
    CUDA_VISIBLE_DEVICES="$gpu" /home/jingyue/icml2027/.venv-vsibench/bin/python -u scripts/run_qwen35_research_multitask_57bc275.py --task "$task" --out "$out/$task" --socket "$endpoint" >> "$out/$task/run.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "$out/$task/exit_status"
    printf 'Finished %s exit=%s at %s\n' "$task" "$rc" "$(date -Is)"
  done
}
worker 7 mmvp depth 3dsr spacecast & a=$!
worker 4 cv distance perception multihop & b=$!
worker 3 vsi ssi flow mmsi & c=$!
wait "$a"
wait "$b"
wait "$c"
python3 scripts/report_qwen35_research_multitask_57bc275.py "$out" --complete
