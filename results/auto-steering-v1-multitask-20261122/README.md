# Auto Steering Agent v1 — 12-task evaluation · November 22, 2026

Evaluated [upstream commit `8b92cb2`](https://github.com/asdf12221/steering_agent/commit/8b92cb2de81afaab06c364d7e206933305777c27)
from `feat/auto-steering-agent-v1` using Qwen3-VL-4B-Instruct and the same
data, prompts, and ordered seed-42 split IDs as the
[previous frozen CAA campaign](../frozen-toolbox-multitask-20261122/).
FlowBench's official test groups stayed held out. The agent evaluated CAA
and Ridge Probe across four layers and four strengths per task.

All 12 GPU jobs completed. None of the 384 candidates passed the selection
gate, so the deployed result fell back to the unsteered baseline on every
task. All 11,014 final predictions matched the prior baseline, with a
change of 0.00 percentage points on every task. Counting uses MRA in the
main table; exact-match accuracy is recorded in each task's
`agent/comparison.json`. A policy artifact may describe a rejected
candidate; its presence does not mean it was deployed.

- [Final results](final_results.md)
- [Audit output](audit.txt)
- [Original reproduction scripts](reproduction/)

Each task directory contains split manifests, per-example predictions,
metrics, candidate search records, and policy artifacts. From the repository
root, run the following to audit the results against the prior campaign and
regenerate the table. The prior seed-42 reports are included in this branch.

```sh
python3 results/auto-steering-v1-multitask-20261122/audit.py
python3 results/auto-steering-v1-multitask-20261122/status.py
```

For a fresh GPU run, copy the original files under `reproduction/` into the
workspace's `scripts/` directory, alongside the original
[`run_frozen_multitask.py`](../frozen-toolbox-multitask-20261122/reproduction/run_frozen_multitask.py)
from the previous campaign. Provide the pinned source trees at
`third_party/steering_agent-8b92cb2/` and
`third_party/steering_agent-e9c455d/` (commits
`8b92cb2de81afaab06c364d7e206933305777c27` and
`e9c455df2627343f5578a85b2307c7a513025bbe`), the model, the benchmark
data, and a CUDA-enabled Python environment. The original launcher uses
machine-specific Python and GPU settings. For a fresh output directory,
invoke the runner directly with `--dataset`, `--data-root`, `--model`,
and `--out`. Dataset layout is defined by the underlying task adapters.
The runner's bytes are preserved so its SHA-256 matches the recorded results.
