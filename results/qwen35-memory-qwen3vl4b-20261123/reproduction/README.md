# Audit and rerun

Run the GPU-free audit from the checkout root. The previous campaign's results
are included in this branch.

```sh
python3 results/qwen35-memory-qwen3vl4b-20261123/reproduction/scripts/audit_qwen35_memory_multiround.py \
  results/qwen35-memory-qwen3vl4b-20261123 --require-complete
```

For a fresh GPU run, use a disposable checkout of this branch. Copy the
original files in `reproduction/scripts/` to the checkout's top-level
`scripts/` (including the original `run_vsi.py` that the bridge imported).
Keep the rest of the branch's task adapters. Extract or check out the pinned
source trees:

| Path relative to checkout | Upstream commit |
|---|---|
| `third_party/steering_agent-07568a8/` | `07568a8753311a0456224ce58c7fbd6803e9b015` |
| `third_party/steering_agent-e9c455d/` | `e9c455df2627343f5578a85b2307c7a513025bbe` |

Provide the Qwen3.5-9B and Qwen3-VL-4B-Instruct weights, the benchmark data,
and a CUDA Python environment with PyTorch, Transformers, Accelerate,
PyArrow, Pillow, and Decord. SSI additionally requires the SSI-Bench prompt
templates referenced in `scripts/run_additional_cas_v2.py`. The original
launcher and task adapters assume the original workspace layout. For another
layout use the runner's `--data-root`, `--backbone`, and `--target` flags
and supply the SSI templates at the adapter's configured path.

Start `scripts/serve_steering_planner.py` on the dedicated planner GPU with
`--socket` and `--model`. Then use `launch_qwen35_memory_multiround.sh`
with a fresh scratch directory, the socket path, and a fresh result
directory; or invoke `run_qwen35_memory_multiround.py` for an individual
task with just its target GPU visible. Do not reuse a published result
directory for a new run. The manifest source hashes identify the exact
runner, supporting planner and memory scripts, and pinned upstream ReAct file.
