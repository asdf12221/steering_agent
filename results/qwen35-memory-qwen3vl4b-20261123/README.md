# Qwen3.5 ReAct with isolated task memory · November 23, 2026

All 12 GPU evaluations completed on the previous campaign's ordered seed-42 splits.
Compared with a freshly generated Qwen3-VL-4B-Instruct baseline, four tasks
improved, seven tied, and one declined. All 11,014 baseline predictions match
the [previous frozen CAA campaign](../frozen-toolbox-multitask-20261122/).
The planner evaluated 128 candidates and enabled steering on five tasks.

| Task | Change on final test (percentage points) |
|---|---:|
| Perception | +0.45 |
| VSI (MRA) | +0.36 |
| SpaceCast | +0.31 |
| CV-Bench (MRA) | +0.26 |
| Flow | −0.69 |

Qwen3.5-9B stays loaded as a planner on its own GPU. Qwen3-VL-4B-Instruct
fits and applies directions and generates the task predictions. The planner
receives only the active task's fit diagnostics and selection feedback.
It proposes layers for two sweeps and may add a third. Each sweep tests four
strengths. A policy is enabled only when its selection metric improves.
Independent validation and final test take place after policy freeze.

- [Complete results](final_results.md)
- [Audit output](audit.txt)
- [Reproduction scripts and setup](reproduction/README.md)

Each task directory includes its split manifest, selection results, isolated
memory, planner trace, frozen policy, and per-example validation and test
predictions. The policy archive is a runtime steering adapter. For tasks that
fell back to the baseline, available direction tensors are fit artifacts.
