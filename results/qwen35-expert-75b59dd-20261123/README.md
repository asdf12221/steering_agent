# Adaptation Expert · 12-task rerun

Pinned upstream main: `75b59dd06d15841d48ba289d8d6046635fa742a0` (Adaptation Expert).
The new agent's registry, validator, model inspector, direction estimators,
parameter search and policy freeze run against the same seed-42 four-way splits
as the previous campaign.

Qwen3.5-9B stays resident on GPU 5. Its tool calls are selected from a bounded
menu; each task has an isolated journal and only that task's fit and selection
observations go to the planner. Independent validation and final test take
place after policy freeze. Qwen3-VL-4B-Instruct performs all task inference.

The planner chooses a pair of candidate decoder layers. The search compares
mean and normalized contrastive directions at four strengths; when the upstream
analysis allows it, the planner can also request a weighted sum at the same
layer. Jobs run in basic, intermediate and advanced groups.

See [final results](final_results.md), [comparison and audit](comparison.md),
and each task's `react_trajectory.jsonl` and `frozen_policy.json`.

This run stopped after SSI finished (8 of 12 tasks complete). SpaceCast, MMSI, Flow and Multihop were not started.
