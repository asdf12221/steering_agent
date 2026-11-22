# Frozen CAA multitask evaluation · November 22, 2026

Qwen3-VL-4B-Instruct was evaluated on the same 12 task pools as the earlier CAS v3 campaign, using upstream steering-toolbox commit `e9c455df2627343f5578a85b2307c7a513025bbe`. The seed-42 protocol used disjoint source groups: 50 direction-fit examples, 50 for layer and strength selection, 100 for independent validation, and the remainder for final testing. FlowBench official test groups were reserved for final testing. The independent validation split did not alter the policy.

All 12 GPU jobs exited successfully. No steering candidate cleared the selection threshold, so all 11,014 final predictions were identical to the unsteered baseline. Counting is reported by MRA in the tables; `test_metrics.json` also records exact-match accuracy.

- [Final test results](final_results.md)
- [CAS v3 comparison on the intersection of held-out IDs](compare_v3.md)
- [Per-task manifests, predictions, metrics, and policy artifacts](seed-42/)
- [Original runner and launcher](reproduction/)

The shared-holdout comparison matches scored examples, not tuning splits. On the 290 shared VSI counting questions, CAS v3 scored 36.34% MRA and the frozen-policy fallback scored 29.10%. Exact-match accuracy was 84/290 for CAS v3 and 63/290 for the fallback. The other 11 tasks tied on their shared held-out subsets.

Run `python3 results/frozen-toolbox-multitask-20261122/status.py` from the repository root to regenerate the final test table. The comparison script additionally expects the original `results/cas-v3-20261122/seed-42/` predictions. The archived runner and launcher preserve the exact local source; to rerun, place them under the workspace's `scripts/` and provide the pinned source checkout under `third_party/steering_agent-e9c455d/`, the benchmark data, the model, and the local Python environment at the paths specified in those scripts. Use a separate output directory for fresh runs.

The two artifact files under a disabled policy (when present) describe the best candidate from selection; they are not evidence that it was applied during final testing.
