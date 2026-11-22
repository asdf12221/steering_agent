# CAS v3 replication of the v2 campaigns

All 30 runs completed, with 26,387 paired holdout comparisons. VSI-Bench counting
was the only task with deployed gains (4/5 seeds; mean +4.67 MRA points including
the fallback seed, versus +5.80 for v2). The other 25 runs fell back to baseline.
See the [per-run comparison](comparison.md).

Remote branch: `feat/intervention-benefit-cas-v3`. See `source_commit.txt` for the exact commit.
For reproduction, supply a clean checkout pinned to this revision.

30 runs on 12 task pools: VSI-Bench and CV-Bench counting, seeds 42–46; all other
tasks, seeds 42–43. The model, 50/100 calibration sizes, full eligible holdouts
and task adapters match the v2 evaluations. V3 uses its native intervention
benefit objective, default candidate grid and deployment gate.

Run `python3 results/cas-v3-20261122/compare.py` from the project root for
current status and completed paired improvements in percentage points relative
to each method's baseline (MRA for counting and exact accuracy for other tasks).
The script checks exact v2/v3 split equality and held-out IDs before comparing.
Individual predictions and policy decisions are in `seed-*/<task>/`.

To resume failed or incomplete jobs after the active launch exits, run
`bash results/cas-v3-20261122/launch_replication.sh /path/to/pinned-checkout GPU_ID ...`
with the IDs of free GPUs. Completed jobs are skipped.
