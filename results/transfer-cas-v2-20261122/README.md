# CAS v2 on four additional visual reasoning tasks

**0/8 runs enabled steering; 4,466 held-out comparisons completed.**

Qwen3-VL-4B-Instruct; seeds 42 and 43. Each run uses exactly 50 fit and 100
validation questions, with the entire remainder held out and no difficulty strata.
The metric is paired exact option accuracy. The deployed agent falls back to the
baseline unless the candidate passes the original v2 validation gate
(LOO AUC ≥0.55, observed gain ≥1 pp, Bonferroni-adjusted lower CI >0).
Holdout intervals below resample source groups. The validation gate uses the original
question-level bootstrap for comparability. CV-Bench uses source scene/frame IDs
available in the parquet; MMSI has no scene IDs, so its groups only capture sharing
of exact image bytes. The two seeds reuse questions; the two CV-Bench tasks can
also share source scenes, so their results should not be pooled as independent.

| Task | Seed | Holdout (groups) | Baseline → agent | Agent Δ (95% CI), pp | Diagnostic Δ (95% CI), pp | Validation best Δ (adjusted CI), pp | Enabled |
|---|---:|---:|---:|---:|---:|---:|---|
| FlowBench: motion prediction | 42 | 483 (480) | 54.04% → 54.04% | +0.00 [+0.00, +0.00] | -2.48 [-5.19, +0.21] | +2.00 [-7.00, +11.00] | no |
| FlowBench: motion prediction | 43 | 483 (480) | 53.62% → 53.62% | +0.00 [+0.00, +0.00] | -0.21 [-1.03, +0.42] | +2.00 [+0.00, +7.00] | no |
| CV-Bench: relative depth | 42 | 450 (116) | 92.67% → 92.67% | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | — | no |
| CV-Bench: relative depth | 43 | 450 (141) | 95.11% → 95.11% | +0.00 [+0.00, +0.00] | -0.22 [-0.67, +0.00] | +0.00 [+0.00, +0.00] | no |
| CV-Bench: relative distance | 42 | 450 (50) | 86.67% → 86.67% | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +1.00 [+0.00, +5.00] | no |
| CV-Bench: relative distance | 43 | 450 (61) | 87.78% → 87.78% | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | no |
| MMSI-Bench: multiview reasoning | 42 | 850 (649) | 28.12% → 28.12% | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | — | no |
| MMSI-Bench: multiview reasoning | 43 | 850 (638) | 28.24% → 28.24% | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | — | no |

The diagnostic column scores the best validation candidate even when deployment is disabled.

## FlowBench official test and unused training rows

FlowBench receives the motion prompt and the before image only. All 193 official test
questions stay held out; the other 290 held-out questions come from the train parquet.

| Seed | Subset | Held out | Agent Δ (95% CI), pp | Diagnostic Δ (95% CI), pp |
|---:|---|---:|---:|---:|
| 42 | test | 193 | +0.00 [+0.00, +0.00] | -3.63 [-7.81, +0.52] |
| 42 | train | 290 | +0.00 [+0.00, +0.00] | -1.72 [-5.17, +1.72] |
| 43 | test | 193 | +0.00 [+0.00, +0.00] | +0.00 [-1.55, +1.55] |
| 43 | train | 290 | +0.00 [+0.00, +0.00] | -0.34 [-1.03, +0.00] |

## Common holdout across seeds

On the intersection of the two holdouts, average the two agent deltas for each
question before resampling groups. These intervals are conditional on the two fits.

- FlowBench: motion prediction: 392 questions, 389 groups, +0.00 [+0.00, +0.00] pp.
- CV-Bench: relative depth: 332 questions, 93 groups, +0.00 [+0.00, +0.00] pp.
- CV-Bench: relative distance: 333 questions, 37 groups, +0.00 [+0.00, +0.00] pp.
- MMSI-Bench: multiview reasoning: 729 questions, 546 groups, +0.00 [+0.00, +0.00] pp.
