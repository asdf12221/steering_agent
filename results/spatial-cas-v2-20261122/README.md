# CAS v2 on two spatial reasoning tasks

Qwen3-VL-4B-Instruct; seeds 42 and 43; each dataset per seed uses 50 questions to fit,
100 to select a policy, and evaluates the remaining pool. 3DSRBench uses original,
unflipped items; SpaceCast-Bench uses single-answer L2/L3 items. Original choice order
was preserved. This is a paired, test-adapted comparison using option accuracy.
The v2 validation gate uses accuracy in place of numeric MRA; all other thresholds
are unchanged. Confidence intervals in this report resample source images/scenes.

| Dataset | Seed | Held out | Baseline → agent | Δ (95% CI), pp | Diagnostic candidate Δ, pp | Enabled |
|---|---:|---:|---:|---:|---:|---|
| 3DSRBench | 42 | 2475 | 58.83% → 58.83% | +0.00 [+0.00, +0.00] | +0.08 | no |
| 3DSRBench | 43 | 2475 | 58.87% → 58.87% | +0.00 [+0.00, +0.00] | +0.00 | no |
| SpaceCast-Bench | 42 | 2344 | 24.74% → 24.74% | +0.00 [+0.00, +0.00] | +0.00 | no |
| SpaceCast-Bench | 43 | 2344 | 24.40% → 24.40% | +0.00 [+0.00, +0.00] | +0.00 | no |

Diagnostic candidate results are reported even when the agent falls back to baseline.

The two splits reuse questions. The common holdout is the intersection of the two held-out sets;
its interval is conditional on these seeds, not an estimate across unseen splits.

- 3DSRBench: 2329 common questions across 1621 source groups; mean accuracy change +0.00 pp (95% CI +0.00 to +0.00 pp).
- SpaceCast-Bench: 2211 common questions across 63 source groups; mean accuracy change +0.00 pp (95% CI +0.00 to +0.00 pp).
