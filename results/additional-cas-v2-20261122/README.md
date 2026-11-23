# CAS v2: four more visual tasks

**0/8 runs enabled steering; 7,018 paired holdout comparisons.**

Qwen3-VL-4B-Instruct, seeds 42 and 43. Each run fits on 50 questions,
validates on 100 questions, and evaluates the full remaining eligible pool.
No difficulty strata. Steering is enabled only with LOO AUC ≥0.55, ≥1 pp
validation gain, and a strictly positive Bonferroni-adjusted lower confidence bound.
Holdout intervals resample source groups; the validation gate retains the original
question-level bootstrap. The two seeds reuse questions.

| Task | Seed | Held out (groups) | Baseline → agent | Agent Δ (95% CI), pp | Diagnostic Δ (95% CI), pp | Validation best Δ (adjusted CI), pp | Enabled |
|---|---:|---:|---:|---:|---:|---:|---|
| SSI-Bench: structure ordering | 42 | 850 (740) | 20.59% → 20.59% | +0.00 [+0.00, +0.00] | +0.12 [+0.00, +0.36] | +0.00 [+0.00, +0.00] | no |
| SSI-Bench: structure ordering | 43 | 850 (737) | 21.65% → 21.65% | +0.00 [+0.00, +0.00] | -0.12 [-0.36, +0.00] | +0.00 [+0.00, +0.00] | no |
| MMVP: fine visual distinctions | 42 | 150 (71) | 78.67% → 78.67% | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | no |
| MMVP: fine visual distinctions | 43 | 150 (71) | 79.33% → 79.33% | +0.00 [+0.00, +0.00] | — | — | no |
| PerceptionBench: explicit multiple choice | 42 | 1159 (945) | 31.49% → 31.49% | +0.00 [+0.00, +0.00] | -0.35 [-0.87, +0.17] | +2.00 [+0.00, +6.00] | no |
| PerceptionBench: explicit multiple choice | 43 | 1159 (946) | 30.80% → 30.80% | +0.00 [+0.00, +0.00] | -0.09 [-0.62, +0.44] | +1.00 [+0.00, +4.00] | no |
| MultihopSpatial: 3-hop option accuracy | 42 | 1350 (1236) | 24.22% → 24.22% | +0.00 [+0.00, +0.00] | +0.15 [-0.15, +0.45] | +0.00 [+0.00, +0.00] | no |
| MultihopSpatial: 3-hop option accuracy | 43 | 1350 (1236) | 24.52% → 24.52% | +0.00 [+0.00, +0.00] | +1.11 [+0.15, +2.08] | +4.00 [+0.00, +10.00] | no |

The diagnostic column compares the best validation candidate even if the agent
falls back. A dash indicates that no probe met the LOO AUC requirement.

- SSI-Bench: all 1,000 structure ordering questions, using the original prompt templates
  and exact permutation accuracy. Output budget is 24 tokens, versus 4 for letter answers.
- MMVP: all 300 questions, with the 150 paired image groups assigned together.
- PerceptionBench: all 1,309 rows with sequential lettered options and matching letter
  labels. This is a subset of the benchmark; it excludes free-text answers.
- MultihopSpatial: all 1,500 three-hop rows, with egocentric and exocentric questions.
  Only the choice prediction is evaluated; this does not score bounding box grounding.
- Source grouping uses MMVP pair IDs, available MultihopSpatial image paths, and
  exact shared image bytes. For the other pools, there are no source scene IDs.

| Auxiliary metric | Seed | Held-out units | Baseline | Agent | Diagnostic |
|---|---:|---:|---:|---:|---:|
| SSI ordering pairwise accuracy | 42 | 850 | 56.82% | 56.82% | 56.96% |
| SSI ordering pairwise accuracy | 43 | 850 | 57.71% | 57.71% | 57.45% |
| MMVP both images correct | 42 | 75 | 57.33% | 57.33% | 57.33% |
| MMVP both images correct | 43 | 75 | 60.00% | 60.00% | — |

On the intersection of the two holdouts, we average each item's deltas across
the two seeds. The 95% source-group intervals are conditional on these two fits:

- SSI-Bench: structure ordering: 730 items, agent +0.00 [+0.00, +0.00] pp, diagnostic +0.00 [-0.20, +0.20] pp.
- MMVP: fine visual distinctions: 72 items, agent +0.00 [+0.00, +0.00] pp, diagnostic +0.00 [+0.00, +0.00] pp.
- PerceptionBench: explicit multiple choice: 1025 items, agent +0.00 [+0.00, +0.00] pp, diagnostic -0.34 [-0.86, +0.15] pp.
- MultihopSpatial: 3-hop option accuracy: 1217 items, agent +0.00 [+0.00, +0.00] pp, diagnostic +0.62 [+0.08, +1.20] pp.
