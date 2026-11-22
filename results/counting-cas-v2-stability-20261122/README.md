# CAS v2 stability across calibration splits

Seeds 43–46 were fixed before scoring. Each uses 50 fitting and 100 validation questions,
with the remaining questions held out by source group. Seed 42 is the prior result.
All CAS settings match the reference. Deltas are percentage points.

| Dataset | Seed | Held out | Gate | Validation candidate Δ MRA | Held-out agent Δ exact | Held-out agent Δ MRA | Held-out diagnostic candidate Δ MRA |
|---|---:|---:|---|---:|---:|---:|---:|
| vsi | 42 | 415 | on | +7.10 | +6.75 | +6.92 | +6.92 |
| vsi | 43 | 415 | on | +12.30 | +7.71 | +8.27 | +8.27 |
| vsi | 44 | 415 | off | — | +0.00 | +0.00 | +0.00 |
| vsi | 45 | 415 | on | +10.50 | +7.95 | +8.87 | +8.87 |
| vsi | 46 | 415 | on | +7.70 | +4.82 | +4.96 | +4.96 |
| cv | 42 | 638 | off | +0.70 | +0.00 | +0.00 | -0.50 |
| cv | 43 | 638 | off | +1.70 | +0.00 | +0.00 | -0.56 |
| cv | 44 | 638 | off | +0.00 | +0.00 | +0.00 | +0.09 |
| cv | 45 | 638 | off | +3.50 | +0.00 | +0.00 | -0.24 |
| cv | 46 | 638 | off | +1.00 | +0.00 | +0.00 | -0.56 |

The holdout sets overlap. Seed-level counts describe reproducibility;
they are not independent replications on different data.

- vsi: gate enabled 3/4; positive deployed MRA 3/4; mean held-out MRA change +5.52 pp.
  Common holdout: 146 questions in 58 source groups, mean change +4.69 pp (95% source-group bootstrap interval +2.35 to +7.43 pp, conditional on these four seeds).
- cv: gate enabled 0/4; positive deployed MRA 0/4; mean held-out MRA change +0.00 pp.
  Common holdout: 341 questions in 341 source groups, mean change +0.00 pp (95% source-group bootstrap interval +0.00 to +0.00 pp, conditional on these four seeds).
