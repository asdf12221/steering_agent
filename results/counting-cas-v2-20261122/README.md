# CAS v2 full GPU evaluation

Remote branch: `feat/outcome-conditioned-cas-v2`, commit `6274cdc721830b7a9ec2cb4f4500bb8e0c4300ed`. Qwen3-VL-4B-Instruct, default v2 settings, 50 fit and 100 validation questions per dataset. All remaining rows were evaluated using the same question IDs as v1.

| Dataset | Held-out | Exact match (baseline → agent) | MRA (baseline → agent) | Diagnostic candidate MRA Δ | Deployed |
|---|---:|---:|---:|---:|---|
| VSI-Bench | 415 | 22.41% → 29.16% | 30.24% → 37.16% | +6.92 pp | yes |
| CV-Bench | 638 | 70.06% → 70.06% | 75.25% → 75.25% | -0.50 pp | no |

The diagnostic candidate is the best validation candidate evaluated on holdout even if deployment was rejected. It is not the deployed agent.

- VSI-Bench: best validation candidate used layer 24, strength 0.1, and gate quantile 0.75. Validation MRA gain +7.10 pp (adjusted interval +2.00 to +14.10 pp). passed multiplicity-adjusted validation gate.
- CV-Bench: best validation candidate used layer 24, strength 0.1, and gate quantile 0.75. Validation MRA gain +0.70 pp (adjusted interval -6.24 to +8.05 pp). insufficient validation evidence; deployment policy falls back to baseline.

[VSI-Bench predictions](vsi/heldout.jsonl) · [CV-Bench predictions](cv/heldout.jsonl) · [Machine-readable summary](summary.json)
