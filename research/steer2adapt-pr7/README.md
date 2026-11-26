# PR7 internal steering on nine Steer2Adapt tasks

Qwen3.5-9B proposes task operations. An additional semantic review selects eligible operations. Llama-3.2-3B-Instruct supplies the activations and answers the original multiple-choice prompts. Each of five seeds uses 12 calibration examples per task and 400 Bayesian evaluations. Task-equal accuracy increases from 56.98% to 57.78%. Four of nine tasks improve. Removing the bias task gives a mean change of −0.04 percentage points.

[Paired intervention study](results/audit/README.md) · [Feature and weighting controls](results/audit/identity/README.md) · [Prior contextual experiments](results/contextual/README.md)

![Paired task effects](results/audit/steering-only-effects.png)

## Recompute the reports

From this directory, using Python and NumPy:

```sh
python scripts/report_pr7_steering_only_audit.py results/policies results/audit
python scripts/report_pr7_feature_identity.py results/policies results/audit
```

The reports use the included per-question margins, frozen policies, calibration and test IDs. Task-specific vectors are in the per-seed bases.pt files. GPU replay also requires the local model checkpoints, benchmark datasets and historical evaluator layout specified in scripts/run_llama31_pr7_steer2adapt_replay.py. The experiment used upstream revision c1fca838d0ee0e9dcbe7bc0563e18394d89b0179 in third_party/steering_agent-main-20261125. The earlier contextual results use their own readout and controls.
