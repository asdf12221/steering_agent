# Dual-pathway spatial steering v2: VSI-Bench object counting

Four Qwen3-VL-4B-Instruct runs, 16 video frames, seeds 42–45. Each run sampled 200 questions from the VSI-Bench test split, divided by scene into 50 fit, 50 selection, and 100 final-validation questions. The selection split further separated 10 null-control questions and 40 candidate-selection questions. These are test-adapted results, not official untouched benchmark scores.

| Seed | Baseline MRA | Agent MRA | Delta | Policy |
| --- | ---: | ---: | ---: | --- |
| 42 | 0.285 | 0.309 | +0.024 | enabled |
| 43 | 0.373 | 0.413 | +0.040 | enabled |
| 44 | 0.250 | 0.260 | +0.010 | enabled |
| 45 | 0.312 | 0.312 | 0.000 | disabled |

The mean MRA delta is +0.0185 and mean exact-match delta is +0.0175. The pooled, scene-clustered bootstrap 95% interval for MRA delta is [0.003350, 0.033589]. Validation data can overlap across seeds and adaptation also uses the benchmark test split; the pooled interval does not establish performance on an independent benchmark.

Attention statistics were captured in all four runs. **Implementation limitation:** the attention recalibration hook acts on `self_attn` output after Qwen3-VL's output projection, so its reshaped feature chunks should not be interpreted as independently manipulated attention heads. In seed 42, visual-only steering had a +0.025 MRA delta versus +0.024 for the selected combined policy. Held-out ablations were only run when a policy was enabled (seeds 42–44).

Each seed directory contains the split, diagnostics, policy, control reports, metrics, per-question predictions, agent trajectory, and exported adapter. Original paths embedded in JSON/log output refer to the machine used for the run; files have been collected here under `seed-42` through `seed-45`. The 42 run was performed separately and included in the four-seed summary. See `multiseed_summary.json` for the full per-seed and pooled reports.
