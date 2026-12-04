# Residual Steering Agent v1 — single-GPU code pilot

Target: Llama-3.2-3B-Instruct. Agent: Qwen3-VL-8B-Instruct (local checkpoint).
Seed 42; 40 calibration examples; 359 held-out examples.
All model computations used one RTX 4090 in BF16.

| Mode | Held-out accuracy | Gain vs off | Accepted prototypes | Intervention rate |
|---|---:|---:|---:|---:|
| Off | 60.45% | — | — | — |
| raw_only | 60.17% | -0.28 pp | 1 | 11.42% |
| open_loop | 60.45% | +0.00 pp | 1 | 8.64% |
| closed_loop | 58.50% | -1.95 pp | 1 | 11.14% |

Agent calls: 4; generated tokens: 6297; peak PyTorch reserved GPU memory: 17558 MiB.

The target and agent alternate on the same GPU. The adapter connects to the historical code split and uses its exact prompt formatting and bare option-letter tokens.

This is one task and one seed. The implemented candidate and gate selection reuse the calibration set. Open loop makes one proposal; closed loop can make three. The comparison does not isolate feedback from the number of proposals, and no paired confidence interval is reported.

The matching dataset, adapted source, and weights are kept locally.
