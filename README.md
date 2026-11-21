# steering_agent: 50-shot VSI AutoSteer

Prototype for Qwen3-VL-4B-Instruct. Samples exactly 50 rows from a supplied task JSONL as a steering-construction set, trains a small Top-K SAE on mean-pooled visual-block activations, searches feature directions and strengths on those 50 rows, then evaluates once on the remaining rows.

**Protocol warning:** because calibration rows are sampled from the supplied benchmark test split, this is a test-adapted protocol, not an untouched official benchmark score. Do not inspect held-out labels during feature selection or tuning. The initial script uses a deterministic row-level split; scene-disjoint splitting should be added before publication to prevent video leakage.

JSONL fields: `id`, `video`, `question`, `answer`, optional `question_type`. Video paths may be absolute or relative to `--video-root`.

Install: `pip install -r requirements.txt decord`

Run: `python scripts/run_vsi.py --data-jsonl /path/to/object_counting.jsonl --video-root /path/to/videos --out runs/vsi --type object_counting --frames 16`

Outputs: split.json, policy.json, metrics.json, heldout.jsonl, calibration_search.json, sae.pt. This is an exploratory single-layer, single-feature prototype. Verify the Qwen3-VL module path against your installed Transformers version and report baseline, random-action and selected-action comparisons.
