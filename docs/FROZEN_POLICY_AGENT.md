# Stable Task-Level Frozen Steering Agent

## Scope of this milestone

This milestone builds one fixed Steering Policy per task. Construction and selection happen offline; inference does not inspect each input to choose a method, layer, strength, or gate decision.

Explicitly out of scope:

- Dynamic Steering Controller or per-example benefit prediction.
- Runtime method switching, token-adaptive strengths, or conditional gates.
- SAE training, SAE checkpoints, or SAELens dependency.
- Automatic decoding of every benchmark's image/video format.

The runtime policy uses an always-on additive intervention when validation passes. If no candidate passes the validation acceptance rule, the saved policy is disabled and deployment falls back to the baseline.

## Experiment protocol

The repository's established 150-example experiment is preserved:

| Split | Count | Purpose |
|---|---:|---|
| Direction fit | 40 | Construct candidate CAA directions |
| Search validation | 10 | Select one layer and strength |
| Calibration total | 50 | Refit the selected direction after selection |
| Held-out | 100 | Final paired report only |

The 10 search-validation examples are part of the 50-example calibration pool. They are not part of the 100 held-out examples. When available, set a group field such as scene/video ID so complete source groups stay in one split. The splitter stops if it cannot form exact group-disjoint sizes.

If calibration examples are taken from an official benchmark test partition, the experiment is test-adapted. The held-out subset is internally untouched, but it must not be described as the benchmark's untouched official test score.

## Components

### 1. Task and dataset adapter

DatasetSchema explicitly maps input, target, ID and optional group columns. load_records supports JSONL, JSON and CSV, preserves multimodal references, normalizes the record fields, and rejects duplicate IDs or missing targets.

The loader does not guess image/video decoding. A task-specific batch builder must use the correct processor, video sampling, image loading and chat template.

### 2. Activation collection

collect_activations accepts exact module paths and a task-supplied batch_builder. It captures the first forward's last-token or mean-pooled activation and returns CPU tensors keyed by module path. It restores the model's original train/eval mode and always removes hooks.

For VSI-Bench video counting, scripts/run_frozen_vsi.py reuses the repository's Qwen3-VL processor, video sampler and teacher-forced contrastive state capture.

### 3. Direction construction

The first frozen-policy builder uses CAA:

`v_l = mean_i(h^+_{i,l} - h^-_{i,l})`

The fit split alone constructs candidate directions. The builder also performs seeded 80% resampling and reports pairwise cosine similarity across directions. This is a diagnostic, not a guarantee of task generalization.

The lower-level library also exposes a binary-label Ridge direction builder. ActAdd remains available as a comparator for explicitly paired positional activations; it is not silently treated as the default population estimator.

### 4. Parameter search and acceptance

The builder searches a user-specified layer/strength grid using paired per-example validation scores. For each candidate it records the mean gain and a Bonferroni-adjusted paired-bootstrap confidence interval.

A policy is enabled only when:

- its mean validation gain reaches the configured minimum; and
- the adjusted confidence-interval lower bound is strictly positive.

Otherwise the frozen artifact is marked disabled and the runtime uses baseline. The selected direction is refit on all 50 calibration examples only after the layer and strength have been selected on the 10 search-validation examples.

### 5. Frozen artifact and runtime

A policy directory contains:

- policy.json: task/model provenance, target module, layer, strength, validation evidence and runtime settings;
- direction.pt: final CAA direction, protected by a SHA-256 checksum;
- search.json: candidate scores and selection decision;
- direction_diagnostics.json: resampling stability diagnostics.

FrozenSteeringPolicy.validate_model rejects model-ID and known revision mismatches. frozen_steering_session applies the fixed policy through the existing Hugging Face hook adapter. Its gate is always-on; there is no per-example controller.

### 6. Held-out validation

validate_frozen_policy and paired_score_report report paired gains and confidence intervals without modifying the policy. Held-out results must not be used to reselect a layer, strength, direction or enable/disable threshold.

## Quick start

Create the standard split from a JSONL/JSON/CSV task file:

```bash
python -m steering_toolbox dataset split --path /path/to/task.jsonl --out runs/task-split --input-field question --target-field answer --id-field id --total-samples 150 --calibration-size 50 --search-validation-size 10 --seed 42
```

For source-group-disjoint splitting, add --group-field scene_name (or the appropriate video/image group key). The splitter writes fit.jsonl, search_validation.jsonl, heldout.jsonl and split.json.

Run the concrete Qwen3-VL-4B VSI object-counting implementation:

```bash
python scripts/run_frozen_vsi.py --data-jsonl /path/to/VSI-Bench/test.jsonl --video-root /path/to/VSI-Bench/videos --model Qwen/Qwen3-VL-4B-Instruct --out results/frozen-vsi-caa --question-type object_counting --total-samples 150 --calibration-size 50 --search-validation-size 10 --layers 8 16 24 30 --strengths 0.05 0.1 0.2 0.4
```

The run writes a frozen policy, per-candidate validation results, split manifest, paired held-out predictions and metrics. It requires the same Transformers/Qwen3-VL and Decord dependencies as the existing VSI runner.

## Generic library flow

For another LLM/VLM task, supply a schema and processor-specific batch builder:

```python
from steering_toolbox import (
    DatasetSchema, load_records, split_experiment_records,
    HuggingFaceHookAdapter, collect_activations,
)

records = load_records(
    "task.jsonl",
    schema=DatasetSchema(
        input_field="question",
        target_field="answer",
        id_field="id",
        group_field="scene_id",
    ),
)
splits = split_experiment_records(
    records, total_samples=150, calibration_size=50,
    search_validation_size=10, seed=42, group_field="scene_id",
)
adapter = HuggingFaceHookAdapter(model)
fit_states = collect_activations(
    model, adapter, splits.fit, "model.language_model.layers.24",
    batch_builder=task_specific_processor_collator,
)
```

For contrastive CAA, collect positive and negative teacher-forced activations with the same prompt and processor settings. Pass per-layer fit pairs and calibration pairs to FrozenPolicyBuilder.build_caa, along with baseline validation scores and an evaluator that returns one metric value per validation record. The evaluator is responsible for task-specific generation and scoring.

After saving/loading the policy:

```python
from steering_toolbox import FrozenSteeringPolicy, frozen_steering_session

policy = FrozenSteeringPolicy.load("runs/task/frozen_policy/policy")
policy.validate_model(model_id="your-exact-model-id")
adapter = HuggingFaceHookAdapter(model)
with frozen_steering_session(adapter, policy, request_id="example-001"):
    output = model.generate(**inputs, max_new_tokens=64, do_sample=False)
```

When the saved policy is disabled, the runtime context is a no-op and generation runs without steering.

## Known limitations

- The generic loader supports JSONL/JSON/CSV, not Parquet or arbitrary Hugging Face datasets. Add an explicit adapter for those formats.
- Image/video decoding and task metrics are intentionally task-specific.
- The first end-to-end script targets VSI-Bench numeric object counting.
- The generic builder currently automates CAA policy construction. Ridge direction fitting is available as a primitive; a common multi-method search campaign is a later step.
- The native Hugging Face runtime still has the documented eager-hook, explicit-module-path and single-session limitations.
