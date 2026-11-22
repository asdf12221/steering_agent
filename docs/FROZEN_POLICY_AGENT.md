# Stable Task-Level Frozen Steering Agent

## Scope

This milestone implements a stable, task-level Frozen Steering Policy. Construction and parameter selection happen offline; inference applies one fixed policy to every input.

Explicitly out of scope:

- Dynamic Steering Controller or per-example benefit prediction.
- Runtime method switching, token-adaptive strengths or conditional gates.
- SAE training, SAE checkpoints or SAELens dependency.
- Automatic decoding of every benchmark's image/video format.

## Four-way data protocol

The entire input file is split into four disjoint subsets. The defaults are:

| Split | Count | Purpose |
|---|---:|---|
| Direction construction | 50 | Build CAA directions from contrastive activations |
| Parameter selection | 50 | Choose one layer and strength using paired scores |
| Independent validation | 100 | Evaluate the frozen policy once; never tune from these results |
| Final test | All remaining rows | Final paired report only |

The 50 direction-fit examples alone construct the CAA vectors. The separate 50 parameter-selection examples choose only the layer and strength. They are not used to refit or otherwise change the direction.

The selected policy is saved before independent validation. The 100 validation examples are used only for a paired baseline/steered report and a predeclared acceptance report. They cannot change the vector, layer, strength or threshold. The remaining examples are reserved for final test and are not read for any policy decision.

The splitter assigns every input row exactly once. If a source-group field such as scene/video ID is supplied, complete groups remain within a single split. Exact-size group splitting fails closed if it cannot create the requested 50/50/100 sizes; unassigned groups become final test.

**Benchmark integrity warning:** if the input file is the official VSI-Bench test partition, the first 200 examples are being used for construction, parameter selection and independent validation. The remaining rows are internally held out from this workflow, but they are not an untouched official benchmark test score. For an untouched official score, use a separate training/validation partition for development and reserve the official test partition in full.

## Components

### 1. Task and dataset adapter

DatasetSchema explicitly maps input, target, ID and optional group columns. load_records supports JSONL, JSON and CSV, preserves multimodal references, normalizes record fields, and rejects duplicate IDs or missing targets.

split_experiment_records defaults to 50 fit / 50 parameter-selection / 100 independent-validation / remaining-test. It records every ID, source count, split size and pairwise group overlap in split.json.

### 2. Activation collection and CAA direction

For VSI-Bench object counting, scripts/run_frozen_vsi.py reuses the repository's Qwen3-VL processor, video sampler and teacher-forced contrastive state capture.

For each direction-fit row, the runner creates a positive answer and a deterministic wrong numeric foil, then captures activations at the configured decoder layers. The CAA vector is:

    v_l = mean_i(h+_{i,l} - h-_{i,l})

The builder also performs seeded 80% resampling and reports pairwise cosine similarity across directions. This is a stability diagnostic, not a guarantee of task generalization.

### 3. Parameter selection

The builder searches the configured layer/strength grid using only the separate 50-example parameter-selection split. Each candidate is evaluated against baseline on the same rows. The search records paired mean gain and a Bonferroni-adjusted paired-bootstrap confidence interval.

A candidate is selected for deployment only when its mean gain reaches the configured minimum and the adjusted confidence-interval lower bound is strictly positive. If no candidate passes, the frozen artifact is disabled and runtime falls back to baseline.

The final direction remains the vector computed from the 50 direction-fit examples. Parameter-selection examples never enter direction construction.

### 4. Frozen artifact and runtime

The policy directory contains:

- policy/policy.json: task/model provenance, selected target/layer/strength, parameter-selection evidence and runtime settings;
- policy/direction.pt: CAA direction built from the 50 fit examples, protected by SHA-256;
- search.json: candidate scores and parameter-selection decision;
- direction_diagnostics.json: resampling stability diagnostics.

FrozenSteeringPolicy.validate_model rejects model-ID and known revision mismatches. frozen_steering_session applies the fixed policy through the existing Hugging Face hook adapter. Its gate is always-on; there is no per-example controller.

### 5. Independent validation and final test

After saving the policy, the runner evaluates the 100 independent-validation examples with paired baseline and steered generation. validate_frozen_policy reports whether the predeclared paired gain and confidence-bound requirements are met, but it never mutates the policy.

Only after the independent-validation report has been saved does the runner evaluate every remaining row as final test. Final-test metrics are report-only and cannot change the policy.

## Quick start

Create the four-way split from the entire JSONL/JSON/CSV file:

~~~bash
python -m steering_toolbox dataset split \
  --path /path/to/task.jsonl \
  --out runs/task-split \
  --input-field question \
  --target-field answer \
  --id-field id \
  --direction-fit-size 50 \
  --parameter-selection-size 50 \
  --independent-validation-size 100 \
  --seed 42
~~~

For source-group-disjoint splitting, add --group-field scene_name (or the appropriate video/image group key). Exact-size group splitting fails closed if the requested sizes cannot be formed. The remaining complete groups are assigned to final test.

Run the concrete Qwen3-VL-4B VSI object-counting implementation:

~~~bash
python scripts/run_frozen_vsi.py \
  --data-jsonl /path/to/VSI-Bench/test.jsonl \
  --video-root /path/to/VSI-Bench/videos \
  --model Qwen/Qwen3-VL-4B-Instruct \
  --out results/frozen-vsi-caa \
  --question-type object_counting \
  --direction-fit-size 50 \
  --parameter-selection-size 50 \
  --independent-validation-size 100 \
  --layers 8 16 24 30 \
  --strengths 0.05 0.1 0.2 0.4
~~~

The run writes:

- direction_fit.jsonl and direction_fit_baseline.jsonl;
- parameter_selection.jsonl and parameter_selection_baseline.jsonl;
- independent_validation_manifest.jsonl, independent_validation.jsonl and independent_validation_metrics.json;
- final_test_manifest.jsonl, final_test.jsonl and final_test_metrics.json;
- split.json, protocol.json, the frozen policy directory and combined metrics.json.

The run requires the same Transformers/Qwen3-VL and Decord dependencies as the existing VSI runner.

## Generic library flow

For another LLM/VLM task, use DatasetSchema and a task-specific processor/collator. FrozenPolicyBuilder.build_caa accepts per-layer positive/negative fit activations, parameter-selection records, baseline selection scores, and a candidate evaluator. It does not accept independent-validation or final-test rows; those are deliberately evaluated outside the builder after the policy is frozen.

## Known limitations

- The generic loader supports JSONL/JSON/CSV, not Parquet or arbitrary Hugging Face datasets.
- Image/video decoding and task metrics remain task-specific.
- The first end-to-end script targets VSI-Bench numeric object counting.
- The generic builder currently automates CAA policy construction. Ridge direction fitting is available as a primitive; a common multi-method search campaign is a later step.
- The native Hugging Face runtime still has eager-hook, explicit-module-path and single-session limitations.
