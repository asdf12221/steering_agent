# Auto Steering Agent v1

## Goal

Give the agent a task dataset and a task adapter. The agent automatically selects supported Steering direction strategies, runs a bounded layer/strength search, freezes the best candidate, independently validates it, and reports final-test performance.

V1 is a deterministic experiment agent. It does not call an external LLM to write code, and it is not a per-token Dynamic Steering Controller. Its decisions are reproducible and recorded in the run artifacts.

## Fixed data protocol

The entire input dataset is assigned exactly once:

| Split | Size | Permitted use |
|---|---:|---|
| Direction fit | 50 | Baseline outputs, positive/negative completion construction, activation capture and direction fitting |
| Parameter selection | 50 | Compare method, layer and strength candidates |
| Independent validation | 100 | Evaluate the frozen candidate and decide whether it is deployable; no tuning |
| Final test | N - 200 | One final paired evaluation after the validation report is written |

The dataset must contain **more than 200 rows**. Exactly 200 rows cannot satisfy 50/50/100 plus a non-empty remainder, so the splitter fails closed. If rows share a video, scene, image, patient, document or other source entity, set --group-field to keep complete groups in one split. Exact whole-group sizes are required; if impossible, the run stops instead of splitting a group.

If the input is an official benchmark test partition, the 200 development examples make the experiment test-adapted. The remainder is internally held out, not an untouched official benchmark score.

## V1 strategy and tool registry

The planner selects only complete, native v1 direction recipes:

- caa: mean positive-minus-negative activation direction.
- ridge-probe: supervised ridge discriminant direction over the same paired states.

The agent also orchestrates these Toolbox tools:

1. task analysis on the fit split and explicit task profile;
2. model module inspection through the TaskAdapter;
3. activation capture;
4. direction estimation and resampling stability diagnostics;
5. paired candidate evaluation;
6. one global family-wise Bonferroni-adjusted bootstrap search across all method/layer/strength candidates;
7. frozen policy compilation;
8. independent validation and deployment gating;
9. final test.

ActAdd is not redundantly searched as a separate multi-example method because its paired-difference recipe overlaps CAA in this setting. ITI, CAST, SAE, ReFT and paper-reference methods remain visible in the wider catalog but are not claimed as complete v1 strategies. They can be added after their task/model adapters and end-to-end recipes are tested.

The default search grid is 2 strategies × 4 layers × 4 strengths = 32 candidates. --experiment-budget bounds this count. If the plan exceeds the budget, the agent stops with an explicit error rather than silently dropping candidates.

## TaskAdapter contract

A task-specific adapter is the boundary between the generic agent and the model/task. It must expose:

- profile: a steering_toolbox.task_adapter.TaskProfile;
- candidate_layers: candidate decoder layer indices;
- model_revision: optional model revision;
- target_by_layer(layers): exact named_modules() path for each layer;
- predict(row, policy=None): generate a baseline or policy-steered answer;
- score(prediction, row): return the task metric in its natural direction;
- contrastive_answers(row, baseline_prediction, seed): return positive and negative completions;
- collect_pair_states(row, positive, negative, target_by_layer): return pooled one-dimensional positive/negative hidden vectors for each layer.

An optional prepare_records(records) method may normalize or filter rows before splitting. The agent does not guess task prompts, multimodal preprocessing, answer foils or evaluation metrics. This keeps the orchestration generic without pretending that every dataset shares one schema.

## Run the supplied Qwen3-VL VSI adapter

Install the project and optional Hugging Face dependencies:

~~~bash
pip install -e ".[hf]"
pip install decord
~~~

Run on a JSONL file with question, answer, video (or video_path) and id fields:

~~~bash
python scripts/run_auto_steering.py \
  --adapter examples.vsi_qwen3vl_adapter:build_adapter \
  --data /path/to/VSI-Bench/object_counting.jsonl \
  --task vsi-object-counting \
  --model Qwen/Qwen3-VL-4B-Instruct \
  --modality VLM \
  --metric MRA \
  --input-field question \
  --target-field answer \
  --id-field id \
  --group-field scene_name \
  --video-root /path/to/VSI-Bench/videos \
  --question-type object_counting \
  --layers 8 16 24 30 \
  --strengths 0.05 0.1 0.2 0.4 \
  --strategies auto \
  --experiment-budget 32 \
  --out results/auto-steering/vsi-object-counting
~~~

Use a fresh output directory for every run. A task with a different prompt, modality, metric, scoring function or activation capture convention should have its own TaskAdapter plugin.

## Use the Python API

~~~python
from auto_steering_agent import AutoSteeringAgent
from steering_toolbox.task_adapter import DatasetSchema, TaskProfile, load_records

profile = TaskProfile(
    task_name="my-task",
    model_id="my-model",
    modality="LLM",
    metric_name="accuracy",
    schema=DatasetSchema(
        input_field="question",
        target_field="answer",
        id_field="id",
        group_field="source_group",
    ),
)

records = load_records("my-task.jsonl", schema=profile.schema)
adapter = build_my_task_adapter(profile)  # implements TaskAdapter

agent = AutoSteeringAgent(
    seed=42,
    layers=[8, 16, 24, 30],
    strengths=[0.05, 0.1, 0.2, 0.4],
    strategies="auto",
    experiment_budget=32,
)
result = agent.optimize(records, adapter, "runs/my-task")
print(result.to_dict())
~~~

Only load a policy for deployment if it passed the independent-validation gate:

~~~python
from auto_steering_agent import load_deployable_policy

policy = load_deployable_policy("runs/my-task")
~~~

A failed policy remains available as an experiment artifact, but load_deployable_policy refuses to return it for deployment.

## Output artifacts

- protocol.json: model/task metadata, exact split sizes and all split IDs.
- split_ids.json: disjoint IDs for all four stages.
- task_analysis.json: fit-only task diagnostics.
- agent_plan.json: selected strategies, tool chain, budget and planner rationale.
- direction_fit.jsonl: fit-only baseline and contrastive completion records.
- direction_diagnostics.json: per-method/per-layer direction stability.
- parameter_selection_baseline.jsonl: baseline predictions and scores on the 50 selection rows.
- strategy_search.json: all candidate scores, paired gains, corrected confidence intervals and selected candidate.
- frozen_policy/policy/: portable frozen policy and direction tensor.
- independent_validation.jsonl and independent_validation_metrics.json: independent paired evaluation.
- deployment.json: explicit deployable/not-deployable decision.
- final_test.jsonl and final_test_metrics.json: final paired evaluation of the frozen candidate.
- run_summary.json: compact end-to-end summary.

The policy is saved before independent validation. Validation never changes the policy. The final test starts only after the validation metrics and deployment decision have been written. If selection rejects every candidate, the agent freezes a disabled baseline-fallback policy.

## Scope and limitations

- V1 supports task-level static additive policies, not dynamic per-example or per-token policy switching.
- CAA and Ridge Probe are the only automatically searched direction methods in this release.
- A task-specific adapter is required for each model/task pair. The supplied adapter demonstrates Qwen3-VL VSI; it is not a universal VLM preprocessor.
- The default CAA recipe uses positive/negative answer-completion activations. It can encode answer-token or formatting artifacts; use matched completions and treat held-out validation as essential. A future pre-answer direction recipe should be evaluated as a separate strategy.
- The experiment budget counts candidate policies, not total model forwards. GPU cost also includes fit activation capture, baseline generation, validation and final test.
- No gain is guaranteed. Baseline fallback is a valid result.
