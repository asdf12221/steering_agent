# AutoSteer: 50-shot Contrastive Activation Steering

A no-SAE first prototype for task-adapted steering with Qwen3-VL-4B-Instruct on VSI-Bench numeric tasks.

## Fixed 150-example protocol
- Randomly sample exactly **150** examples from the selected task JSONL using a fixed seed.
- Use exactly **50** as the steering-construction/calibration pool.
- Use exactly **100** as the held-out evaluation pool.
- Internally divide the 50 calibration examples into 40 direction-fit examples and 10 calibration-validation examples for layer/strength selection.
- After selecting the layer and strength, refit the contrastive direction on all 50 calibration examples.
- The 100 held-out examples are never used for direction construction, layer selection, strength selection, or any other tuning.
- Run both baseline and selected CAS policy on the same 100 examples.
- Since the 150 examples are sampled from the supplied benchmark test split, report this as **test-adapted / calibration-on-test-split evaluation**, not an untouched official benchmark score.

If several questions share a video/scene, prefer the --group-column scene_name option to keep a selected scene entirely in either calibration or held-out evaluation. The script searches for an exact 50-row whole-scene calibration subset; if no exact subset exists in the sampled 150 rows, it stops rather than silently leaking scenes. Without --group-column, the split is row-level and scene overlap is reported in split.json.

## Method
1. Sample 150 task examples with a reproducible seed.
2. Run the baseline model on the 50 calibration examples.
3. For each example, create a positive completion from ground truth and a negative completion from the model's wrong answer. If the baseline is already correct, use a deterministic adjacent numeric foil.
4. Teacher-force both completions on the same video-question prompt and capture the final assistant-turn hidden state from selected Qwen3-VL language decoder layers.
5. Compute a CAA-style direction per layer: mean(positive_state - negative_state) over the 40 direction-fit examples.
6. Search candidate layers and strengths on the internal 10-example calibration-validation subset.
7. Refit the selected direction using all 50 calibration examples.
8. Compare baseline and steered performance on the 100 held-out examples.

This MVP uses the final assistant-turn token state because the benchmark's object-counting answer is often a single number. It is a pragmatic contrastive representation, not a claim that the direction isolates reasoning alone; the held-out evaluation is essential.

## Input JSONL
One record per question:
    {"id":"q1","video":"videos/scene_001.mp4","question":"How many chairs are visible?","answer":"4","question_type":"object_counting","scene_name":"scene_001"}

Accepted answer field: answer or ground_truth. Accepted video field: video or video_path. Video paths may be absolute or relative to --video-root.
For the original VSI-Bench `test.jsonl`, rows without a video field use
`<dataset>/<scene_name>.mp4` relative to `--video-root`. Point `--video-root`
at the directory containing the extracted `arkitscenes`, `scannet`, and
`scannetpp` folders.

## Install
    pip install -r requirements.txt

The script uses Decord to sample frames and Qwen3-VL's multimodal processor to build video inputs.

## Run
    python scripts/run_vsi.py \
      --data-jsonl /path/to/object_counting.jsonl \
      --video-root /path/to/vsi/videos \
      --out runs/vsi_cas \
      --model Qwen/Qwen3-VL-4B-Instruct \
      --question-type object_counting \
      --total-samples 150 \
      --calibration-size 50 \
      --search-validation-size 10 \
      --num-frames 16 \
      --layers 8 16 24 30 \
      --strengths 0.05 0.1 0.2 0.4

For scene-disjoint splitting, add:
    --group-column scene_name

For a local smoke test that exercises all stages on four real examples, run:

```bash
VSI=/home/jingyue/icml2027/datasets/VSI-Bench
MODEL=/home/jingyue/icml2027/projects/image-token-selector/models/Qwen3-VL-4B-Instruct
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 \
  /home/jingyue/icml2027/.venv-vsibench/bin/python scripts/run_vsi.py \
  --data-jsonl "$VSI/test.jsonl" --video-root "$VSI/videos" --model "$MODEL" \
  --out results/vsi-cas-smoke-20261122 --group-column scene_name \
  --total-samples 4 --calibration-size 2 --search-validation-size 1 \
  --num-frames 2 --layers 16 --strengths 0.1 --max-new-tokens 2
```

These four examples only verify execution. To run the 150-example protocol,
keep the same data and model paths and use the settings from the main run
command above.

## Cross-dataset counting pilot

`scripts/run_counting_pilot.py` runs the same static CAS policy on VSI-Bench
object counting, CV-Bench 2D Count, and BLINK Counting validation. It decodes
the image benchmarks' answer labels to numeric targets and asks for a number
without showing the options. For each dataset it samples distinct scenes or
images, using 4 examples to fit, 4 to select a layer and strength, and 8
for paired evaluation. Each split contains equal numbers of low-count
(1–2 objects) and high-count (4+) examples. These bands are a difficulty
proxy, and the scores are from small, test-adapted subsets.

```bash
MODEL=/home/jingyue/icml2027/projects/image-token-selector/models/Qwen3-VL-4B-Instruct
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 \
  /home/jingyue/icml2027/.venv-vsibench/bin/python scripts/run_counting_pilot.py \
  --data-root /home/jingyue/icml2027/datasets --model "$MODEL" \
  --out results/counting-pilot-20261122
```

The pilot also requires PyArrow and Pillow. Its paired output records the
baseline, the agent's gated prediction, and the prediction with steering
forced on for the best validation candidate. See the campaign's
`protocol.json`, `summary.json`, and `heldout.jsonl`.

## Full counting comparison

`scripts/run_counting_full.py` fits directions on 50 examples, selects the
layer and steering strength on another 100, and compares baseline and agent
predictions on every remaining labeled example. The data is not filtered or
reported by count band. Each video scene or source image stays within a
single split. The final GPU campaign covers VSI-Bench Object Counting and
CV-Bench 2D Count; local BLINK Counting only has 120 labeled rows.
See the [GPU report and per-question predictions](results/counting-full-gpu-20261122/README.md).

```bash
MODEL=/home/jingyue/icml2027/projects/image-token-selector/models/Qwen3-VL-4B-Instruct
DATASET=vsi  # or cv
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 \
  /home/jingyue/icml2027/.venv-vsibench/bin/python scripts/run_counting_full.py \
  --data-root /home/jingyue/icml2027/datasets --model "$MODEL" \
  --dataset "$DATASET" --out "results/counting-full-20261122/$DATASET"
```

After an interrupted run, rerun the same command once the previous process
has stopped to reuse its checkpoints. The final `metrics.json` reports exact
match and MRA. `policy.json` records how validation selected the agent's
policy, and `heldout.jsonl` retains both predictions for each test question.

## Outputs
- split.json (sample IDs, 50/100 counts, scene overlap)
- calibration_baseline.jsonl
- contrastive_pairs.jsonl
- search_results.jsonl
- contrastive_directions.pt
- selected_steering.pt
- policy.json
- heldout_baseline.jsonl (100 predictions)
- heldout_steered.jsonl (100 predictions)
- metrics.json

## Scope and next steps
This is the first static task-level CAS baseline, not yet an instance-level dynamic controller. The next milestone is a lightweight probe/bandit that selects whether to steer and which candidate layer/direction to use based on each input's hidden state. No SAE training or SAE checkpoint is required.


## ReAct few-shot adaptation agent (50 / 50 / 100)

`scripts/run_react_adaptation.py` adds a task-adaptation workflow around the
repository's existing Qwen3-VL contrastive activation-vector backend. It does
not introduce a second steering algorithm, add a new CAS variant, or update
the base model weights. The exported artifact is a runtime adapter containing
the selected direction and policy.

### Fixed 200-question protocol

The agent requires exactly 200 distinct questions in three disjoint roles:

- **50 fit questions**: run baseline inference, construct positive/negative
  teacher-forced activation pairs, and average the contrastive state differences
  into one direction for each configured decoder layer.
- **50 selection questions**: evaluate the baseline and configured layer /
  strength candidates. Enable steering only if the best candidate strictly
  improves MRA over the selection baseline.
- **100 final-validation questions**: evaluate the frozen selected policy
  against baseline. These questions are never used to construct vectors, select
  a layer or strength, or change the policy.

By default the script reproducibly samples 200 eligible questions from the
input JSONL. Change `--seed` to use another sample. For exact manual control,
pass `--split-manifest` with `fit_ids` (50 IDs), `selection_ids` (50 IDs),
and `validation_ids` (100 IDs). The manifest roles must be disjoint and all
IDs must exist in the source JSONL.

Input JSONL schema:

```json
{"id":"q1","video":"videos/scene_001.mp4","question":"How many chairs are visible?","answer":"4","question_type":"object_counting","scene_name":"scene_001"}
```

Accepted aliases are `ground_truth` for `answer`, and `video_path` for
`video`. Rows without an explicit video path can use `dataset` plus
`scene_name`, which resolves to `dataset/scene_name.mp4`. This first runner
uses the existing video backend and requires numeric answers. Use
`--question-type all` to include all question types in the file; otherwise the
default filter is `object_counting`.

If questions from the same scene must remain together, pass
`--group-column scene_name`. The splitter finds exact whole-group partitions
for all three roles and fails rather than silently splitting a group when no
exact 50 / 50 / 100 assignment exists.

### Run

```bash
python scripts/run_react_adaptation.py \
  --data-jsonl /path/to/object_counting.jsonl \
  --video-root /path/to/videos \
  --model /path/to/Qwen3-VL-4B-Instruct \
  --out results/react-fewshot-run-01 \
  --seed 42 \
  --layers 16 24 \
  --strengths 0.1 0.4
```

To inspect and save the split before loading the model:

```bash
python scripts/run_react_adaptation.py \
  --data-jsonl /path/to/object_counting.jsonl \
  --video-root /path/to/videos \
  --model /path/to/Qwen3-VL-4B-Instruct \
  --out results/react-fewshot-run-01 \
  --prepare-only
```

Then start the model run in the same output directory with `--resume`. The
script verifies that the protocol fingerprint matches before reusing any
checkpoints. For a different data file, seed, split manifest, layer set,
strength set, or model, use a new output directory.

### Adaptation Expert architecture

The ReAct controller is now an **Adaptation Expert** with a bounded tool registry.
It can use an LLM planner or a deterministic fallback:

- `--planner-mode auto` (default): use an OpenAI-compatible LLM when
  `OPENAI_API_KEY` is present; otherwise use the deterministic planner.
- `--planner-mode llm`: require `OPENAI_API_KEY` and call
  `/chat/completions`. Configure `OPENAI_BASE_URL` and `OPENAI_MODEL` for
  compatible providers, or pass `--planner-base-url` / `--planner-model`.
- `--planner-mode deterministic`: never make planner API calls.

The LLM only chooses a registered tool and JSON arguments. It cannot execute
arbitrary Python or shell commands. `PlanValidator` rejects unknown actions,
unknown arguments, wrong data-split roles, premature validation, and premature
export. The expert records every Thought / Action / Observation in
`react_trajectory.jsonl`.

Registered tools:

1. `inspect_model`: inspect decoder depth, hidden size, layer modules, and
   currently supported intervention targets.
2. `analyze_task`: summarize task distribution and fit-set target statistics.
3. `configure_search_space`: choose candidate decoder layers, strengths, and
   vector estimators after inspecting the model. If `--layers` is omitted,
   the deterministic fallback starts with representative middle layers; an LLM
   planner may choose any inspected decoder layer within the candidate budget.
4. `run_fit_baseline`: run baseline inference and checkpoint predictions
   for the 50 fit questions.
5. `collect_activations`: collect positive / negative teacher-forced activations
   from the fit questions only.
6. `build_steering_vectors`: build each configured direction estimator from
   the saved fit activations.
7. `analyze_vectors`: inspect vector norms and cosine similarity between
   strategies **within the same layer**.
8. `compose_vectors`: optionally create a weighted sum of mean and normalized
   contrastive vectors, only within the same layer and matching dimensions.
9. `select_parameters`: compare method / layer / strength candidates using
   only the 50 selection questions.
10. `freeze_policy`: persist an immutable selection result before validation.
11. `final_validation`: evaluate the frozen policy on the 100 final questions.
12. `export_adapter`: export the runtime steering adapter and metadata.

### Strategy library and intervention scope

Implemented direction estimators:

- `mean_contrastive`: mean positive-minus-negative activation difference
  (existing baseline estimator).
- `normalized_contrastive`: normalize each pair difference before averaging,
  then rescale to the mean estimator's norm.
- `pca_direction`: first principal direction of pair differences, oriented
  toward the mean direction (experimental).

The default exposes the first two methods. Weighted composition is considered
only when same-layer similarity suggests the two directions are not effectively
identical. Cross-layer vectors are never combined: each decoder layer is a
separate representation space.

The model inspector discovers Decoder Block, Attention, and MLP modules, but
the current runtime hook still intervenes at **Decoder Block Output only**.
Attention / MLP targets are reported for future implementation; they are not
silently treated as supported intervention points.

If `--layers` is omitted, the expert initially selects two representative
layers around one-third and two-thirds depth; the LLM planner can override this
with any inspected decoder layer. The same bounded search-space tool can adjust
the vector methods and strengths before activation collection.

The default search has 2 vector methods × 2 layers × 2 strengths = 8 candidates.
If the expert adds a weighted-composition candidate family, the default becomes
12 candidates. `--max-candidates` places a hard upper bound on the selection
grid; reduce `--vector-methods`, `--layers`, or `--strengths` if the grid is
too large.

Example with the LLM planner:

```bash
export OPENAI_API_KEY="..."
# Optional for an OpenAI-compatible provider:
export OPENAI_BASE_URL="https://api.openai.com/v1"
export OPENAI_MODEL="gpt-4.1-mini"

python scripts/run_react_adaptation.py \
  --data-jsonl /path/to/object_counting.jsonl \
  --video-root /path/to/videos \
  --model /path/to/Qwen3-VL-4B-Instruct \
  --out results/react-expert-run-01 \
  --planner-mode auto \
  --vector-methods mean_contrastive normalized_contrastive \
  --layers 16 24 --strengths 0.1 0.4 \
  --max-candidates 12
```

For an offline run, use `--planner-mode deterministic`; the same registered
tools, plan validation, policy freeze, and experiment trajectory are used.

Outputs additionally include `model_profile.json`, `search_space.json`,
`vector_bank.pt`, `vector_bank_metadata.json`, `vector_analysis.json`,
and `frozen_policy.json`. Fit checkpoints are keyed by the selected layer
set; selection and validation prediction caches carry strategy / policy
fingerprints so a changed search plan cannot silently reuse stale predictions.
The base model weights
remain unchanged; `adapted_model.pt` stores a runtime adapter.

**Evaluation note:** when the 200 questions are sampled from a benchmark test
split, this is a task-adapted evaluation on that split, not an untouched
official benchmark score. The 100 final-validation questions are held out from
adaptation, but the full 200-question pool is still used by the adaptation
experiment and must be reported transparently.
