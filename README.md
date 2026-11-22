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

### ReAct architecture

1. **Task analysis**: summarize task types and the fit-set target distribution.
2. **ReAct planner**: choose the next bounded action from the current agent
   state. The initial planner is deterministic and auditable; it can later be
   replaced by an LLM planner without changing the execution tools.
3. **Adaptation executor**: expose task analysis, vector construction, parameter
   selection, final validation, and export as explicit tools. It reuses
   `QwenVSI`, `average_contrast`, and the existing forward-hook inference path.
4. **Evaluator / policy gate**: compare candidates only on the 50-question
   selection set; freeze the policy before final validation.
5. **Experiment memory**: persist fit checkpoints, predictions, policy,
   metrics, protocol fingerprint, and the `Thought → Action → Observation`
   trajectory in JSON / JSONL artifacts.

The main actions are `ANALYZE_TASK → CONSTRUCT_VECTORS → SELECT_PARAMETERS →
FINAL_VALIDATION → EXPORT_ADAPTED_MODEL`. This is a ReAct control loop over
explicit tools; the first version uses a deterministic planner rather than
calling an LLM to choose actions.

Outputs include `protocol.json`, `split.json`, `task_profile.json`,
`fit_states/`, `directions.pt`, `fit_diagnostics.json`,
`selection_predictions.jsonl`, `policy.json`,
`final_validation_predictions.jsonl`, `metrics.json`,
`adapted_model.pt`, and `react_trajectory.jsonl`.

**Evaluation note:** when the 200 questions are sampled from a benchmark test
split, this is a task-adapted evaluation on that split, not an untouched
official benchmark score. The 100 final-validation questions are held out from
adaptation, but the full 200-question pool is still used by the adaptation
experiment and must be reported transparently.
