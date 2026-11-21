# AutoSteer: 50-shot Contrastive Activation Steering

A no-SAE first prototype for task-adapted steering with Qwen3-VL-4B-Instruct on VSI-Bench numeric tasks.

## Protocol
- Exactly 50 examples from the supplied task JSONL form the calibration set.
- The 50 are internally divided into a direction-fit subset (default 40) and a small calibration validation subset (default 10) for layer/strength selection.
- After selecting the layer and strength, the contrastive direction is refit on all 50 calibration examples.
- Every remaining row is evaluated as held-out data and is never used for direction or hyperparameter selection.
- Since calibration examples are sampled from the benchmark test split, report this as **test-adapted / calibration-on-test-split evaluation**, not an untouched official benchmark score.
- The default split is row-level. If multiple questions share the same video/scene, use a group-disjoint calibration manifest or --group-column when an exact 50-row group split is possible.

## Method
1. Run the baseline model on 50 calibration examples.
2. For each example, create a positive completion from ground truth and a negative completion from the model's wrong answer. If the baseline is already correct, use a deterministic adjacent numeric foil.
3. Teacher-force both completions on the same video-question prompt and capture the final assistant-turn hidden state from selected Qwen3-VL language decoder layers.
4. Compute a CAA-style direction per layer: mean(positive_state - negative_state).
5. Search candidate layers and strengths on the internal calibration validation subset.
6. Refit the selected layer's direction using all 50 examples.
7. Compare baseline and steered performance on all remaining examples.

This MVP uses the final assistant-turn token state because the benchmark's object-counting answer is often a single number. It is a pragmatic contrastive representation, not a claim that the direction isolates reasoning alone; the held-out evaluation is essential.

## Input JSONL
One record per question:
    {"id":"q1","video":"videos/scene_001.mp4","question":"How many chairs are visible?","answer":"4","question_type":"object_counting","scene_name":"scene_001"}

Accepted answer field: answer or ground_truth. Accepted video field: video or video_path. Video paths may be absolute or relative to --video-root.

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
      --calibration-size 50 \
      --search-validation-size 10 \
      --num-frames 16 \
      --layers 8 16 24 30 \
      --strengths 0.05 0.1 0.2 0.4

## Outputs
- split.json
- calibration_baseline.jsonl
- contrastive_pairs.jsonl
- search_results.jsonl
- contrastive_directions.pt
- selected_steering.pt
- policy.json
- heldout_baseline.jsonl
- heldout_steered.jsonl
- metrics.json

## Scope and next steps
This is the first static task-level CAS baseline, not yet an instance-level dynamic controller. The next milestone is a lightweight probe/bandit that selects whether to steer and which candidate layer/direction to use based on each input's hidden state. No SAE training or SAE checkpoint is required.
