#!/usr/bin/env python3
"""Build and evaluate one frozen CAA policy on VSI-Bench object counting.

Protocol: sample 150 rows; use 40 fit rows to construct directions, 10
search-validation rows to choose layer/strength, then refit the chosen direction
on all 50 calibration rows. The remaining 100 rows are held out until the policy
is frozen. No runtime benefit predictor or per-example steering decision is used.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import torch

from run_vsi import (
    QwenVSI,
    dump_jsonl,
    format_number,
    load_rows,
    make_negative_answer,
    parse_number,
)
from steering_toolbox.construction import FrozenPolicyBuilder
from steering_toolbox.policy import paired_score_report
from steering_toolbox.task_adapter import split_experiment_records


def numeric_mra(prediction: str, target_value: Any) -> float:
    prediction_number = parse_number(prediction)
    target = parse_number(target_value)
    if target is None:
        raise ValueError(f"Unparseable numeric target: {target_value!r}")
    if prediction_number is None:
        return 0.0
    if math.isclose(target, 0.0, abs_tol=1e-12):
        return float(math.isclose(prediction_number, 0.0, abs_tol=1e-8))
    relative_error = abs(prediction_number - target) / abs(target)
    return sum(
        relative_error <= tolerance / 100.0 + 1e-12
        for tolerance in range(5, 51, 5)
    ) / 10.0




def metric_summary(rows: list[dict[str, Any]], prediction_field: str) -> dict[str, Any]:
    scores = []
    exact = []
    absolute_errors = []
    for row in rows:
        prediction = parse_number(row[prediction_field])
        target = parse_number(row["answer"])
        scores.append(numeric_mra(row[prediction_field], row["answer"]))
        exact.append(float(
            prediction is not None and target is not None
            and math.isclose(prediction, target, abs_tol=1e-8)
        ))
        if prediction is not None and target is not None:
            absolute_errors.append(abs(prediction - target))
    return {
        "n": len(rows),
        "exact_match": sum(exact) / len(exact),
        "mra": sum(scores) / len(scores),
        "mae": sum(absolute_errors) / len(absolute_errors) if absolute_errors else None,
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def module_targets(runner: QwenVSI, layers: list[int]) -> dict[int, str]:
    names_by_identity = {
        id(module): name for name, module in runner.model.named_modules()
    }
    targets = {}
    for layer in layers:
        module = runner.decoder_layers[layer]
        if id(module) not in names_by_identity:
            raise RuntimeError(f"Could not resolve the named_modules path for decoder layer {layer}.")
        targets[layer] = names_by_identity[id(module)]
    return targets


def stack_pairs(
    pair_states: dict[str, dict[int, tuple[torch.Tensor, torch.Tensor]]],
    rows: list[dict[str, Any]],
    layers: list[int],
) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    result = {}
    for layer in layers:
        positive = [pair_states[str(row["id"])][layer][0] for row in rows]
        negative = [pair_states[str(row["id"])][layer][1] for row in rows]
        result[layer] = (torch.stack(positive), torch.stack(negative))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-jsonl", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    parser.add_argument("--model-revision", default=None)
    parser.add_argument("--question-type", default="object_counting")
    parser.add_argument("--total-samples", type=int, default=150)
    parser.add_argument("--calibration-size", type=int, default=50)
    parser.add_argument("--search-validation-size", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-frames", type=int, default=16)
    parser.add_argument("--layers", type=int, nargs="+", default=[8, 16, 24, 30])
    parser.add_argument("--strengths", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.4])
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--direction-repeats", type=int, default=5)
    parser.add_argument("--min-direction-cosine", type=float, default=None)
    parser.add_argument("--group-column", default=None)
    args = parser.parse_args()

    if len(set(args.layers)) != len(args.layers) or not args.layers:
        raise ValueError("layers must be a non-empty list of unique indices.")
    if len(set(args.strengths)) != len(args.strengths) or not args.strengths:
        raise ValueError("strengths must be a non-empty list of unique values.")
    if any(value <= 0 for value in args.strengths):
        raise ValueError("All strengths must be positive.")
    if args.bootstrap_samples < 100:
        raise ValueError("bootstrap-samples must be at least 100.")
    if args.total_samples != 150 or args.calibration_size != 50:
        print(
            "Note: this run uses the configured sample counts; the established "
            "default protocol is 50 calibration + 100 held-out.",
            flush=True,
        )

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    rows = load_rows(args.data_jsonl, args.question_type)
    splits = split_experiment_records(
        rows,
        total_samples=args.total_samples,
        calibration_size=args.calibration_size,
        search_validation_size=args.search_validation_size,
        seed=args.seed,
        group_field=args.group_column,
    )
    protocol = {
        "method": "frozen_task_level_caa",
        "task": args.question_type,
        "model": args.model,
        "model_revision": args.model_revision,
        "seed": args.seed,
        "sample_protocol": splits.manifest,
        "direction_fit": "teacher-forced positive answer versus baseline-wrong answer or deterministic nearby numeric foil",
        "direction_fit_rows": len(splits.fit),
        "search_validation_rows": len(splits.search_validation),
        "heldout_rows": len(splits.heldout),
        "layers": args.layers,
        "strengths": args.strengths,
        "metric": "VSI numeric MRA",
        "policy": "one fixed layer, direction and strength; AlwaysOn at inference",
        "runtime_controller": False,
        "heldout_use": "report-only after policy selection and refit; never tune from heldout",
        "benchmark_warning": (
            "When these rows come from the official benchmark test partition, "
            "the result is test-adapted and must not be reported as an untouched official test score."
        ),
    }
    protocol_path = args.out / "protocol.json"
    split_path = args.out / "split.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
        raise RuntimeError("Existing protocol differs; use a fresh output directory.")
    if split_path.exists() and json.loads(split_path.read_text(encoding="utf-8")) != splits.manifest:
        raise RuntimeError("Existing split differs; use a fresh output directory.")
    write_json(protocol_path, protocol)
    write_json(split_path, splits.manifest)

    runner = QwenVSI(
        args.model, args.video_root, args.num_frames, args.layers,
        model_revision=args.model_revision,
    )
    targets = module_targets(runner, args.layers)

    calibration = splits.calibration
    calibration_baseline: dict[str, str] = {}
    pair_states: dict[str, dict[int, tuple[torch.Tensor, torch.Tensor]]] = {}
    baseline_rows = []
    for index, row in enumerate(calibration):
        prediction = runner.generate(row, max_new_tokens=args.max_new_tokens)
        calibration_baseline[str(row["id"])] = prediction
        baseline_rows.append({**row, "prediction": prediction})
        target = parse_number(row["answer"])
        if target is None:
            raise ValueError(f"VSI counting target for row {row['id']} is not numeric.")
        negative = make_negative_answer(
            target, parse_number(prediction), args.seed + index
        )
        positive = format_number(target)
        pair_states[str(row["id"])] = runner.collect_pair_states(
            row, positive, negative
        )
        print(
            f"calibration {index + 1}/{len(calibration)}: captured contrastive states",
            flush=True,
        )

    dump_jsonl(args.out / "calibration_baseline.jsonl", baseline_rows)
    dump_jsonl(
        args.out / "fit.jsonl",
        [{**row, "role": "fit"} for row in splits.fit],
    )
    dump_jsonl(
        args.out / "search_validation.jsonl",
        [{**row, "role": "search_validation"} for row in splits.search_validation],
    )

    fit_pairs = stack_pairs(pair_states, splits.fit, args.layers)
    calibration_pairs = stack_pairs(pair_states, calibration, args.layers)
    validation_baseline_scores = [
        numeric_mra(calibration_baseline[str(row["id"])], row["answer"])
        for row in splits.search_validation
    ]

    def evaluate_candidate(candidate, validation_records):
        scores = []
        for row in validation_records:
            prediction = runner.generate(
                row,
                layer=candidate.layer,
                direction=candidate.vector,
                strength=candidate.strength,
                max_new_tokens=args.max_new_tokens,
            )
            scores.append(numeric_mra(prediction, row["answer"]))
        return scores

    builder = FrozenPolicyBuilder(
        task_name=args.question_type,
        model_id=args.model,
        model_revision=args.model_revision,
        strengths=args.strengths,
        metric_name="vsi_mra",
        min_validation_gain=0.0,
        n_bootstrap=args.bootstrap_samples,
        seed=args.seed,
        direction_repeats=args.direction_repeats,
        min_direction_cosine=args.min_direction_cosine,
        positions="last",
    )
    build_result = builder.build_caa(
        fit_pairs_by_layer=fit_pairs,
        calibration_pairs_by_layer=calibration_pairs,
        target_by_layer=targets,
        validation_records=splits.search_validation,
        baseline_scores=validation_baseline_scores,
        evaluate_candidate=evaluate_candidate,
    )
    build_result.save(args.out / "frozen_policy")
    policy = build_result.policy

    heldout_rows = []
    baseline_scores, steered_scores = [], []
    for index, row in enumerate(splits.heldout):
        baseline = runner.generate(row, max_new_tokens=args.max_new_tokens)
        if policy.enabled:
            steered = runner.generate(
                row,
                layer=int(policy.layer),
                direction=policy.vector,
                strength=policy.strength,
                max_new_tokens=args.max_new_tokens,
            )
        else:
            steered = baseline
        baseline_scores.append(numeric_mra(baseline, row["answer"]))
        steered_scores.append(numeric_mra(steered, row["answer"]))
        heldout_rows.append({
            **row,
            "baseline": baseline,
            "steered": steered,
            "deployed": steered if policy.enabled else baseline,
            "policy_enabled": policy.enabled,
        })
        print(f"heldout {index + 1}/{len(splits.heldout)}", flush=True)

    dump_jsonl(args.out / "heldout.jsonl", heldout_rows)
    baseline_metrics = metric_summary(heldout_rows, "baseline")
    deployed_metrics = metric_summary(heldout_rows, "deployed")
    report = paired_score_report(
        baseline_scores,
        steered_scores,
        n_bootstrap=args.bootstrap_samples,
        seed=args.seed + 9001,
    )
    metrics = {
        "policy_enabled": policy.enabled,
        "policy_reason": build_result.search.reason,
        "baseline": baseline_metrics,
        "deployed": deployed_metrics,
        "paired_heldout": report,
        "heldout_is_report_only": True,
    }
    write_json(args.out / "metrics.json", metrics)
    print(json.dumps({"policy": build_result.search.to_dict(), "metrics": metrics}, indent=2), flush=True)


if __name__ == "__main__":
    main()
