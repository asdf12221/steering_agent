#!/usr/bin/env python3
"""Build, independently validate, and finally test one frozen CAA policy on VSI-Bench.

Protocol: 50 rows construct CAA directions; a disjoint 50 rows select layer
and strength; a further 100 rows independently validate the frozen policy;
every remaining row is reserved for final testing. No later split is used to
change the selected policy.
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
from steering_toolbox.policy import paired_score_report, validate_frozen_policy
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
    if not rows:
        raise ValueError("Cannot summarize an empty evaluation split.")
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
            raise RuntimeError(
                f"Could not resolve the named_modules path for decoder layer {layer}."
            )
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


def evaluate_frozen_split(
    runner: QwenVSI,
    rows: list[dict[str, Any]],
    policy,
    *,
    split_name: str,
    output_dir: Path,
    max_new_tokens: int,
    bootstrap_samples: int,
    seed: int,
) -> dict[str, Any]:
    """Paired baseline/steered evaluation; never changes the frozen policy."""
    predictions = []
    baseline_scores, steered_scores = [], []
    for index, row in enumerate(rows):
        baseline = runner.generate(row, max_new_tokens=max_new_tokens)
        if policy.enabled:
            steered = runner.generate(
                row,
                layer=int(policy.layer),
                direction=policy.vector,
                strength=policy.strength,
                max_new_tokens=max_new_tokens,
            )
        else:
            steered = baseline
        baseline_scores.append(numeric_mra(baseline, row["answer"]))
        steered_scores.append(numeric_mra(steered, row["answer"]))
        predictions.append({
            **row,
            "baseline": baseline,
            "steered": steered,
            "policy_enabled": policy.enabled,
        })
        print(f"{split_name} {index + 1}/{len(rows)}", flush=True)

    dump_jsonl(output_dir / f"{split_name}.jsonl", predictions)
    report = paired_score_report(
        baseline_scores,
        steered_scores,
        n_bootstrap=bootstrap_samples,
        seed=seed,
    )
    return {
        "n": len(rows),
        "policy_enabled": policy.enabled,
        "baseline": metric_summary(predictions, "baseline"),
        "steered": metric_summary(predictions, "steered"),
        "paired": report,
        "predictions_file": f"{split_name}.jsonl",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-jsonl", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    parser.add_argument("--model-revision", default=None)
    parser.add_argument("--question-type", default="object_counting")
    parser.add_argument("--direction-fit-size", type=int, default=50)
    parser.add_argument("--parameter-selection-size", type=int, default=50)
    parser.add_argument("--independent-validation-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-frames", type=int, default=16)
    parser.add_argument("--layers", type=int, nargs="+", default=[8, 16, 24, 30])
    parser.add_argument("--strengths", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.4])
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--direction-repeats", type=int, default=5)
    parser.add_argument("--min-direction-cosine", type=float, default=None)
    parser.add_argument("--min-selection-gain", type=float, default=0.0)
    parser.add_argument("--min-independent-validation-gain", type=float, default=0.0)
    parser.add_argument("--group-column", default=None)
    args = parser.parse_args()

    if len(set(args.layers)) != len(args.layers) or not args.layers:
        raise ValueError("layers must be a non-empty list of unique indices.")
    if len(set(args.strengths)) != len(args.strengths) or not args.strengths:
        raise ValueError("strengths must be a non-empty list of unique values.")
    if any(not math.isfinite(value) or value <= 0 for value in args.strengths):
        raise ValueError("All strengths must be finite and positive.")
    if args.bootstrap_samples < 100:
        raise ValueError("bootstrap-samples must be at least 100.")
    if args.min_selection_gain < 0 or args.min_independent_validation_gain < 0:
        raise ValueError("Selection and independent-validation gains cannot be negative.")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    rows = load_rows(args.data_jsonl, args.question_type)
    splits = split_experiment_records(
        rows,
        direction_fit_size=args.direction_fit_size,
        parameter_selection_size=args.parameter_selection_size,
        independent_validation_size=args.independent_validation_size,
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
        "direction_fit_rows": len(splits.fit),
        "parameter_selection_rows": len(splits.parameter_selection),
        "independent_validation_rows": len(splits.independent_validation),
        "final_test_rows": len(splits.test),
        "layers": args.layers,
        "strengths": args.strengths,
        "metric": "VSI numeric MRA",
        "policy": "one fixed direction from fit split, one selected layer/strength; AlwaysOn at inference",
        "runtime_controller": False,
        "independent_validation_use": (
            "report-only after policy freeze; never tune direction, layer, strength or threshold"
        ),
        "final_test_use": "one final paired evaluation; never used for any policy decision",
        "benchmark_warning": (
            "When the source file is an official benchmark test partition, the "
            "development subsets are test-adapted. The remaining final-test subset "
            "is internally held out, not an untouched official benchmark test score."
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
    dump_jsonl(args.out / "direction_fit.jsonl", splits.fit)
    dump_jsonl(args.out / "parameter_selection.jsonl", splits.parameter_selection)
    dump_jsonl(
        args.out / "independent_validation_manifest.jsonl",
        splits.independent_validation,
    )
    dump_jsonl(args.out / "final_test_manifest.jsonl", splits.test)

    runner = QwenVSI(
        args.model, args.video_root, args.num_frames, args.layers,
        model_revision=args.model_revision,
    )
    targets = module_targets(runner, args.layers)

    # Stage 1: capture contrastive activations on the 50 direction-fit examples only.
    fit_pair_states: dict[str, dict[int, tuple[torch.Tensor, torch.Tensor]]] = {}
    fit_baseline_rows = []
    for index, row in enumerate(splits.fit):
        prediction = runner.generate(row, max_new_tokens=args.max_new_tokens)
        target = parse_number(row["answer"])
        if target is None:
            raise ValueError(f"VSI counting target for row {row['id']} is not numeric.")
        negative = make_negative_answer(
            target, parse_number(prediction), args.seed + index
        )
        positive = format_number(target)
        fit_pair_states[str(row["id"])] = runner.collect_pair_states(
            row, positive, negative
        )
        fit_baseline_rows.append({**row, "baseline": prediction})
        print(
            f"direction-fit {index + 1}/{len(splits.fit)}: captured contrastive states",
            flush=True,
        )
    dump_jsonl(args.out / "direction_fit_baseline.jsonl", fit_baseline_rows)
    fit_pairs = stack_pairs(fit_pair_states, splits.fit, args.layers)

    # Stage 2: select layer/strength on a disjoint 50-example split.
    selection_baseline_rows = []
    selection_baseline_scores = []
    selection_baseline_by_id: dict[str, str] = {}
    for index, row in enumerate(splits.parameter_selection):
        prediction = runner.generate(row, max_new_tokens=args.max_new_tokens)
        selection_baseline_by_id[str(row["id"])] = prediction
        selection_baseline_scores.append(numeric_mra(prediction, row["answer"]))
        selection_baseline_rows.append({**row, "baseline": prediction})
        print(
            f"parameter-selection baseline {index + 1}/{len(splits.parameter_selection)}",
            flush=True,
        )
    dump_jsonl(args.out / "parameter_selection_baseline.jsonl", selection_baseline_rows)

    def evaluate_candidate(candidate, selection_records):
        scores = []
        for row in selection_records:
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
        min_selection_gain=args.min_selection_gain,
        n_bootstrap=args.bootstrap_samples,
        seed=args.seed,
        direction_repeats=args.direction_repeats,
        min_direction_cosine=args.min_direction_cosine,
        positions="last",
    )
    build_result = builder.build_caa(
        fit_pairs_by_layer=fit_pairs,
        selection_records=splits.parameter_selection,
        selection_baseline_scores=selection_baseline_scores,
        target_by_layer=targets,
        evaluate_candidate=evaluate_candidate,
    )
    build_result.save(args.out / "frozen_policy")
    policy = build_result.policy
    print(
        "Frozen policy saved before independent validation: "
        f"enabled={policy.enabled}, layer={policy.layer}, strength={policy.strength}",
        flush=True,
    )

    # Stage 3: independent validation. Its result is report-only and cannot tune policy.
    independent_validation = evaluate_frozen_split(
        runner,
        splits.independent_validation,
        policy,
        split_name="independent_validation",
        output_dir=args.out,
        max_new_tokens=args.max_new_tokens,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed + 9001,
    )
    independent_rows = [
        json.loads(line)
        for line in (args.out / "independent_validation.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]
    validation_acceptance = validate_frozen_policy(
        policy,
        [
            numeric_mra(row["baseline"], row["answer"])
            for row in independent_rows
        ],
        [
            numeric_mra(row["steered"], row["answer"])
            for row in independent_rows
        ],
        min_gain=args.min_independent_validation_gain,
        n_bootstrap=args.bootstrap_samples,
        seed=args.seed + 19001,
    )
    independent_validation["acceptance_report"] = validation_acceptance
    write_json(args.out / "independent_validation_metrics.json", independent_validation)

    # Stage 4: final test. No policy changes are allowed after this point.
    final_test = evaluate_frozen_split(
        runner,
        splits.test,
        policy,
        split_name="final_test",
        output_dir=args.out,
        max_new_tokens=args.max_new_tokens,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed + 29003,
    )
    write_json(args.out / "final_test_metrics.json", final_test)

    metrics = {
        "policy_enabled": policy.enabled,
        "policy_reason": build_result.search.reason,
        "selected_layer": policy.layer,
        "selected_strength": policy.strength,
        "direction_fit_examples": len(splits.fit),
        "parameter_selection_examples": len(splits.parameter_selection),
        "independent_validation_examples": len(splits.independent_validation),
        "final_test_examples": len(splits.test),
        "parameter_selection": build_result.search.to_dict(),
        "independent_validation": independent_validation,
        "final_test": final_test,
        "final_test_is_report_only": True,
    }
    write_json(args.out / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
