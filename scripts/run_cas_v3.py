#!/usr/bin/env python3
"""Cross-fitted intervention-benefit CAS v3 for Qwen3-VL visual reasoning.

For each fit example, a correctness direction is trained without that example,
an intervention is generated, and its paired outcome gain is measured. A
separate ridge regressor learns which prompt states benefit from intervention.
Validation selects the gated policy; held-out labels are used only for reporting.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import random
from pathlib import Path
from typing import Any, Callable

import torch
from tqdm import tqdm

from cas_v2_utils import fit_correctness_probe, mra_value, paired_stats, parse_number
from cas_v3_utils import (
    benefit_auc,
    fit_benefit_regressor,
    leave_one_out_benefit_predictions,
    predict_benefit,
    quantile_thresholds,
)
from run_counting_cas_v2 import collect_prompt_states, load_dataset
from run_counting_full import FullRunner, append, saved, split, write_json
from run_counting_pilot import LAYERS, MAX_NEW_TOKENS


def intervention_field(layer: int, strength: float) -> str:
    return f"INTERVENTION_L{layer}_A{strength:g}"


def benefit_field(layer: int, strength: float) -> str:
    return f"PREDICTED_BENEFIT_L{layer}_A{strength:g}"


def gate_field(layer: int, strength: float, quantile: float) -> str:
    return f"GATE_L{layer}_A{strength:g}_Q{quantile:g}"


def policy_field(layer: int, strength: float, quantile: float) -> str:
    return f"POLICY_L{layer}_A{strength:g}_Q{quantile:g}"


def outcome_value(
    row: dict[str, Any],
    prediction: str,
    is_correct: Callable[[str, dict[str, Any]], bool] | None = None,
) -> float:
    """Return the task metric for one output: binary accuracy or numeric MRA."""
    if is_correct is not None:
        return float(bool(is_correct(prediction, row)))
    target = parse_number(row.get("answer", row.get("ground_truth")))
    if target is None:
        raise ValueError(f"Unparseable target in row {row.get('id')}.")
    return mra_value(target, parse_number(prediction))


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temp.replace(path)


def _save_torch(path: Path, value: dict[str, Any]) -> None:
    temp = path.with_suffix(".tmp")
    torch.save(value, temp)
    temp.replace(path)


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(
    *,
    datasets: tuple[str, ...] = ("vsi", "cv"),
    dataset_loader=load_dataset,
    runner_factory=FullRunner,
    score_pairs=paired_stats,
    is_correct: Callable[[str, dict[str, Any]], bool] | None = None,
    task_protocol: dict[str, Any] | None = None,
    splitter=split,
    generation_limit: int = MAX_NEW_TOKENS,
) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=datasets, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--layers", type=int, nargs="+", default=[16, 24])
    parser.add_argument("--strengths", type=float, nargs="+", default=[0.05, 0.1])
    parser.add_argument("--gate-quantiles", type=float, nargs="+", default=[0.5, 0.75])
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--min-benefit-auc", type=float, default=0.55)
    parser.add_argument("--min-validation-gain", type=float, default=0.01)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    args = parser.parse_args()

    if args.ridge <= 0:
        raise ValueError("--ridge must be positive.")
    if not 0.0 < args.min_benefit_auc <= 1.0:
        raise ValueError("--min-benefit-auc must be in (0, 1].")
    if args.min_validation_gain < 0:
        raise ValueError("--min-validation-gain cannot be negative.")
    if args.bootstrap_samples < 100:
        raise ValueError("--bootstrap-samples must be at least 100.")
    if not args.layers or len(set(args.layers)) != len(args.layers):
        raise ValueError("--layers must contain unique decoder layer indices.")
    if not args.strengths or any(alpha <= 0 for alpha in args.strengths):
        raise ValueError("Every steering strength must be positive.")
    if len(set(args.strengths)) != len(args.strengths):
        raise ValueError("--strengths must be unique.")
    if not args.gate_quantiles or any(not 0.0 < q < 1.0 for q in args.gate_quantiles):
        raise ValueError("Every gate quantile must be strictly between 0 and 1.")
    if len(set(args.gate_quantiles)) != len(args.gate_quantiles):
        raise ValueError("--gate-quantiles must be unique.")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rows, images, source, video_root = dataset_loader(args.dataset, args.data_root)
    parts = splitter(rows, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    implementation_files = [
        Path(__file__),
        Path(__file__).with_name("cas_v3_utils.py"),
        Path(__file__).with_name("cas_v2_utils.py"),
        Path(__file__).with_name("run_counting_cas_v2.py"),
        Path(__file__).with_name("run_counting_full.py"),
        Path(__file__).with_name("run_vsi.py"),
    ]
    # Include task-specific adapters in the protocol fingerprint as well.
    for callable_obj in (dataset_loader, runner_factory, score_pairs, is_correct, splitter):
        if callable_obj is None:
            continue
        source_file = inspect.getsourcefile(callable_obj)
        if source_file:
            path = Path(source_file).resolve()
            if path.is_file() and path not in implementation_files:
                implementation_files.append(path)
    protocol = {
        "method": "intervention_benefit_conditioned_cas_v3",
        "dataset": args.dataset,
        "source": str(source),
        "model": args.model,
        "seed": args.seed,
        "split": {key: len(value) for key, value in parts.items()},
        "layers": args.layers,
        "relative_strengths": args.strengths,
        "benefit_gate_quantiles": args.gate_quantiles,
        "ridge": args.ridge,
        "min_benefit_auc": args.min_benefit_auc,
        "min_validation_gain": args.min_validation_gain,
        "bootstrap_samples": args.bootstrap_samples,
        "generation_limit": generation_limit,
        "direction_method": "leave-one-fit-example-out correctness ridge probe on pre-answer prompt states",
        "treatment_target": "per-example task metric(intervention) minus task metric(baseline)",
        "benefit_model": "dual ridge regression from pre-answer prompt state to paired intervention gain",
        "benefit_score": "leave-one-fit-example-out prediction from the benefit regressor",
        "gate": "intervene only when predicted benefit is strictly above a non-negative fit-OOF quantile",
        "validation": "choose layer, strength and gate quantile using validation only; Bonferroni-adjusted paired bootstrap lower CI > 0",
        "heldout": "never used for direction fitting, benefit-model fitting, threshold setting, or policy selection",
        "cross_fitting": "each fit row's intervention direction excludes that row; benefit thresholds use leave-one-out benefit predictions",
        "grouping": "whole source_group assigned to one split",
        "task_protocol": task_protocol or {},
        "implementation_sha256": {
            path.name: _file_hash(path) for path in implementation_files if path.is_file()
        },
    }
    protocol_path, split_path = args.out / "protocol.json", args.out / "split.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise RuntimeError("Existing protocol differs; use a new output directory.")
    if split_path.exists() and json.loads(split_path.read_text()) != parts:
        raise RuntimeError("Existing split differs; use a new output directory.")
    write_json(protocol_path, protocol)
    write_json(split_path, parts)

    runner = runner_factory(args.model, video_root / "videos")
    runner.images = images

    # Stage 1: cache baseline outputs and pre-answer prompt states on the fit set.
    cache_dir = args.out / "fit_cache"
    cache_dir.mkdir(exist_ok=True)
    fit_records: list[dict[str, Any]] = []
    for index, row in enumerate(tqdm(parts["fit"], desc=f"{args.dataset} fit states")):
        cache_path = cache_dir / f"{index:03d}.pt"
        if cache_path.exists():
            record = torch.load(cache_path, map_location="cpu", weights_only=True)
            if str(record["id"]) != str(row["id"]):
                raise RuntimeError(f"Fit cache row mismatch: {cache_path}")
            if not set(args.layers).issubset(set(record["states"])):
                raise RuntimeError(f"Fit cache lacks requested layers: {cache_path}")
        else:
            baseline = runner.generate(row, max_new_tokens=generation_limit)
            label = (int(bool(is_correct(baseline, row))) if is_correct is not None else
                     int(parse_number(baseline) is not None and
                         parse_number(baseline) == parse_number(row.get("answer", row.get("ground_truth")))))
            states = collect_prompt_states(runner, row, args.layers)
            record = {
                "id": str(row["id"]),
                "baseline": baseline,
                "baseline_correct": label,
                "states": states,
                "interventions": {},
            }
            _save_torch(cache_path, record)
        record.setdefault("interventions", {})
        fit_records.append(record)

    labels = [int(record["baseline_correct"]) for record in fit_records]
    full_probes: dict[int, dict[str, Any]] = {}
    loo_probes: dict[int, list[dict[str, Any] | None]] = {}
    for layer in args.layers:
        states = torch.stack([record["states"][layer] for record in fit_records])
        full_probe = fit_correctness_probe(states, labels, args.ridge)
        if full_probe is None:
            continue
        full_probes[layer] = full_probe
        layer_loo: list[dict[str, Any] | None] = []
        for index in range(len(fit_records)):
            keep = torch.ones(len(fit_records), dtype=torch.bool)
            keep[index] = False
            layer_loo.append(fit_correctness_probe(states[keep], torch.tensor(labels)[keep], args.ridge))
        loo_probes[layer] = layer_loo

    # Stage 2: generate fit-set interventions with a direction cross-fitted per row.
    for index, row in enumerate(tqdm(parts["fit"], desc=f"{args.dataset} fit interventions")):
        record = fit_records[index]
        cache_path = cache_dir / f"{index:03d}.pt"
        interventions = record.setdefault("interventions", {})
        for layer in args.layers:
            if layer not in full_probes or loo_probes[layer][index] is None:
                continue
            direction = loo_probes[layer][index]["direction"]
            for strength in args.strengths:
                field = intervention_field(layer, strength)
                if field in interventions:
                    continue
                interventions[field] = runner.generate(
                    row, layer=layer, direction=direction, strength=strength,
                    max_new_tokens=generation_limit,
                )
                _save_torch(cache_path, record)

    # Stage 3: fit one treatment-effect regressor per layer/strength candidate.
    benefit_models: dict[str, dict[str, torch.Tensor]] = {}
    benefit_diagnostics: dict[str, dict[str, Any]] = {}
    thresholds: dict[str, dict[str, float]] = {}
    for layer in args.layers:
        if layer not in full_probes:
            continue
        for strength in args.strengths:
            field = intervention_field(layer, strength)
            paired_records = [
                (row, record) for row, record in zip(parts["fit"], fit_records)
                if field in record.get("interventions", {})
            ]
            if len(paired_records) < 5:
                continue
            features = [record["states"][layer] for _row, record in paired_records]
            gains = [
                outcome_value(row, record["interventions"][field], is_correct)
                - outcome_value(row, record["baseline"], is_correct)
                for row, record in paired_records
            ]
            model = fit_benefit_regressor(features, gains, args.ridge)
            oof_scores = leave_one_out_benefit_predictions(features, gains, args.ridge)
            if model is None or oof_scores is None:
                continue
            auc = benefit_auc(gains, oof_scores)
            if auc is None:
                continue
            key = field
            benefit_models[key] = model
            thresholds[key] = quantile_thresholds(oof_scores, args.gate_quantiles)
            benefit_diagnostics[key] = {
                "n": len(gains),
                "positive_benefit_rate": sum(value > 0 for value in gains) / len(gains),
                "mean_observed_benefit": sum(gains) / len(gains),
                "loo_benefit_auc": auc,
                "eligible": bool(auc >= args.min_benefit_auc),
                "oof_score_mean": sum(oof_scores) / len(oof_scores),
                "oof_score_min": min(oof_scores),
                "oof_score_max": max(oof_scores),
            }

    candidate_specs = []
    for layer in args.layers:
        for strength in args.strengths:
            field = intervention_field(layer, strength)
            diagnostic = benefit_diagnostics.get(field)
            if diagnostic is None or not diagnostic["eligible"]:
                continue
            for quantile in args.gate_quantiles:
                candidate_specs.append({
                    "layer": layer,
                    "strength": strength,
                    "gate_quantile": quantile,
                    "intervention_field": field,
                    "benefit_field": benefit_field(layer, strength),
                    "gate_field": gate_field(layer, strength, quantile),
                    "policy_field": policy_field(layer, strength, quantile),
                    "benefit_auc": diagnostic["loo_benefit_auc"],
                    "gate_threshold": thresholds[field][f"{quantile:g}"],
                })

    _save_torch(args.out / "models.pt", {
        "correctness_directions": {
            layer: probe["direction"] for layer, probe in full_probes.items()
        },
        "benefit_models": benefit_models,
    })
    fit_audit = []
    for row, record in zip(parts["fit"], fit_records):
        item = {**row, "baseline": record["baseline"]}
        for layer in args.layers:
            for strength in args.strengths:
                field = intervention_field(layer, strength)
                if field in record.get("interventions", {}):
                    candidate = record["interventions"][field]
                    item[field] = candidate
                    item[f"OBSERVED_BENEFIT_L{layer}_A{strength:g}"] = (
                        outcome_value(row, candidate, is_correct)
                        - outcome_value(row, record["baseline"], is_correct)
                    )
        fit_audit.append(item)
    _write_jsonl(args.out / "fit_interventions.jsonl", fit_audit)

    # Stage 4: evaluate every gated candidate on validation; labels here select policy only.
    validation_path = args.out / "validation.jsonl"
    validation_cache = saved(validation_path)
    eligible_pairs = sorted({
        (spec["layer"], spec["strength"], spec["intervention_field"])
        for spec in candidate_specs
    })
    eligible_layers = sorted({layer for layer, _strength, _field in eligible_pairs})
    for row in tqdm(parts["validation"], desc=f"{args.dataset} validation"):
        row_id = str(row["id"])
        if row_id in validation_cache:
            continue
        baseline = runner.generate(row, max_new_tokens=generation_limit)
        states = collect_prompt_states(runner, row, eligible_layers) if eligible_layers else {}
        record = {**row, "baseline": baseline}
        for layer, strength, field in eligible_pairs:
            model = benefit_models[field]
            predicted = predict_benefit(states[layer], model)
            candidate = runner.generate(
                row, layer=layer, direction=full_probes[layer]["direction"],
                strength=strength, max_new_tokens=generation_limit,
            )
            record[field] = candidate
            record[benefit_field(layer, strength)] = predicted
        for spec in candidate_specs:
            layer, strength, quantile = (
                spec["layer"], spec["strength"], spec["gate_quantile"]
            )
            should_steer = (
                record[spec["benefit_field"]] > spec["gate_threshold"]
            )
            record[spec["gate_field"]] = bool(should_steer)
            record[spec["policy_field"]] = (
                record[spec["intervention_field"]] if should_steer else baseline
            )
        append(validation_path, record)
        validation_cache[row_id] = record

    validation_rows = list(validation_cache.values())
    baseline_validation = score_pairs(
        validation_rows, "baseline", "baseline",
        seed=args.seed, n_bootstrap=args.bootstrap_samples,
    )
    candidate_results = []
    for index, spec in enumerate(candidate_specs):
        stats = score_pairs(
            validation_rows, "baseline", spec["policy_field"],
            seed=args.seed + 17 * (index + 1),
            family_size=max(1, len(candidate_specs)),
            n_bootstrap=args.bootstrap_samples,
        )
        gate_rate = sum(bool(row[spec["gate_field"]]) for row in validation_rows) / len(validation_rows)
        candidate_results.append({**spec, **stats, "validation_gate_rate": gate_rate})

    if candidate_results:
        best = max(candidate_results, key=lambda item: (
            item["delta_mra"], item["delta_exact_match"],
            -item["validation_gate_rate"], -item["strength"],
        ))
        enabled = (
            best["delta_mra"] >= args.min_validation_gain
            and best["mra_delta_ci"][0] > 0.0
            and best["benefit_auc"] >= args.min_benefit_auc
        )
        reason = ("passed benefit-prediction and multiplicity-adjusted validation gates"
                  if enabled else
                  "insufficient benefit-prediction or validation evidence; deployment falls back to baseline")
    else:
        best, enabled = None, False
        reason = "no intervention-benefit predictor passed the fit-set ranking requirement"

    policy = {
        "enabled": enabled,
        "reason": reason,
        "fit_baseline_correctness": {
            "correct": sum(labels),
            "incorrect": len(labels) - sum(labels),
        },
        "benefit_predictors": benefit_diagnostics,
        "validation_baseline": {
            "exact_match": baseline_validation.get("baseline_exact_match"),
            "mra": baseline_validation.get("baseline_mra"),
        },
        "candidate_results": candidate_results,
        "best_candidate": best,
        "selection_rule": {
            "minimum_loo_benefit_auc": args.min_benefit_auc,
            "minimum_validation_gain": args.min_validation_gain,
            "adjusted_mra_ci_lower_bound": "strictly greater than zero",
            "multiple_comparison_family_size": len(candidate_specs),
        },
    }
    write_json(args.out / "policy.json", policy)

    # Stage 5: freeze the selected policy, then evaluate held-out examples once.
    heldout_path = args.out / "heldout.jsonl"
    heldout_cache = saved(heldout_path)
    for row in tqdm(parts["heldout"], desc=f"{args.dataset} heldout"):
        row_id = str(row["id"])
        if row_id in heldout_cache:
            continue
        baseline = runner.generate(row, max_new_tokens=generation_limit)
        candidate = baseline
        predicted = threshold = None
        should_steer = False
        if best is not None:
            layer, strength = int(best["layer"]), float(best["strength"])
            field = intervention_field(layer, strength)
            state = collect_prompt_states(runner, row, [layer])[layer]
            predicted = predict_benefit(state, benefit_models[field])
            threshold = float(best["gate_threshold"])
            should_steer = predicted > threshold
            if should_steer:
                candidate = runner.generate(
                    row, layer=layer, direction=full_probes[layer]["direction"],
                    strength=strength, max_new_tokens=generation_limit,
                )
        agent = candidate if enabled and should_steer else baseline
        record = {
            **row,
            "baseline": baseline,
            "candidate": candidate,
            "agent": agent,
            "predicted_benefit": predicted,
            "benefit_threshold": threshold,
            "steered": should_steer,
        }
        append(heldout_path, record)
        heldout_cache[row_id] = record

    heldout_rows = list(heldout_cache.values())
    candidate_stats = score_pairs(
        heldout_rows, "baseline", "candidate",
        seed=args.seed + 101, n_bootstrap=args.bootstrap_samples,
    )
    agent_stats = score_pairs(
        heldout_rows, "baseline", "agent",
        seed=args.seed + 202, n_bootstrap=args.bootstrap_samples,
    )
    gate_rate = sum(bool(row["steered"]) for row in heldout_rows) / len(heldout_rows)
    metrics = {
        "enabled": enabled,
        "baseline_vs_candidate": candidate_stats,
        "baseline_vs_agent": agent_stats,
        "candidate_gate_rate": gate_rate,
        "deployed_gate_rate": gate_rate if enabled else 0.0,
    }
    write_json(args.out / "metrics.json", metrics)
    print(json.dumps({"policy": policy, "metrics": metrics}, indent=2), flush=True)


if __name__ == "__main__":
    main()
