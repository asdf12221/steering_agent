#!/usr/bin/env python3
"""Outcome-conditioned, instance-gated CAS for Qwen3-VL counting benchmarks.

Unlike v1, this script learns its direction from pre-answer prompt states
labelled by baseline correctness. It never contrasts two numeric answer tokens.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm

from cas_v2_utils import (
    binary_auc,
    fit_correctness_probe,
    leave_one_out_scores,
    paired_stats,
    parse_number,
    score_activation,
)
from run_counting_full import FullRunner, append, saved, split, write_json
from run_counting_pilot import LAYERS, MAX_NEW_TOKENS, image_records
from run_vsi import load_rows


def first_hidden(output: Any) -> torch.Tensor:
    return output[0] if isinstance(output, (tuple, list)) else output


def collect_prompt_states(runner: FullRunner, row: dict[str, Any],
                          layers: tuple[int, ...] | list[int]) -> dict[int, torch.Tensor]:
    """Capture the final user-prompt token before any answer token is supplied."""
    captured: dict[int, torch.Tensor] = {}
    handles = []

    def make_hook(layer: int):
        def hook(_module, _inputs, output):
            hidden = first_hidden(output)
            captured[layer] = hidden[0, -1, :].detach().float().cpu()
            return output
        return hook

    for layer in layers:
        handles.append(runner.decoder_layers[layer].register_forward_hook(make_hook(layer)))
    try:
        inputs = runner.make_inputs(row)
        with torch.inference_mode():
            try:
                runner.model(**inputs, use_cache=False, logits_to_keep=1)
            except TypeError:
                runner.model(**inputs, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()

    missing = set(layers) - set(captured)
    if missing:
        raise RuntimeError(f"Prompt-state hooks did not fire for layers {sorted(missing)}")
    return captured


def load_dataset(dataset: str, data_root: Path):
    vsi_root = data_root / "VSI-Bench"
    if dataset == "vsi":
        source = vsi_root / "test.jsonl"
        rows = [
            {**row, "id": str(row["id"]), "source_group": row["video"]}
            for row in load_rows(source, "object_counting")
        ]
        missing = [
            row["video"] for row in rows
            if not (vsi_root / "videos" / row["video"]).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"Missing {len(missing)} VSI videos; first: {missing[0]}"
            )
        return rows, {}, source, vsi_root

    source = data_root / "CV-Bench/test_2d.parquet"
    rows, images = [], {}
    parent: dict[str, str] = {}

    def find(key: str) -> str:
        parent.setdefault(key, key)
        if parent[key] != key:
            parent[key] = find(parent[key])
        return parent[key]

    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    hash_to_group: dict[str, str] = {}
    for row, image in image_records(source, is_cv=True):
        image_hash = row["image_id"]
        group = row["source_group"]
        if image_hash in hash_to_group:
            union(group, hash_to_group[image_hash])
        else:
            hash_to_group[image_hash] = group
        rows.append(row)
        images[image_hash] = image
    for row in rows:
        row["source_group"] = find(row["source_group"])
    return rows, images, source, vsi_root


def candidate_field(layer: int, alpha: float, quantile: float) -> str:
    return f"DYN_L{layer}_A{alpha:g}_Q{quantile:g}"


def main(*, datasets=("vsi", "cv"), dataset_loader=load_dataset,
         runner_factory=FullRunner, score_pairs=paired_stats, is_correct=None,
         task_protocol=None, splitter=split, generation_limit=MAX_NEW_TOKENS) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=datasets, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--layers", type=int, nargs="+", default=list(LAYERS))
    parser.add_argument("--strengths", type=float, nargs="+", default=[0.05, 0.1])
    parser.add_argument("--gate-quantiles", type=float, nargs="+", default=[0.5, 0.75])
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--min-probe-auc", type=float, default=0.55)
    parser.add_argument("--min-validation-gain", type=float, default=0.01)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    args = parser.parse_args()

    if not 0.0 < args.min_probe_auc <= 1.0:
        raise ValueError("--min-probe-auc must be in (0, 1].")
    if any(not 0.0 < q < 1.0 for q in args.gate_quantiles):
        raise ValueError("Every gate quantile must be between 0 and 1.")
    if any(alpha <= 0 for alpha in args.strengths):
        raise ValueError("Every steering strength must be positive.")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rows, images, source, vsi_root = dataset_loader(args.dataset, args.data_root)
    parts = splitter(rows, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    protocol = {
        "dataset": args.dataset,
        "source": str(source),
        "model": args.model,
        "seed": args.seed,
        "split": {key: len(value) for key, value in parts.items()},
        "layers": args.layers,
        "relative_strengths": args.strengths,
        "gate_quantiles": args.gate_quantiles,
        "ridge": args.ridge,
        "min_probe_auc": args.min_probe_auc,
        "min_validation_gain": args.min_validation_gain,
        "bootstrap_samples": args.bootstrap_samples,
        "direction_method": "ridge probe on pre-answer prompt states labelled by baseline exact correctness",
        "activation_site": "language decoder layer output, final user-prompt token, before answer tokens",
        "direction_sign": "toward baseline-correct fit examples",
        "gate": "steer only if out-of-fold-calibrated correctness score is below its fit quantile",
        "strength_units": "fraction of median fit prompt-state L2 norm along a unit direction",
        "selection": "Bonferroni-adjusted paired bootstrap CI lower bound > 0 and minimum observed MRA gain",
        "grouping": "whole source_group assigned to one split",
        "choices_shown": False,
    }
    if task_protocol is not None:
        protocol.update(task_protocol)
    protocol_path = args.out / "protocol.json"
    split_path = args.out / "split.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise RuntimeError("Existing protocol differs; use a new output directory.")
    if split_path.exists() and json.loads(split_path.read_text()) != parts:
        raise RuntimeError("Existing split differs; use a new output directory.")
    write_json(protocol_path, protocol)
    write_json(split_path, parts)

    runner = runner_factory(args.model, vsi_root / "videos")
    runner.images = images

    fit_cache = args.out / "fit_states"
    fit_cache.mkdir(exist_ok=True)
    fit_records = []
    for index, row in enumerate(tqdm(parts["fit"], desc=f"{args.dataset} fit"), 1):
        cache_path = fit_cache / f"{index:03d}.pt"
        if cache_path.exists():
            record = torch.load(cache_path, map_location="cpu", weights_only=True)
            if record["id"] != row["id"]:
                raise RuntimeError(f"Fit cache mismatch at {cache_path}")
        else:
            baseline = runner.generate(row, max_new_tokens=generation_limit)
            if is_correct is None:
                prediction = parse_number(baseline)
                target = float(row["answer"])
                label = int(prediction is not None and abs(prediction - target) < 1e-8)
            else:
                label = int(is_correct(baseline, row))
            states = collect_prompt_states(runner, row, args.layers)
            record = {"id": row["id"], "baseline": baseline,
                      "label": label, "states": states}
            temp = cache_path.with_suffix(".tmp")
            torch.save(record, temp)
            temp.replace(cache_path)
        fit_records.append(record)

    labels = [int(record["label"]) for record in fit_records]
    probes: dict[int, dict[str, Any]] = {}
    for layer in args.layers:
        states = [record["states"][layer] for record in fit_records]
        probe = fit_correctness_probe(states, labels, args.ridge)
        if probe is None:
            continue
        oof_scores = leave_one_out_scores(states, labels, args.ridge)
        if oof_scores is None:
            continue
        auc = binary_auc(labels, oof_scores)
        if auc is None:
            continue
        probe["loo_scores"] = torch.tensor(oof_scores, dtype=torch.float32)
        probe["loo_auc"] = float(auc)
        probe["thresholds"] = {
            str(q): float(torch.quantile(probe["loo_scores"], q).item())
            for q in args.gate_quantiles
        }
        probe["eligible"] = bool(auc >= args.min_probe_auc)
        probes[layer] = probe

    torch.save(probes, args.out / "probes.pt")
    eligible_layers = [layer for layer, probe in probes.items() if probe["eligible"]]
    candidate_specs = [
        {
            "layer": layer,
            "strength": alpha,
            "gate_quantile": quantile,
            "field": candidate_field(layer, alpha, quantile),
            "probe_loo_auc": probes[layer]["loo_auc"],
            "gate_threshold": probes[layer]["thresholds"][str(quantile)],
        }
        for layer in eligible_layers
        for quantile in args.gate_quantiles
        for alpha in args.strengths
    ]

    validation_path = args.out / "validation.jsonl"
    validation = saved(validation_path)
    for row in tqdm(parts["validation"], desc=f"{args.dataset} validation"):
        row_id = str(row["id"])
        if row_id in validation:
            continue
        baseline = runner.generate(row, max_new_tokens=generation_limit)
        states = collect_prompt_states(runner, row, eligible_layers) if eligible_layers else {}
        record = {**row, "baseline": baseline}
        steered_cache: dict[tuple[int, float], str] = {}
        for layer in eligible_layers:
            probe = probes[layer]
            score = score_activation(states[layer], probe)
            record[f"probe_score_L{layer}"] = score
            for quantile in args.gate_quantiles:
                threshold = probe["thresholds"][str(quantile)]
                should_steer = score <= threshold
                for alpha in args.strengths:
                    field = candidate_field(layer, alpha, quantile)
                    if should_steer:
                        cache_key = (layer, alpha)
                        if cache_key not in steered_cache:
                            steered_cache[cache_key] = runner.generate(
                                row, layer=layer, direction=probe["direction"],
                                strength=alpha, max_new_tokens=generation_limit,
                            )
                        record[field] = steered_cache[cache_key]
                    else:
                        record[field] = baseline
                    record[f"GATE_L{layer}_Q{quantile:g}"] = bool(should_steer)
        append(validation_path, record)
        validation[row_id] = record

    validation_rows = list(validation.values())
    candidate_results = []
    for index, spec in enumerate(candidate_specs):
        stats = score_pairs(
            validation_rows, "baseline", spec["field"],
            seed=args.seed + index * 17,
            family_size=max(1, len(candidate_specs)),
            n_bootstrap=args.bootstrap_samples,
        )
        candidate_results.append({**spec, **stats})

    baseline_validation_stats = score_pairs(
        validation_rows, "baseline", "baseline",
        seed=args.seed, n_bootstrap=args.bootstrap_samples,
    )
    if candidate_results:
        best = max(candidate_results, key=lambda item: (
            item["delta_mra"], item["delta_exact_match"], -item["strength"]
        ))
        enabled = (
            best["delta_mra"] >= args.min_validation_gain
            and best["mra_delta_ci"][0] > 0.0
            and best["probe_loo_auc"] >= args.min_probe_auc
        )
        reason = ("passed multiplicity-adjusted validation gate" if enabled else
                  "insufficient validation evidence; deployment policy falls back to baseline")
    else:
        best = None
        enabled = False
        reason = "no layer produced a correctness probe above the minimum LOO AUC"

    policy = {
        "enabled": enabled,
        "reason": reason,
        "fit_label_counts": {"correct": sum(labels), "incorrect": len(labels) - sum(labels)},
        "validation_baseline": {
            "exact_match": baseline_validation_stats["baseline_exact_match"],
            "mra": baseline_validation_stats["baseline_mra"],
        },
        "probe_diagnostics": {
            str(layer): {
                "loo_auc": probe["loo_auc"],
                "eligible": probe["eligible"],
                "gate_thresholds": probe["thresholds"],
            }
            for layer, probe in probes.items()
        },
        "candidate_results": candidate_results,
        "best_candidate": best,
        "selection_rule": {
            "minimum_mra_gain": args.min_validation_gain,
            "adjusted_mra_ci_lower_bound": "strictly greater than zero",
            "multiple_comparison_family_size": len(candidate_specs),
        },
    }
    write_json(args.out / "policy.json", policy)

    heldout_path = args.out / "heldout.jsonl"
    heldout = saved(heldout_path)
    for row in tqdm(parts["heldout"], desc=f"{args.dataset} heldout"):
        row_id = str(row["id"])
        if row_id in heldout:
            continue
        baseline = runner.generate(row, max_new_tokens=generation_limit)
        candidate = baseline
        gate_score = None
        gate_threshold = None
        steered = False
        if best is not None:
            layer = int(best["layer"])
            probe = probes[layer]
            state = collect_prompt_states(runner, row, [layer])[layer]
            gate_score = score_activation(state, probe)
            gate_threshold = float(best["gate_threshold"])
            steered = gate_score <= gate_threshold
            if steered:
                candidate = runner.generate(
                    row, layer=layer, direction=probe["direction"],
                    strength=float(best["strength"]), max_new_tokens=generation_limit,
                )
        agent = candidate if enabled else baseline
        record = {
            **row,
            "baseline": baseline,
            "candidate": candidate,
            "agent": agent,
            "probe_score": gate_score,
            "gate_threshold": gate_threshold,
            "steered": steered,
        }
        append(heldout_path, record)
        heldout[row_id] = record

    heldout_rows = list(heldout.values())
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
