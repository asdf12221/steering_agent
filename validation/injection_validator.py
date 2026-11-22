"""Preflight vector and causal-logit checks before parameter search."""
from __future__ import annotations

from typing import Any

from strategies.pair_construction import build_negative_answers
from validation.hook_validator import run_hook_contract_checks


def validate_injection_candidates(
    runner: Any,
    rows: list[dict[str, Any]],
    vector_bank: dict[str, dict[int, Any]],
    vector_diagnostics: dict[str, dict[str, dict[str, Any]]],
    negative_strategy: str,
    seed: int,
    strength: float,
    sample_limit: int = 4,
) -> dict[str, Any]:
    """Check hook mechanics and whether steering improves teacher-forced answer margin.

    This is a preflight on selection data only. It is not a final task metric and
    does not tune vector construction. The later selection stage still compares
    generation candidates on the full selection partition.
    """
    if not rows:
        raise ValueError("Injection validation requires selection examples.")
    hook_report = run_hook_contract_checks()
    if not hook_report["passed"]:
        raise RuntimeError(f"Steering hook contract failed: {hook_report}")
    if strength <= 0:
        raise ValueError("Injection validation reference strength must be positive.")

    samples = rows[:max(1, min(int(sample_limit), len(rows)))]
    baselines: list[tuple[dict[str, Any], str, str, float]] = []
    for index, row in enumerate(samples):
        target = float(row["answer"])
        negatives = build_negative_answers(
            target, None, strategy=negative_strategy, seed=seed + index, max_negatives=1
        )
        positive = str(int(target)) if target.is_integer() else f"{target:g}"
        negative = negatives[0]
        positive_score = runner.score_completion(row, positive)
        negative_score = runner.score_completion(row, negative)
        baselines.append((row, positive, negative, positive_score - negative_score))

    results = []
    passed = []
    for method, layer_vectors in vector_bank.items():
        for layer, vector in layer_vectors.items():
            diagnostic = vector_diagnostics.get(method, {}).get(str(layer), {})
            if not diagnostic.get("eligible", False):
                results.append({
                    "method": method, "layer": int(layer), "passed": False,
                    "reason": "vector_quality_gate_failed",
                })
                continue
            deltas = []
            for row, positive, negative, baseline_margin in baselines:
                positive_score = runner.score_completion(
                    row, positive, layer=int(layer), direction=vector, strength=strength
                )
                negative_score = runner.score_completion(
                    row, negative, layer=int(layer), direction=vector, strength=strength
                )
                steered_margin = positive_score - negative_score
                deltas.append(steered_margin - baseline_margin)
            mean_delta = sum(deltas) / len(deltas)
            positive_fraction = sum(value > 0 for value in deltas) / len(deltas)
            is_passed = mean_delta > 0.0 and positive_fraction >= 0.5
            result = {
                "method": method,
                "layer": int(layer),
                "passed": is_passed,
                "reference_strength": float(strength),
                "sample_count": len(deltas),
                "mean_delta_logprob_margin": mean_delta,
                "positive_delta_fraction": positive_fraction,
                "per_example_delta": deltas,
                "reason": "positive_target_margin_shift" if is_passed else "no_consistent_positive_margin_shift",
            }
            results.append(result)
            if is_passed:
                passed.append({"method": method, "layer": int(layer)})

    return {
        "passed": True,
        "hook_contract": hook_report,
        "reference_strength": float(strength),
        "sample_count": len(samples),
        "candidate_count": len(results),
        "passed_candidates": passed,
        "candidate_results": results,
        "note": (
            "A candidate passes only if its teacher-forced positive-vs-negative "
            "log-probability margin increases on the preflight selection examples. "
            "Final validation is not accessed."
        ),
    }


def select_preflight_eligible_candidates(
    report: dict[str, Any],
    diagnostics: dict[str, dict[str, dict[str, Any]]],
    policy: str = "strict",
) -> list[dict[str, Any]]:
    """Keep hard tensor/structure checks, optionally relax tiny-sample margin screening.

    strict: require a positive answer-margin screen.
    diagnostic: record a negative margin but still allow structurally valid
    directions into selection. This is useful for long-horizon *exploratory*
    campaigns where four margin examples can be a false-negative screen.
    """
    if policy not in {"strict", "diagnostic"}:
        raise ValueError("Preflight policy must be strict or diagnostic.")
    if not report.get("hook_contract", {}).get("passed"):
        raise RuntimeError("No candidate is admissible when hook-contract checks fail.")
    if policy == "strict":
        return list(report.get("passed_candidates", []))
    candidates: list[dict[str, Any]] = []
    for method, layers in diagnostics.items():
        for layer, result in layers.items():
            if result.get("eligible") and result.get("structural_validation", {}).get("passed"):
                candidates.append({"method": method, "layer": int(layer)})
    return sorted(candidates, key=lambda item: (item["method"], item["layer"]))
