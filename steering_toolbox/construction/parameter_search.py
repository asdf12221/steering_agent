"""Parameter-selection-only grid search for a single frozen Steering Policy."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import torch


@dataclass
class SteeringCandidate:
    method: str
    layer: int
    target: str
    strength: float
    vector: torch.Tensor

    def __post_init__(self):
        if not self.method or not self.target:
            raise ValueError("Candidate method and target are required.")
        if not math.isfinite(self.strength) or self.strength <= 0:
            raise ValueError("Candidate strength must be finite and positive.")
        if self.vector.ndim not in {1, 2}:
            raise ValueError("Candidate vector must be [hidden] or [sequence, hidden].")


@dataclass
class GridSearchResult:
    enabled: bool
    reason: str
    baseline_mean: float
    best_candidate: SteeringCandidate | None
    candidate_results: list[dict[str, Any]]
    n_selection: int
    metric_name: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "reason": self.reason,
            "baseline_mean": self.baseline_mean,
            "n_selection": self.n_selection,
            "metric_name": self.metric_name,
            "best_candidate": (
                {
                    "method": self.best_candidate.method,
                    "layer": self.best_candidate.layer,
                    "target": self.best_candidate.target,
                    "strength": self.best_candidate.strength,
                } if self.best_candidate is not None else None
            ),
            "candidate_results": self.candidate_results,
        }


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    position = q * (len(ordered) - 1)
    low = int(position)
    high = min(len(ordered) - 1, low + (1 if position > low else 0))
    if low == high:
        return ordered[low]
    fraction = position - low
    return ordered[low] * (1.0 - fraction) + ordered[high] * fraction


def paired_bootstrap_ci(
    deltas: Sequence[float],
    *,
    alpha: float = 0.05,
    family_size: int = 1,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    if not deltas:
        raise ValueError("At least one paired delta is required.")
    if not all(math.isfinite(float(value)) for value in deltas):
        raise ValueError("Paired deltas must all be finite.")
    if not 0 < alpha < 1 or family_size < 1 or n_bootstrap < 100:
        raise ValueError("Invalid bootstrap settings.")
    adjusted_alpha = alpha / family_size
    rng = random.Random(seed)
    n = len(deltas)
    means = [
        sum(float(deltas[rng.randrange(n)]) for _ in range(n)) / n
        for _ in range(n_bootstrap)
    ]
    return (
        _percentile(means, adjusted_alpha / 2),
        _percentile(means, 1 - adjusted_alpha / 2),
    )


def grid_search_frozen_policy(
    directions_by_layer: Mapping[int, torch.Tensor],
    target_by_layer: Mapping[int, str],
    strengths: Sequence[float],
    selection_records: Sequence[Any],
    selection_baseline_scores: Sequence[float],
    evaluate_candidate: Callable[[SteeringCandidate, Sequence[Any]], Sequence[float]],
    *,
    method: str = "caa",
    metric_name: str = "score",
    min_selection_gain: float = 0.0,
    n_bootstrap: int = 2000,
    seed: int = 42,
    require_positive_ci: bool = True,
) -> GridSearchResult:
    """Select method/layer/strength using selection only; never sees held-out data.

    evaluate_candidate must return one metric value per selection record, in
    the same order as selection_baseline_scores. Higher values are assumed better.
    """
    if not selection_records:
        raise ValueError("Parameter-selection split cannot be empty.")
    baseline = [float(value) for value in selection_baseline_scores]
    if len(baseline) != len(selection_records):
        raise ValueError("selection_baseline_scores must align one-to-one with selection_records.")
    if not all(torch.isfinite(torch.tensor(value)) for value in baseline):
        raise ValueError("Baseline selection scores must be finite.")
    if not strengths or any(not math.isfinite(float(value)) or float(value) <= 0 for value in strengths):
        raise ValueError("Provide positive steering strengths.")
    layers = sorted(directions_by_layer)
    if not layers:
        raise ValueError("No fitted directions were supplied.")
    missing_targets = sorted(set(layers) - set(target_by_layer))
    if missing_targets:
        raise ValueError(f"Missing target module paths for layers: {missing_targets}.")

    candidates = [
        SteeringCandidate(
            method=method,
            layer=int(layer),
            target=target_by_layer[layer],
            strength=float(strength),
            vector=torch.as_tensor(directions_by_layer[layer]).detach().cpu(),
        )
        for layer in layers for strength in strengths
    ]
    results = []
    family_size = len(candidates)
    for index, candidate in enumerate(candidates):
        scores = [float(value) for value in evaluate_candidate(candidate, selection_records)]
        if len(scores) != len(baseline):
            raise ValueError(
                f"Candidate {candidate.layer}/{candidate.strength} returned {len(scores)} "
                f"scores for {len(baseline)} selection rows."
            )
        if not all(torch.isfinite(torch.tensor(value)) for value in scores):
            raise ValueError("Candidate selection scores must all be finite.")
        deltas = [new - old for new, old in zip(scores, baseline)]
        ci = paired_bootstrap_ci(
            deltas, family_size=family_size, n_bootstrap=n_bootstrap,
            seed=seed + index * 31,
        )
        results.append({
            "method": candidate.method,
            "layer": candidate.layer,
            "target": candidate.target,
            "strength": candidate.strength,
            "baseline_mean": sum(baseline) / len(baseline),
            "candidate_mean": sum(scores) / len(scores),
            "mean_delta": sum(deltas) / len(deltas),
            "delta_ci": list(ci),
            "improved": sum(value > 0 for value in deltas),
            "regressed": sum(value < 0 for value in deltas),
            "unchanged": sum(value == 0 for value in deltas),
        })

    eligible_indices = [
        index for index, result in enumerate(results)
        if result["mean_delta"] >= min_selection_gain
        and (not require_positive_ci or result["delta_ci"][0] > 0.0)
    ]
    selection_pool = eligible_indices or list(range(len(results)))
    best_index = max(
        selection_pool,
        key=lambda index: (
            results[index]["mean_delta"],
            -results[index]["strength"],
            -results[index]["layer"],
        ),
    )
    best = candidates[best_index]
    best_result = results[best_index]
    enabled = best_index in eligible_indices
    reason = (
        "selected candidate passed the selection gain and confidence-bound requirements"
        if enabled else
        "no candidate passed the selection acceptance rule; deploy the baseline"
    )
    return GridSearchResult(
        enabled=bool(enabled),
        reason=reason,
        baseline_mean=sum(baseline) / len(baseline),
        best_candidate=best,
        candidate_results=results,
        n_selection=len(selection_records),
        metric_name=metric_name,
    )
