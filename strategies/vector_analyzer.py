"""Fit-only diagnostics for candidate vector quality and redundancy."""
from __future__ import annotations

from typing import Any

import torch

from strategies.vector_composition import cosine_similarity
from strategies.vector_diagnostics import diagnose_vector
from strategies.vector_strategies import Pair
from validation.vector_validator import validate_vector


def _quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return float(torch.tensor(values, dtype=torch.float32).quantile(q))


def analyze_vector(
    vector: torch.Tensor,
    pairs: list[Pair],
    *,
    seed: int = 0,
    bootstrap_samples: int = 64,
) -> dict[str, Any]:
    """Measure stability, projection separation and sensitivity on Fit examples."""
    report = dict(diagnose_vector(
        vector, pairs, seed=seed, bootstrap_samples=bootstrap_samples
    ))
    direction = vector.detach().float().reshape(-1)
    positive = torch.stack([p.detach().float().reshape(-1) for p, _ in pairs])
    negative = torch.stack([n.detach().float().reshape(-1) for _, n in pairs])
    differences = positive - negative

    positive_projection = positive @ direction
    negative_projection = negative @ direction
    pooled_std = torch.sqrt(
        (positive_projection.var(unbiased=False) + negative_projection.var(unbiased=False)) / 2.0
    ).clamp_min(1e-8)
    standardized_gap = float(
        (positive_projection.mean() - negative_projection.mean()) / pooled_std
    )
    pair_margins = differences @ direction

    loo_cosines: list[float] = []
    if len(differences) >= 3:
        total = differences.sum(dim=0)
        for index in range(len(differences)):
            estimate = (total - differences[index]) / (len(differences) - 1)
            denom = (
                torch.linalg.vector_norm(direction)
                * torch.linalg.vector_norm(estimate)
            ).clamp_min(1e-12)
            loo_cosines.append(float(torch.dot(direction, estimate) / denom))

    report.update({
        "standardized_projection_gap": standardized_gap,
        "pooled_projection_std": float(pooled_std),
        "positive_pair_projection_fraction": float((pair_margins > 0).float().mean()),
        "negative_pair_projection_fraction": float((pair_margins < 0).float().mean()),
        "leave_one_out_cosine_mean": (
            sum(loo_cosines) / len(loo_cosines) if loo_cosines else None
        ),
        "leave_one_out_cosine_p10": _quantile(loo_cosines, 0.10),
        "leave_one_out_cosine_min": min(loo_cosines) if loo_cosines else None,
        "loo_sample_count": len(loo_cosines),
        "analysis_source": "fit_only",
    })
    report["structural_validation"] = validate_vector(
        direction, expected_dim=positive.shape[1]
    )
    report["eligible"] = bool(
        report.get("eligible") and report["structural_validation"]["passed"]
    )
    return report


def analyze_vector_redundancy(
    vector_bank: dict[str, dict[int, torch.Tensor]],
) -> dict[str, dict[str, float]]:
    """Compare directions only within the same layer's representation space."""
    result: dict[str, dict[str, float]] = {}
    for layer in sorted({
        layer for method_bank in vector_bank.values() for layer in method_bank
    }):
        candidates = [
            (method, vectors[layer])
            for method, vectors in vector_bank.items() if layer in vectors
        ]
        layer_result: dict[str, float] = {}
        for index, (method, vector) in enumerate(candidates):
            for other_method, other_vector in candidates[index + 1:]:
                if vector.numel() != other_vector.numel():
                    continue
                layer_result[f"{method}::{other_method}"] = cosine_similarity(
                    vector, other_vector
                )
        result[str(layer)] = layer_result
    return result
