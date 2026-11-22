"""Implemented direction estimators for contrastive activation pairs."""
from __future__ import annotations

from typing import Callable

import torch

Pair = tuple[torch.Tensor, torch.Tensor]


def _differences(pairs: list[Pair]) -> torch.Tensor:
    if not pairs:
        raise ValueError("At least one positive/negative activation pair is required.")
    return torch.stack([(positive.float() - negative.float()).reshape(-1) for positive, negative in pairs])


def mean_contrastive(pairs: list[Pair]) -> torch.Tensor:
    """Mean positive-minus-negative activation difference (existing baseline)."""
    return _differences(pairs).mean(dim=0)


def normalized_contrastive(pairs: list[Pair]) -> torch.Tensor:
    """Average unit-length pair differences, rescaled to the mean-difference norm."""
    diffs = _differences(pairs)
    mean = diffs.mean(dim=0)
    norms = torch.linalg.vector_norm(diffs, dim=1, keepdim=True).clamp_min(1e-12)
    direction = (diffs / norms).mean(dim=0)
    direction_norm = torch.linalg.vector_norm(direction)
    target_norm = torch.linalg.vector_norm(mean)
    if direction_norm <= 1e-12 or target_norm <= 1e-12:
        return mean
    return direction * (target_norm / direction_norm)


def pca_direction(pairs: list[Pair]) -> torch.Tensor:
    """First principal direction of pair differences, oriented toward their mean."""
    diffs = _differences(pairs)
    mean = diffs.mean(dim=0)
    if diffs.shape[0] < 2:
        return mean
    centered = diffs - mean
    _u, _s, vh = torch.linalg.svd(centered, full_matrices=False)
    direction = vh[0]
    if torch.dot(direction, mean) < 0:
        direction = -direction
    norm = torch.linalg.vector_norm(direction)
    mean_norm = torch.linalg.vector_norm(mean)
    if norm <= 1e-12 or mean_norm <= 1e-12:
        return mean
    return direction * (mean_norm / norm)


STRATEGIES: dict[str, Callable[[list[Pair]], torch.Tensor]] = {
    "mean_contrastive": mean_contrastive,
    "normalized_contrastive": normalized_contrastive,
    "pca_direction": pca_direction,
}


def build_direction(method: str, pairs: list[Pair]) -> torch.Tensor:
    try:
        builder = STRATEGIES[method]
    except KeyError as exc:
        raise ValueError(f"Unknown vector strategy {method!r}; choose from {sorted(STRATEGIES)}") from exc
    return builder(pairs)


def strategy_catalog() -> list[dict[str, str]]:
    return [
        {"name": "mean_contrastive", "status": "implemented", "description": "Mean positive-minus-negative activation difference."},
        {"name": "normalized_contrastive", "status": "implemented", "description": "Normalize each pair difference before averaging; preserve baseline direction scale."},
        {"name": "pca_direction", "status": "implemented_experimental", "description": "First principal direction of pair differences, oriented toward their mean."},
    ]
