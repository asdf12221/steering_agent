"""Safe composition helpers; vectors may only be composed within one layer/space."""
from __future__ import annotations

import torch


def cosine_similarity(left: torch.Tensor, right: torch.Tensor) -> float:
    if left.shape != right.shape:
        raise ValueError(f"Vector shape mismatch: {tuple(left.shape)} vs {tuple(right.shape)}")
    a = left.float().reshape(-1)
    b = right.float().reshape(-1)
    denom = torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b)
    if denom <= 1e-12:
        return 0.0
    return float(torch.dot(a, b) / denom)


def compose_vectors(
    vectors: list[torch.Tensor],
    weights: list[float],
    preserve_norm: torch.Tensor | None = None,
) -> torch.Tensor:
    if not vectors or len(vectors) != len(weights):
        raise ValueError("vectors and weights must be non-empty and have equal lengths.")
    if any(vector.shape != vectors[0].shape for vector in vectors):
        raise ValueError("Cannot compose vectors from different dimensions or layer spaces.")
    if any(weight < 0 for weight in weights) or sum(weights) <= 0:
        raise ValueError("Composition weights must be non-negative and sum to a positive value.")
    total = float(sum(weights))
    combined = sum((vector.float() * (weight / total) for vector, weight in zip(vectors, weights)))
    if preserve_norm is not None:
        current = torch.linalg.vector_norm(combined)
        target = torch.linalg.vector_norm(preserve_norm.float())
        if current > 1e-12 and target > 1e-12:
            combined = combined * (target / current)
    return combined
