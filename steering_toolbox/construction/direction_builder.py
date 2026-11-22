"""Stable task-level direction fitting and resampling diagnostics."""
from __future__ import annotations

import random
from typing import Mapping

import torch

from ..estimators import CAAEstimator, RidgeDirectionEstimator


def _pool(states: torch.Tensor, pooling: str) -> torch.Tensor:
    if states.ndim == 2:
        return states
    if states.ndim != 3:
        raise ValueError("states must be [n, hidden] or [n, sequence, hidden].")
    if pooling == "last":
        return states[:, -1, :]
    if pooling == "mean":
        return states.mean(dim=1)
    raise ValueError("pooling must be last or mean.")


def build_caa_direction(positive_states, negative_states, *, pooling: str = "last") -> torch.Tensor:
    """Fit a CAA direction from positive/negative teacher-forced activations."""
    positive = torch.as_tensor(positive_states, dtype=torch.float32).detach().cpu()
    negative = torch.as_tensor(negative_states, dtype=torch.float32).detach().cpu()
    if positive.shape != negative.shape:
        raise ValueError("Positive and negative activation tensors must have identical shapes.")
    if positive.ndim not in {2, 3} or positive.shape[0] < 2:
        raise ValueError("CAA requires at least two pairs shaped [n, hidden] or [n, seq, hidden].")
    return CAAEstimator(pooling=pooling).fit(positive, negative).detach().cpu()


def build_labeled_direction(
    states,
    labels,
    *,
    method: str = "ridge",
    positive_label=1,
    negative_label=0,
    ridge: float = 1.0,
    pooling: str = "last",
    seed: int = 42,
) -> torch.Tensor:
    """Fit CAA or ridge direction from task activations and binary labels."""
    x = torch.as_tensor(states, dtype=torch.float32).detach().cpu()
    y = torch.as_tensor(labels).reshape(-1).cpu()
    if x.ndim not in {2, 3} or x.shape[0] != y.numel():
        raise ValueError("states and labels must align as [n, hidden] or [n, seq, hidden].")
    positive = y == positive_label
    negative = y == negative_label
    if not positive.any() or not negative.any():
        raise ValueError("Both positive_label and negative_label must be present.")
    if method == "caa":
        pos, neg = x[positive], x[negative]
        count = min(pos.shape[0], neg.shape[0])
        if count < 2:
            raise ValueError("CAA requires at least two examples per class.")
        rng = torch.Generator(device="cpu").manual_seed(seed)
        pos_idx = torch.randperm(pos.shape[0], generator=rng)[:count]
        neg_idx = torch.randperm(neg.shape[0], generator=rng)[:count]
        return build_caa_direction(pos[pos_idx], neg[neg_idx], pooling=pooling)
    if method == "ridge":
        if torch.unique(y).numel() != 2:
            raise ValueError("Ridge direction currently supports exactly two classes.")
        pooled = _pool(x, pooling)
        binary = (y == positive_label).float()
        return RidgeDirectionEstimator(ridge=ridge).fit(pooled, binary).detach().cpu()
    raise ValueError("method must be 'caa' or 'ridge'.")


def fit_caa_replicates(
    positive_states,
    negative_states,
    *,
    repeats: int = 5,
    sample_fraction: float = 0.8,
    seed: int = 42,
    pooling: str = "last",
) -> list[torch.Tensor]:
    """Fit CAA directions on seeded stratified subsamples of the fit split."""
    positive = torch.as_tensor(positive_states, dtype=torch.float32)
    negative = torch.as_tensor(negative_states, dtype=torch.float32)
    if positive.shape != negative.shape or positive.ndim not in {2, 3}:
        raise ValueError("Positive and negative states must have identical [n, hidden/sequence, hidden] shapes.")
    if repeats < 2 or not 0.5 <= sample_fraction <= 1.0:
        raise ValueError("repeats must be >=2 and sample_fraction must be in [0.5, 1].")
    count = max(2, int(positive.shape[0] * sample_fraction))
    if count > positive.shape[0]:
        raise ValueError("Not enough paired examples for the requested sample_fraction.")
    rng = random.Random(seed)
    directions = []
    for _ in range(repeats):
        indices = rng.sample(range(positive.shape[0]), count)
        index = torch.tensor(indices, dtype=torch.long)
        directions.append(build_caa_direction(
            positive.index_select(0, index),
            negative.index_select(0, index),
            pooling=pooling,
        ))
    return directions


def summarize_direction_stability(directions: list[torch.Tensor]) -> dict[str, float | int]:
    """Pairwise cosine stability across independently resampled fit directions."""
    if not directions:
        raise ValueError("At least one direction is required.")
    vectors = [torch.as_tensor(value, dtype=torch.float32).reshape(-1) for value in directions]
    dimension = vectors[0].numel()
    if any(value.numel() != dimension for value in vectors):
        raise ValueError("All direction vectors must have the same flattened dimension.")
    norms = [torch.linalg.vector_norm(value) for value in vectors]
    if any(not torch.isfinite(norm) or float(norm) < 1e-8 for norm in norms):
        raise ValueError("Direction stability is undefined for a zero/non-finite direction.")
    normalized = [value / norm for value, norm in zip(vectors, norms)]
    similarities = [
        float(torch.dot(normalized[i], normalized[j]))
        for i in range(len(normalized))
        for j in range(i + 1, len(normalized))
    ]
    if not similarities:
        similarities = [1.0]
    return {
        "n_replicates": len(vectors),
        "mean_pairwise_cosine": sum(similarities) / len(similarities),
        "min_pairwise_cosine": min(similarities),
        "std_pairwise_cosine": (
            float(torch.tensor(similarities).std(unbiased=False)) if len(similarities) > 1 else 0.0
        ),
    }
