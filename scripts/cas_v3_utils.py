"""Utilities for cross-fitted, intervention-benefit-conditioned CAS v3."""
from __future__ import annotations

from typing import Sequence

import torch


def _as_matrix(states: Sequence[torch.Tensor] | torch.Tensor) -> torch.Tensor:
    x = (states.detach().float() if isinstance(states, torch.Tensor)
         else torch.stack([torch.as_tensor(state, dtype=torch.float32) for state in states]))
    if x.ndim != 2:
        raise ValueError("states must have shape [n_examples, hidden_size].")
    return x.cpu()


def fit_benefit_regressor(
    states: Sequence[torch.Tensor] | torch.Tensor,
    benefits: Sequence[float] | torch.Tensor,
    ridge: float = 1.0,
) -> dict[str, torch.Tensor] | None:
    """Fit dual-ridge regression from prompt states to paired intervention gain.

    The target is the per-example outcome difference (intervention minus
    baseline). The returned prediction is in the same units as that target.
    """
    x = _as_matrix(states)
    y = torch.as_tensor(benefits, dtype=torch.float32).reshape(-1).cpu()
    if x.shape[0] != y.numel():
        raise ValueError("states and benefits must have the same number of rows.")
    if ridge <= 0:
        raise ValueError("ridge must be positive.")
    if x.shape[0] < 3:
        return None

    row_norms = torch.linalg.vector_norm(x, dim=1).clamp_min(1e-8)
    activation_scale = torch.median(row_norms).clamp_min(1e-8)
    normalized = x / activation_scale
    center = normalized.mean(dim=0)
    centered = normalized - center
    target_mean = y.mean()
    centered_targets = y - target_mean

    gram = centered @ centered.T
    regularizer = torch.eye(gram.shape[0], dtype=gram.dtype)
    dual = torch.linalg.solve(gram + ridge * regularizer, centered_targets)
    weight = centered.T @ dual
    predictions = centered @ weight + target_mean
    return {
        "center": center.detach().cpu(),
        "weight": weight.detach().cpu(),
        "activation_scale": activation_scale.detach().cpu(),
        "target_mean": target_mean.detach().cpu(),
        "fit_predictions": predictions.detach().cpu(),
    }


def predict_benefit(state: torch.Tensor, model: dict[str, torch.Tensor]) -> float:
    """Predict the expected per-example outcome gain from steering."""
    x = torch.as_tensor(state, dtype=torch.float32).reshape(-1).cpu()
    normalized = x / model["activation_scale"].float()
    centered = normalized - model["center"].float()
    prediction = model["target_mean"].float() + torch.dot(
        centered, model["weight"].float()
    )
    return float(prediction.item())


def leave_one_out_benefit_predictions(
    states: Sequence[torch.Tensor] | torch.Tensor,
    benefits: Sequence[float] | torch.Tensor,
    ridge: float = 1.0,
) -> list[float] | None:
    """Cross-fitted benefit scores; each row is predicted without its own label."""
    x = _as_matrix(states)
    y = torch.as_tensor(benefits, dtype=torch.float32).reshape(-1).cpu()
    if x.shape[0] != y.numel():
        raise ValueError("states and benefits must have the same number of rows.")
    if x.shape[0] < 5:
        return None

    scores: list[float] = []
    for index in range(x.shape[0]):
        keep = torch.ones(x.shape[0], dtype=torch.bool)
        keep[index] = False
        model = fit_benefit_regressor(x[keep], y[keep], ridge)
        if model is None:
            return None
        scores.append(predict_benefit(x[index], model))
    return scores


def binary_auc(labels: Sequence[int], scores: Sequence[float]) -> float | None:
    """Pairwise AUC with half credit for ties."""
    if len(labels) != len(scores):
        raise ValueError("labels and scores must have equal lengths.")
    positive = [float(score) for label, score in zip(labels, scores) if int(label) == 1]
    negative = [float(score) for label, score in zip(labels, scores) if int(label) == 0]
    if not positive or not negative:
        return None
    wins = sum(
        1.0 if p > n else 0.5 if p == n else 0.0
        for p in positive for n in negative
    )
    return wins / (len(positive) * len(negative))


def benefit_auc(benefits: Sequence[float], scores: Sequence[float]) -> float | None:
    """AUC for ranking examples with positive observed intervention benefit."""
    if len(benefits) != len(scores):
        raise ValueError("benefits and scores must have equal lengths.")
    labels = [int(float(value) > 0.0) for value in benefits]
    return binary_auc(labels, scores)


def quantile_thresholds(
    scores: Sequence[float], quantiles: Sequence[float]
) -> dict[str, float]:
    """Build non-negative benefit thresholds from cross-fitted fit predictions."""
    values = torch.as_tensor(scores, dtype=torch.float32).reshape(-1)
    if values.numel() == 0:
        raise ValueError("At least one out-of-fold benefit score is required.")
    if not torch.isfinite(values).all():
        raise ValueError("Benefit scores must all be finite.")
    thresholds: dict[str, float] = {}
    for quantile in quantiles:
        q = float(quantile)
        if not 0.0 < q < 1.0:
            raise ValueError("Gate quantiles must be strictly between 0 and 1.")
        thresholds[f"{q:g}"] = max(0.0, float(torch.quantile(values, q).item()))
    return thresholds
