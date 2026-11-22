"""CAS-v2-style pre-answer correctness probe.

Builds a steering direction from baseline-correct vs baseline-incorrect
pre-answer decoder states. It intentionally differs from answer-contrastive
probe_direction and requires both correctness classes in 50 fit examples.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch


def _states_matrix(states: Sequence[torch.Tensor] | torch.Tensor) -> torch.Tensor:
    if isinstance(states, torch.Tensor):
        matrix = states.detach().float()
    else:
        if not states:
            raise ValueError("Prompt states cannot be empty.")
        matrix = torch.stack([x.detach().float().reshape(-1) for x in states])
    if matrix.ndim != 2 or not bool(torch.isfinite(matrix).all()):
        raise ValueError("Expected a finite [examples, hidden_dim] prompt-state matrix.")
    return matrix.cpu()


def fit_correctness_probe(
    states: Sequence[torch.Tensor] | torch.Tensor,
    correctness: Sequence[int] | torch.Tensor,
    ridge: float = 1.0,
) -> dict[str, torch.Tensor] | None:
    x = _states_matrix(states)
    labels = torch.as_tensor(correctness, dtype=torch.float32).reshape(-1).cpu()
    if len(x) != len(labels) or not bool(torch.all((labels == 0) | (labels == 1))):
        raise ValueError("Correctness labels must be binary and match prompt-state examples.")
    if not math.isfinite(ridge) or ridge <= 0:
        raise ValueError("ridge must be finite and positive.")
    if int(labels.sum()) < 2 or int((1 - labels).sum()) < 2:
        return None
    scale = torch.linalg.vector_norm(x, dim=1).median().clamp_min(1e-8)
    normalized = x / scale
    center = normalized.mean(0)
    centered = normalized - center
    y = labels - labels.mean()
    gram = centered @ centered.T
    dual = torch.linalg.solve(
        gram + ridge * torch.eye(len(centered)), y
    )
    direction_unit = centered.T @ dual
    norm = torch.linalg.vector_norm(direction_unit)
    if not bool(torch.isfinite(norm)) or norm <= 1e-8:
        return None
    direction_unit = direction_unit / norm
    return {
        "center": center.detach(),
        "weight": direction_unit.detach(),
        "activation_scale": scale.detach(),
        "direction": (direction_unit * scale).detach(),
    }


def score_prompt_state(state: torch.Tensor, probe: dict[str, torch.Tensor]) -> float:
    value = state.detach().float().reshape(-1).cpu()
    normalized = value / probe["activation_scale"]
    return float(torch.dot(normalized - probe["center"], probe["weight"]))


def leave_one_out_scores(
    states: Sequence[torch.Tensor] | torch.Tensor,
    labels: Sequence[int] | torch.Tensor,
    ridge: float = 1.0,
) -> list[float] | None:
    x = _states_matrix(states)
    y = torch.as_tensor(labels, dtype=torch.float32).reshape(-1)
    if len(x) != len(y) or len(x) < 6:
        return None
    scores = []
    for i in range(len(x)):
        mask = torch.ones(len(x), dtype=torch.bool)
        mask[i] = False
        probe = fit_correctness_probe(x[mask], y[mask], ridge)
        if probe is None:
            return None
        scores.append(score_prompt_state(x[i], probe))
    return scores


def binary_auc(labels: list[int], scores: list[float]) -> float | None:
    pos = [v for label, v in zip(labels, scores) if int(label) == 1]
    neg = [v for label, v in zip(labels, scores) if int(label) == 0]
    if not pos or not neg:
        return None
    return sum(float(a > b) + 0.5 * float(a == b) for a in pos for b in neg) / (len(pos) * len(neg))


def quantile_threshold(values: list[float], quantile: float = 0.75) -> float:
    if not values or not 0 < quantile < 1:
        raise ValueError("Need values and a quantile strictly between 0 and 1.")
    return float(torch.tensor(values, dtype=torch.float32).quantile(quantile))
