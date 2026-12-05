"""Cross-fitted margin matrices and non-negative simplex weight learning."""
from __future__ import annotations

import math
import random
from typing import Any, Sequence

import torch
import torch.nn.functional as F


def make_oof_folds(
    n_samples: int,
    n_splits: int = 5,
    seed: int = 42,
    groups: Sequence[Any] | None = None,
) -> list[int]:
    """Return one held-out fold ID per sample; groups never cross folds."""
    if n_samples < 2 or n_splits < 2 or n_splits > n_samples:
        raise ValueError("Require 2 <= n_splits <= n_samples.")
    rng = random.Random(seed)
    fold_ids = [-1] * n_samples
    if groups is None:
        indices = list(range(n_samples))
        rng.shuffle(indices)
        for position, index in enumerate(indices):
            fold_ids[index] = position % n_splits
        return fold_ids

    if len(groups) != n_samples:
        raise ValueError("groups must have one value per sample.")
    grouped: dict[str, list[int]] = {}
    for index, group in enumerate(groups):
        grouped.setdefault(str(group), []).append(index)
    if len(grouped) < n_splits:
        raise ValueError("There are fewer distinct groups than requested OOF folds.")
    items = list(grouped.items())
    rng.shuffle(items)
    items.sort(key=lambda item: len(item[1]), reverse=True)
    fold_sizes = [0] * n_splits
    for _group, indices in items:
        target_fold = min(range(n_splits), key=lambda value: (fold_sizes[value], value))
        for index in indices:
            fold_ids[index] = target_fold
        fold_sizes[target_fold] += len(indices)
    return fold_ids


def build_oof_margin_matrix(
    sample_ids: Sequence[str],
    fold_ids: Sequence[int],
    baseline_margins: Sequence[float],
    atom_margins: dict[str, Sequence[float]],
) -> dict[str, Any]:
    """Convert out-of-fold teacher-forced margins into per-atom improvements."""
    n = len(sample_ids)
    if n == 0 or len(fold_ids) != n or len(baseline_margins) != n:
        raise ValueError("sample_ids, fold_ids, and baseline_margins must have equal non-zero length.")
    atom_names = sorted(atom_margins)
    if not atom_names:
        raise ValueError("At least one OOF atom margin series is required.")
    baseline = torch.tensor(list(baseline_margins), dtype=torch.float64)
    columns = []
    for name in atom_names:
        values = atom_margins[name]
        if len(values) != n:
            raise ValueError(f"Atom {name} has {len(values)} margins; expected {n}.")
        atom = torch.tensor(list(values), dtype=torch.float64)
        if not torch.isfinite(atom).all():
            raise ValueError(f"Atom {name} contains missing or non-finite OOF margins.")
        columns.append(atom - baseline)
    if not torch.isfinite(baseline).all():
        raise ValueError("Baseline margins contain non-finite values.")
    matrix = torch.stack(columns, dim=1).float()
    return {
        "sample_ids": [str(value) for value in sample_ids],
        "fold_ids": [int(value) for value in fold_ids],
        "atom_names": atom_names,
        "baseline_margins": baseline.float(),
        "margin_improvements": matrix,
    }


def _fit_simplex(
    matrix: torch.Tensor,
    correct_mask: torch.Tensor,
    regularization: float,
    temperature: float,
    max_iter: int,
) -> tuple[torch.Tensor, float]:
    n_atoms = matrix.shape[1]
    if n_atoms == 1:
        return torch.ones(1, dtype=torch.float32), 0.0
    logits = torch.zeros(n_atoms, dtype=torch.float32, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [logits], lr=0.5, max_iter=max_iter, line_search_fn="strong_wolfe"
    )

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        weights = torch.softmax(logits, dim=0)
        gains = matrix @ weights
        loss = F.softplus(-gains / temperature).mean()
        if bool(correct_mask.any()):
            # Correct baseline examples are a guardrail against harmful steering.
            loss = loss + 0.5 * F.relu(-gains[correct_mask]).pow(2).mean()
        loss = loss + regularization * torch.sum(weights.pow(2))
        loss.backward()
        return loss

    optimizer.step(closure)
    weights = torch.softmax(logits.detach(), dim=0)
    if not torch.isfinite(weights).all():
        raise RuntimeError("Simplex optimizer produced non-finite weights.")
    return weights, float(closure().detach())


def learn_simplex_weights(
    margin_improvements: torch.Tensor,
    correct_mask: Sequence[bool] | torch.Tensor | None = None,
    fold_ids: Sequence[int] | None = None,
    regularization: float = 0.1,
    temperature: float = 0.1,
    max_iter: int = 120,
) -> dict[str, Any]:
    """Fit simplex weights to OOF improvements and report fold stability."""
    matrix = torch.as_tensor(margin_improvements, dtype=torch.float32)
    if matrix.ndim != 2 or matrix.shape[0] < 2 or matrix.shape[1] < 1:
        raise ValueError("margin_improvements must have shape [n>=2, k>=1].")
    if not torch.isfinite(matrix).all():
        raise ValueError("margin_improvements must be finite.")
    if regularization < 0 or not math.isfinite(regularization):
        raise ValueError("regularization must be finite and non-negative.")
    if temperature <= 0 or not math.isfinite(temperature) or max_iter < 1:
        raise ValueError("temperature and max_iter must be positive.")
    n = matrix.shape[0]
    guard = (
        torch.zeros(n, dtype=torch.bool)
        if correct_mask is None
        else torch.as_tensor(correct_mask, dtype=torch.bool)
    )
    if guard.numel() != n:
        raise ValueError("correct_mask must have one value per OOF row.")

    weights, objective = _fit_simplex(matrix, guard, regularization, temperature, max_iter)
    fold_weights: dict[str, list[float]] = {}
    if fold_ids is not None:
        if len(fold_ids) != n:
            raise ValueError("fold_ids must have one value per OOF row.")
        for fold in sorted(set(int(value) for value in fold_ids)):
            train = torch.tensor([int(value) != fold for value in fold_ids], dtype=torch.bool)
            if int(train.sum()) < 2:
                continue
            local, _ = _fit_simplex(
                matrix[train], guard[train], regularization, temperature, max_iter
            )
            fold_weights[str(fold)] = [float(value) for value in local]

    if fold_weights:
        fold_tensor = torch.tensor(list(fold_weights.values()), dtype=torch.float32)
        std = fold_tensor.std(dim=0, unbiased=False)
        mean_fold_cosine = float(torch.nn.functional.cosine_similarity(
            fold_tensor, weights.unsqueeze(0).expand_as(fold_tensor), dim=1
        ).mean())
    else:
        std = torch.zeros_like(weights)
        mean_fold_cosine = None

    return {
        "weights": [float(value) for value in weights],
        "objective": objective,
        "regularization": float(regularization),
        "temperature": float(temperature),
        "n_samples": int(n),
        "n_atoms": int(matrix.shape[1]),
        "correct_guard_count": int(guard.sum()),
        "fold_weights": fold_weights,
        "weight_std": [float(value) for value in std],
        "mean_fold_cosine_to_full": mean_fold_cosine,
        "signal_available": bool(float(matrix.abs().max()) > 1e-8),
    }
