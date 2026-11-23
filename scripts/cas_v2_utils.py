"""Small, testable utilities for correctness-conditioned activation steering."""
from __future__ import annotations
import math
import random
import re
from typing import Any, Sequence
import torch

_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")

def parse_number(value: Any) -> float | None:
    match = _NUMBER_RE.search(str(value).replace(",", ""))
    return float(match.group(0)) if match else None

def fit_correctness_probe(states: Sequence[torch.Tensor] | torch.Tensor,
                          labels: Sequence[int] | torch.Tensor,
                          ridge: float = 1.0) -> dict[str, torch.Tensor] | None:
    """Fit a dual ridge classifier; positive direction points toward correct states."""
    x = (states.detach().float() if isinstance(states, torch.Tensor)
         else torch.stack([torch.as_tensor(state, dtype=torch.float32) for state in states]))
    y = torch.as_tensor(labels, dtype=torch.float32).reshape(-1)
    if x.ndim != 2 or x.shape[0] != y.numel():
        raise ValueError("states must be [n, hidden_size] and align with labels.")
    if ridge <= 0:
        raise ValueError("ridge must be positive.")
    positives = int((y > 0.5).sum().item())
    negatives = int((y <= 0.5).sum().item())
    if positives < 2 or negatives < 2:
        return None
    row_norms = torch.linalg.vector_norm(x, dim=1).clamp_min(1e-8)
    activation_scale = torch.median(row_norms).clamp_min(1e-8)
    normalized = x / activation_scale
    center = normalized.mean(dim=0)
    centered = normalized - center
    centered_labels = y - y.mean()
    gram = centered @ centered.T
    regularizer = torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
    dual = torch.linalg.solve(gram + ridge * regularizer, centered_labels)
    weight = centered.T @ dual
    weight_norm = torch.linalg.vector_norm(weight)
    if not torch.isfinite(weight_norm) or float(weight_norm) < 1e-8:
        return None
    weight = weight / weight_norm
    fit_scores = centered @ weight
    return {
        "center": center.detach().cpu(),
        "weight": weight.detach().cpu(),
        "direction": (weight * activation_scale).detach().cpu(),
        "activation_scale": activation_scale.detach().cpu(),
        "fit_scores": fit_scores.detach().cpu(),
    }

def score_activation(state: torch.Tensor, probe: dict[str, torch.Tensor]) -> float:
    """Higher scores indicate a more correct-like prompt activation."""
    x = torch.as_tensor(state, dtype=torch.float32).reshape(-1)
    normalized = x / probe["activation_scale"].float()
    return float(torch.dot(normalized - probe["center"].float(),
                           probe["weight"].float()).item())

def leave_one_out_scores(states: Sequence[torch.Tensor] | torch.Tensor,
                         labels: Sequence[int] | torch.Tensor,
                         ridge: float = 1.0) -> list[float] | None:
    """Out-of-fold correctness scores used for a less optimistic gate threshold."""
    x = (states.detach().float() if isinstance(states, torch.Tensor)
         else torch.stack([torch.as_tensor(state, dtype=torch.float32) for state in states]))
    y = torch.as_tensor(labels, dtype=torch.float32).reshape(-1)
    if x.ndim != 2 or x.shape[0] != y.numel() or x.shape[0] < 5:
        return None
    scores = []
    for index in range(x.shape[0]):
        keep = torch.ones(x.shape[0], dtype=torch.bool)
        keep[index] = False
        probe = fit_correctness_probe(x[keep], y[keep], ridge)
        if probe is None:
            return None
        scores.append(score_activation(x[index], probe))
    return scores

def binary_auc(labels: Sequence[int], scores: Sequence[float]) -> float | None:
    if len(labels) != len(scores):
        raise ValueError("labels and scores must have equal lengths.")
    positive = [float(s) for y, s in zip(labels, scores) if int(y) == 1]
    negative = [float(s) for y, s in zip(labels, scores) if int(y) == 0]
    if not positive or not negative:
        return None
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0
               for p in positive for n in negative)
    return wins / (len(positive) * len(negative))

def mra_value(target: float, prediction: float | None) -> float:
    """VSI-style mean relative accuracy over relative-error tolerances 5..50%."""
    if prediction is None:
        return 0.0
    if math.isclose(target, 0.0, abs_tol=1e-12):
        return float(math.isclose(prediction, target, abs_tol=1e-8))
    relative_error = abs(prediction - target) / abs(target)
    return sum(relative_error <= threshold / 100.0 + 1e-12
               for threshold in range(5, 51, 5)) / 10.0

def _percentile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        raise ValueError("Cannot compute a percentile of an empty sequence.")
    position = min(max(q, 0.0), 1.0) * (len(sorted_values) - 1)
    low, high = int(math.floor(position)), int(math.ceil(position))
    if low == high:
        return float(sorted_values[low])
    weight = position - low
    return float(sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight)

def paired_bootstrap_ci(deltas: Sequence[float], *, alpha: float = 0.05,
                        family_size: int = 1, n_bootstrap: int = 5000,
                        seed: int = 42) -> tuple[float, float]:
    """Paired percentile CI; Bonferroni-adjusted when comparing many candidates."""
    values = [float(value) for value in deltas]
    if not values:
        raise ValueError("At least one paired delta is required.")
    if family_size < 1 or n_bootstrap < 100:
        raise ValueError("family_size must be positive and n_bootstrap at least 100.")
    rng = random.Random(seed)
    n = len(values)
    means = [sum(values[rng.randrange(n)] for _ in range(n)) / n
             for _ in range(n_bootstrap)]
    means.sort()
    adjusted_alpha = alpha / family_size
    return (_percentile(means, adjusted_alpha / 2.0),
            _percentile(means, 1.0 - adjusted_alpha / 2.0))

def mcnemar_exact_p(discordant_baseline_to_candidate: int,
                    discordant_candidate_to_baseline: int) -> float:
    """Two-sided exact McNemar p-value from discordant pair counts."""
    b, c = int(discordant_baseline_to_candidate), int(discordant_candidate_to_baseline)
    if b < 0 or c < 0:
        raise ValueError("Discordant counts cannot be negative.")
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)

def paired_stats(rows: Sequence[dict[str, Any]], baseline_field: str,
                 candidate_field: str, *, seed: int = 42,
                 family_size: int = 1, n_bootstrap: int = 5000) -> dict[str, Any]:
    """Paired exact-match/MRA comparison with CIs and correctness transitions."""
    if not rows:
        raise ValueError("Cannot compare an empty evaluation set.")
    base_exact, candidate_exact, base_mra, candidate_mra = [], [], [], []
    transitions = {"both_correct": 0, "regression": 0,
                   "improvement": 0, "both_wrong": 0}
    for row in rows:
        target = parse_number(row.get("answer", row.get("ground_truth")))
        base_prediction = parse_number(row.get(baseline_field))
        candidate_prediction = parse_number(row.get(candidate_field))
        if target is None:
            raise ValueError(f"Unparseable ground-truth answer in row {row.get('id')}.")
        base_ok = float(base_prediction is not None and
                        math.isclose(base_prediction, target, abs_tol=1e-8))
        candidate_ok = float(candidate_prediction is not None and
                             math.isclose(candidate_prediction, target, abs_tol=1e-8))
        base_exact.append(base_ok)
        candidate_exact.append(candidate_ok)
        base_mra.append(mra_value(target, base_prediction))
        candidate_mra.append(mra_value(target, candidate_prediction))
        if base_ok and candidate_ok:
            transitions["both_correct"] += 1
        elif base_ok:
            transitions["regression"] += 1
        elif candidate_ok:
            transitions["improvement"] += 1
        else:
            transitions["both_wrong"] += 1
    exact_deltas = [new - old for old, new in zip(base_exact, candidate_exact)]
    mra_deltas = [new - old for old, new in zip(base_mra, candidate_mra)]
    exact_ci = paired_bootstrap_ci(exact_deltas, family_size=family_size,
                                   n_bootstrap=n_bootstrap, seed=seed)
    mra_ci = paired_bootstrap_ci(mra_deltas, family_size=family_size,
                                 n_bootstrap=n_bootstrap, seed=seed + 1)
    return {
        "n": len(rows),
        "baseline_exact_match": sum(base_exact) / len(rows),
        "candidate_exact_match": sum(candidate_exact) / len(rows),
        "delta_exact_match": sum(exact_deltas) / len(rows),
        "exact_delta_ci": list(exact_ci),
        "baseline_mra": sum(base_mra) / len(rows),
        "candidate_mra": sum(candidate_mra) / len(rows),
        "delta_mra": sum(mra_deltas) / len(rows),
        "mra_delta_ci": list(mra_ci),
        "exact_transitions": transitions,
        "mcnemar_exact_p": mcnemar_exact_p(transitions["regression"],
                                            transitions["improvement"]),
    }
