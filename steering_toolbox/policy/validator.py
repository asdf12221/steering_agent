"""Paired held-out reporting; this module never reselects or mutates a policy."""
from __future__ import annotations

from typing import Sequence, Any

import math
import random
from .frozen_policy import FrozenSteeringPolicy


def paired_score_report(
    baseline_scores: Sequence[float],
    steered_scores: Sequence[float],
    *,
    n_bootstrap: int = 5000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    if not baseline_scores or len(baseline_scores) != len(steered_scores):
        raise ValueError("Baseline and steered scores must be non-empty and paired.")
    baseline = [float(value) for value in baseline_scores]
    steered = [float(value) for value in steered_scores]
    if not all(math.isfinite(value) for value in baseline + steered):
        raise ValueError("All paired scores must be finite.")
    deltas = [new - old for new, old in zip(steered, baseline)]
    if not 0 < alpha < 1 or n_bootstrap < 100:
        raise ValueError("alpha must be in (0, 1) and n_bootstrap at least 100.")
    rng = random.Random(seed)
    n = len(deltas)
    bootstrap_means = sorted(
        sum(deltas[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(n_bootstrap)
    )
    def percentile(q: float) -> float:
        position = q * (n_bootstrap - 1)
        low = int(position)
        high = min(n_bootstrap - 1, low + (1 if position > low else 0))
        fraction = position - low
        return bootstrap_means[low] * (1.0 - fraction) + bootstrap_means[high] * fraction
    ci = [percentile(alpha / 2), percentile(1.0 - alpha / 2)]
    return {
        "n": len(deltas),
        "baseline_mean": sum(baseline) / len(baseline),
        "steered_mean": sum(steered) / len(steered),
        "mean_delta": sum(deltas) / len(deltas),
        "delta_ci": list(ci),
        "improved": sum(value > 0 for value in deltas),
        "regressed": sum(value < 0 for value in deltas),
        "unchanged": sum(value == 0 for value in deltas),
    }


def validate_frozen_policy(
    policy: FrozenSteeringPolicy,
    baseline_scores: Sequence[float],
    steered_scores: Sequence[float],
    *,
    min_gain: float = 0.0,
    n_bootstrap: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Report a final paired comparison without changing the selected policy."""
    report = paired_score_report(
        baseline_scores, steered_scores, n_bootstrap=n_bootstrap, seed=seed
    )
    report["policy_enabled"] = policy.enabled
    accepted = (
        bool(policy.enabled)
        and report["mean_delta"] >= min_gain
        and report["delta_ci"][0] > 0.0
    )
    report["accepted_on_independent_validation"] = accepted
    report["accepted_on_heldout"] = accepted  # backwards-compatible alias
    report["policy_mutated"] = False
    return report
