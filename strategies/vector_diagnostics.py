"""Quality diagnostics for candidate steering vectors."""
from __future__ import annotations

import torch

from strategies.vector_composition import cosine_similarity
from strategies.vector_strategies import Pair


def diagnose_vector(
    vector: torch.Tensor,
    pairs: list[Pair],
    seed: int = 0,
    bootstrap_samples: int = 32,
) -> dict[str, float | int | bool | None]:
    if not pairs:
        raise ValueError("Vector diagnostics require at least one activation pair.")
    direction = vector.detach().float().reshape(-1)
    if not torch.isfinite(direction).all():
        return {"finite": False, "norm": None, "eligible": False}
    norm = float(torch.linalg.vector_norm(direction))
    positives = torch.stack([p.detach().float().reshape(-1) for p, _ in pairs])
    negatives = torch.stack([n.detach().float().reshape(-1) for _, n in pairs])
    if positives.shape[1] != direction.numel() or negatives.shape[1] != direction.numel():
        raise ValueError("Vector and activation dimensions do not match.")

    pos_projection = positives @ direction
    neg_projection = negatives @ direction
    gap = float(pos_projection.mean() - neg_projection.mean())
    differences = positives - negatives
    if len(differences) >= 2:
        norms = torch.linalg.vector_norm(differences, dim=1, keepdim=True).clamp_min(1e-12)
        unit_differences = differences / norms
        similarity_matrix = unit_differences @ unit_differences.T
        upper = torch.triu_indices(len(differences), len(differences), offset=1)
        pairwise_mean = float(similarity_matrix[upper[0], upper[1]].mean())
    else:
        pairwise_mean = 1.0

    bootstrap_cosines = []
    if bootstrap_samples > 0 and len(differences) >= 2:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        for _ in range(bootstrap_samples):
            indices = torch.randint(
                0, len(differences), (len(differences),), generator=generator
            )
            estimate = differences[indices].mean(dim=0)
            bootstrap_cosines.append(cosine_similarity(direction, estimate))
    bootstrap_mean = (
        float(sum(bootstrap_cosines) / len(bootstrap_cosines))
        if bootstrap_cosines else None
    )
    bootstrap_p10 = (
        float(torch.tensor(bootstrap_cosines).quantile(0.1))
        if bootstrap_cosines else None
    )

    residual = torch.linalg.vector_norm(differences - differences.median(dim=0).values, dim=1)
    median_residual = residual.median()
    mad = (residual - median_residual).abs().median().clamp_min(1e-8)
    max_robust_z = float(((residual - median_residual).abs() / (1.4826 * mad)).max())

    eligible = bool(norm > 1e-8 and gap > 0 and torch.isfinite(direction).all())
    return {
        "finite": True,
        "norm": norm,
        "positive_projection_mean": float(pos_projection.mean()),
        "negative_projection_mean": float(neg_projection.mean()),
        "projection_gap": gap,
        "pairwise_difference_cosine_mean": pairwise_mean,
        "bootstrap_cosine_mean": bootstrap_mean,
        "bootstrap_cosine_p10": bootstrap_p10,
        "max_robust_residual_z": max_robust_z,
        "eligible": eligible,
    }
