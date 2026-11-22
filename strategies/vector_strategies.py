"""A small, auditable library of activation-space steering estimators.

The estimators operate on (positive, negative) activation pairs. All outputs are
flat float32 vectors in the same hidden-state space as their inputs.
"""
from __future__ import annotations

from typing import Callable

import torch

Pair = tuple[torch.Tensor, torch.Tensor]


def _differences(pairs: list[Pair]) -> torch.Tensor:
    if not pairs:
        raise ValueError("At least one positive/negative activation pair is required.")
    values = []
    shape = tuple(pairs[0][0].shape)
    for positive, negative in pairs:
        if tuple(positive.shape) != shape or tuple(negative.shape) != shape:
            raise ValueError("All activation pairs must have matching shapes.")
        values.append((positive.detach().float() - negative.detach().float()).reshape(-1))
    result = torch.stack(values)
    if not torch.isfinite(result).all():
        raise ValueError("Activation differences contain NaN or Inf.")
    return result


def _class_activations(
    pairs: list[Pair],
    positive_activations: list[torch.Tensor] | None = None,
    negative_activations: list[torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if positive_activations is None or negative_activations is None:
        if not pairs:
            raise ValueError("At least one activation pair is required.")
        positive_activations = [pair[0] for pair in pairs]
        negative_activations = [pair[1] for pair in pairs]
    if not positive_activations or not negative_activations:
        raise ValueError("Both positive and negative activation classes must be non-empty.")
    positive = torch.stack([x.detach().float().reshape(-1) for x in positive_activations])
    negative = torch.stack([x.detach().float().reshape(-1) for x in negative_activations])
    if positive.shape[1] != negative.shape[1]:
        raise ValueError("Positive and negative activation dimensions do not match.")
    if not torch.isfinite(positive).all() or not torch.isfinite(negative).all():
        raise ValueError("Class activations contain NaN or Inf.")
    return positive, negative


def _match_reference_norm(direction: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    direction = direction.float().reshape(-1)
    reference = reference.float().reshape(-1)
    norm = torch.linalg.vector_norm(direction)
    target = torch.linalg.vector_norm(reference)
    if norm <= 1e-12 or target <= 1e-12:
        return torch.zeros_like(reference)
    if torch.dot(direction, reference) < 0:
        direction = -direction
    return direction * (target / norm)


def actadd_single_pair(pairs: list[Pair], **_: object) -> torch.Tensor:
    """Single-pair activation-addition baseline (ActAdd-style task contrast).

    This is a task-completion contrast, not a verbatim reproduction of the
    original prompt-pair ActAdd setup.
    """
    differences = _differences(pairs)
    return differences[0].clone()


def mean_contrastive(pairs: list[Pair], **_: object) -> torch.Tensor:
    """CAA-style mean positive-minus-negative difference over paired examples."""
    return _differences(pairs).mean(dim=0)


def mass_mean_shift(
    pairs: list[Pair],
    positive_activations: list[torch.Tensor] | None = None,
    negative_activations: list[torch.Tensor] | None = None,
    **_: object,
) -> torch.Tensor:
    """Difference between positive- and negative-class activation centroids."""
    positive, negative = _class_activations(pairs, positive_activations, negative_activations)
    return positive.mean(dim=0) - negative.mean(dim=0)


def normalized_contrastive(pairs: list[Pair], **_: object) -> torch.Tensor:
    """Average unit pair differences, rescaled to the mean-difference norm."""
    diffs = _differences(pairs)
    mean = diffs.mean(dim=0)
    norms = torch.linalg.vector_norm(diffs, dim=1, keepdim=True).clamp_min(1e-12)
    direction = (diffs / norms).mean(dim=0)
    return _match_reference_norm(direction, mean)


def robust_mean_contrastive(
    pairs: list[Pair], huber_c: float = 1.5, **_: object
) -> torch.Tensor:
    """Huber-style sample reweighting around the coordinate-wise median."""
    if huber_c <= 0:
        raise ValueError("huber_c must be positive.")
    diffs = _differences(pairs)
    center = diffs.median(dim=0).values
    residual = torch.linalg.vector_norm(diffs - center, dim=1)
    median_residual = residual.median()
    mad = (residual - median_residual).abs().median()
    scale = (1.4826 * mad).clamp_min(1e-8)
    cutoff = median_residual + huber_c * scale
    weights = torch.minimum(torch.ones_like(residual), cutoff / residual.clamp_min(1e-8))
    direction = (diffs * weights[:, None]).sum(dim=0) / weights.sum().clamp_min(1e-8)
    return _match_reference_norm(direction, diffs.mean(dim=0))


def pca_direction(pairs: list[Pair], **_: object) -> torch.Tensor:
    """First principal direction of pair differences, oriented toward their mean."""
    diffs = _differences(pairs)
    mean = diffs.mean(dim=0)
    if diffs.shape[0] < 2:
        return mean
    centered = diffs - mean
    _u, _s, vh = torch.linalg.svd(centered, full_matrices=False)
    return _match_reference_norm(vh[0], mean)


def probe_direction(
    pairs: list[Pair],
    positive_activations: list[torch.Tensor] | None = None,
    negative_activations: list[torch.Tensor] | None = None,
    regularization: float = 1e-2,
    max_iter: int = 100,
    **_: object,
) -> torch.Tensor:
    """L2-regularized logistic-probe normal vector, mapped to raw activation space."""
    if regularization <= 0 or max_iter < 1:
        raise ValueError("Probe regularization and max_iter must be positive.")
    positive, negative = _class_activations(pairs, positive_activations, negative_activations)
    x = torch.cat([positive, negative], dim=0)
    y = torch.cat([torch.ones(len(positive)), torch.zeros(len(negative))]).float()
    mean = x.mean(dim=0)
    scale = x.std(dim=0, unbiased=False).clamp_min(1e-4)
    z = (x - mean) / scale

    weight = torch.zeros(z.shape[1], dtype=torch.float32, requires_grad=True)
    bias = torch.zeros((), dtype=torch.float32, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [weight, bias], lr=0.5, max_iter=max_iter, line_search_fn="strong_wolfe"
    )

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        logits = z @ weight + bias
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
        loss = loss + 0.5 * regularization * weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    direction = weight.detach() / scale
    reference = positive.mean(dim=0) - negative.mean(dim=0)
    return _match_reference_norm(direction, reference)


def prompt_correctness_probe(
    pairs: list[Pair],
    prompt_states: list[torch.Tensor] | torch.Tensor | None = None,
    correctness_labels: list[int] | torch.Tensor | None = None,
    ridge: float = 1.0,
    **_: object,
) -> torch.Tensor:
    """Ridge probe from pre-answer prompts labelled by baseline correctness."""
    if prompt_states is None or correctness_labels is None:
        raise ValueError("prompt_correctness_probe needs prompt_states and correctness_labels.")
    from strategies.prompt_correctness import fit_correctness_probe

    probe = fit_correctness_probe(prompt_states, correctness_labels, ridge)
    if probe is None:
        raise ValueError("Need at least two correct and two incorrect fit examples for a prompt probe.")
    return probe["direction"]


def regularized_lda(
    pairs: list[Pair],
    positive_activations: list[torch.Tensor] | None = None,
    negative_activations: list[torch.Tensor] | None = None,
    regularization: float = 0.1,
    **_: object,
) -> torch.Tensor:
    """Ridge-regularized pooled-covariance LDA using a low-rank Woodbury solve."""
    if regularization <= 0:
        raise ValueError("LDA regularization must be positive.")
    positive, negative = _class_activations(pairs, positive_activations, negative_activations)
    positive_mean = positive.mean(dim=0)
    negative_mean = negative.mean(dim=0)
    delta = positive_mean - negative_mean
    within = torch.cat([positive - positive_mean, negative - negative_mean], dim=0)
    n = max(1, within.shape[0])
    scale = (within.square().sum() / max(1, within.numel())).clamp_min(1e-8)
    ridge = regularization * scale
    gram = (within @ within.T) / n
    identity = torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
    rhs = within @ delta
    solved = torch.linalg.solve(identity + gram / ridge, rhs)
    direction = delta / ridge - (within.T @ solved) / (n * ridge.square())
    return _match_reference_norm(direction, delta)


STRATEGIES: dict[str, Callable[..., torch.Tensor]] = {
    "actadd_single_pair": actadd_single_pair,
    "mean_contrastive": mean_contrastive,
    "mass_mean_shift": mass_mean_shift,
    "normalized_contrastive": normalized_contrastive,
    "robust_mean_contrastive": robust_mean_contrastive,
    "probe_direction": probe_direction,
    "prompt_correctness_probe": prompt_correctness_probe,
    "regularized_lda": regularized_lda,
    "pca_direction": pca_direction,
}


def build_direction(method: str, pairs: list[Pair], **kwargs: object) -> torch.Tensor:
    try:
        builder = STRATEGIES[method]
    except KeyError as exc:
        raise ValueError(f"Unknown vector strategy {method!r}; choose from {sorted(STRATEGIES)}") from exc
    vector = builder(pairs, **kwargs).detach().float().reshape(-1)
    if not torch.isfinite(vector).all():
        raise ValueError(f"Strategy {method!r} produced NaN or Inf.")
    return vector


def strategy_catalog() -> list[dict[str, str]]:
    descriptions = {
        "actadd_single_pair": "Single-pair task-completion activation addition; ActAdd-style, not an exact prompt-pair reproduction.",
        "mean_contrastive": "CAA-style mean positive-minus-negative activation difference.",
        "mass_mean_shift": "Difference between positive- and negative-class activation centroids.",
        "normalized_contrastive": "Normalize each pair difference before averaging and preserve the mean-difference norm.",
        "robust_mean_contrastive": "Huber-reweighted mean difference to reduce outlier-pair influence.",
        "probe_direction": "L2-regularized logistic-probe normal vector mapped back to activation coordinates.",
        "prompt_correctness_probe": "CAS-v2-style pre-answer correctness-labelled ridge probe; requires prompt-state capture and baseline correctness labels.",
        "regularized_lda": "Ridge-regularized pooled-covariance LDA direction using a low-rank solve.",
        "pca_direction": "Experimental first principal direction of pair differences, oriented toward the mean.",
    }
    return [
        {
            "name": name,
            "status": "implemented_experimental" if name == "pca_direction" else "implemented",
            "description": description,
        }
        for name, description in descriptions.items()
    ]
