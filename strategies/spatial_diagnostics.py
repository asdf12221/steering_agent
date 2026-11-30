"""Fit-only cross-modal spatial bottleneck diagnostics for VLM steering agents.

Diagnoses whether a VLM spatial reasoning task's primary failure bottleneck lies in:
  1. ``visual_attention_sink_or_unfocused`` — visual attention mass is overly
     concentrated in sink tokens or too dispersed / starved relative to text tokens.
  2. ``weak_visual_spatial_signal`` — distributed visual-token spatial ordering
     representations lack linear separability between correct and incorrect fit cases.
  3. ``language_prior_override`` — visual tokens encode strong spatial signal, yet
     pre-answer decoder states drift toward language priors and fail to ground.

All computations operate strictly on the fit split (never selection/validation).
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import torch

from strategies.prompt_correctness import (
    binary_auc,
    fit_correctness_probe,
    leave_one_out_scores,
)

PRIMITIVE_CATALOG: list[dict[str, str]] = [
    {
        "name": "visual_token_amplification",
        "target": "visual_token_residual",
        "description": (
            "Amplify distributed spatial ordering signals across visual tokens "
            "(including background/context patches) via norm-bounded direction "
            "addition and cross-patch spatial contrast."
        ),
    },
    {
        "name": "spatial_attention_recalibration",
        "target": "self_attn_heads",
        "description": (
            "Boost spatially sensitive attention heads and dampen attention-sink "
            "heads in decoder self-attention outputs (unlocking attention hooks)."
        ),
    },
    {
        "name": "gated_decoder_residual",
        "target": "decoder_block_output",
        "description": (
            "Apply fit-calibrated correctness-probe gated residual steering at "
            "decoder block outputs so already-confident examples remain untouched."
        ),
    },
]

PRIMITIVE_NAMES: tuple[str, ...] = tuple(item["name"] for item in PRIMITIVE_CATALOG)


def primitive_catalog() -> list[dict[str, str]]:
    return [dict(item) for item in PRIMITIVE_CATALOG]


def compute_attention_diagnostics(
    visual_attn_weights: torch.Tensor,
    sink_top_fraction: float = 0.05,
) -> dict[str, float]:
    """Summarize visual attention distribution for one example or head.

    Args:
        visual_attn_weights: Non-negative attention mass over visual tokens,
            shape ``[num_visual_tokens]`` or ``[num_heads, num_visual_tokens]``.
            Values need not sum to 1 (their sum represents total visual attention
            mass out of the full sequence attention distribution).
        sink_top_fraction: Fraction of top visual tokens used to compute sink
            concentration ratio (default 5%).
    """
    weights = visual_attn_weights.detach().float()
    if weights.ndim == 1:
        weights = weights.unsqueeze(0)
    if weights.ndim != 2 or weights.shape[1] == 0:
        raise ValueError("visual_attn_weights must have shape [num_heads, num_visual_tokens].")
    if not bool(torch.isfinite(weights).all()):
        raise ValueError("visual_attn_weights contains NaN or Inf.")
    weights = weights.clamp_min(0.0)

    num_vis = weights.shape[1]
    visual_mass = weights.sum(dim=-1)  # [num_heads]
    norm_probs = weights / visual_mass.clamp_min(1e-8).unsqueeze(-1)
    entropy = -(norm_probs * norm_probs.clamp_min(1e-12).log()).sum(dim=-1)
    max_entropy = math.log(max(2, num_vis))
    normalized_entropy = entropy / max_entropy

    k = max(1, int(math.ceil(num_vis * sink_top_fraction)))
    topk_mass = torch.topk(norm_probs, k=min(k, num_vis), dim=-1).values.sum(dim=-1)

    return {
        "visual_attention_mass": float(visual_mass.mean().item()),
        "normalized_visual_entropy": float(normalized_entropy.mean().item()),
        "sink_concentration": float(topk_mass.mean().item()),
    }


def rank_spatial_attention_heads(
    correct_head_visual_mass: Sequence[torch.Tensor] | torch.Tensor,
    incorrect_head_visual_mass: Sequence[torch.Tensor] | torch.Tensor,
    correct_head_sink: Sequence[torch.Tensor] | torch.Tensor | None = None,
    incorrect_head_sink: Sequence[torch.Tensor] | torch.Tensor | None = None,
    top_k: int = 4,
) -> dict[str, Any]:
    """Rank attention heads by spatial-grounding sensitivity and sink tendency.

    Heads that allocate higher visual attention mass on baseline-correct fit
    examples than on incorrect examples receive positive spatial scores; heads
    exhibiting high sink concentration on incorrect examples are flagged as
    sink-dominated candidates for dampening.
    """
    pos = (
        correct_head_visual_mass.detach().float()
        if isinstance(correct_head_visual_mass, torch.Tensor)
        else torch.stack([x.detach().float().reshape(-1) for x in correct_head_visual_mass])
    )
    neg = (
        incorrect_head_visual_mass.detach().float()
        if isinstance(incorrect_head_visual_mass, torch.Tensor)
        else torch.stack([x.detach().float().reshape(-1) for x in incorrect_head_visual_mass])
    )
    if pos.ndim != 2 or neg.ndim != 2 or pos.shape[1] != neg.shape[1]:
        raise ValueError("Head visual-mass matrices must be 2D with matching num_heads.")
    num_heads = pos.shape[1]
    pooled_std = torch.cat([pos, neg], dim=0).std(dim=0, unbiased=False).clamp_min(1e-4)
    spatial_scores = (pos.mean(dim=0) - neg.mean(dim=0)) / pooled_std

    sink_penalty = torch.zeros(num_heads, dtype=torch.float32)
    if correct_head_sink is not None and incorrect_head_sink is not None:
        pos_sink = (
            correct_head_sink.detach().float()
            if isinstance(correct_head_sink, torch.Tensor)
            else torch.stack([x.detach().float().reshape(-1) for x in correct_head_sink])
        )
        neg_sink = (
            incorrect_head_sink.detach().float()
            if isinstance(incorrect_head_sink, torch.Tensor)
            else torch.stack([x.detach().float().reshape(-1) for x in incorrect_head_sink])
        )
        sink_penalty = (neg_sink.mean(dim=0) - pos_sink.mean(dim=0)).clamp_min(0.0)

    k = max(1, min(int(top_k), num_heads))
    ranked_indices = torch.argsort(spatial_scores, descending=True).tolist()
    boost_heads = [int(i) for i in ranked_indices[:k] if float(spatial_scores[i]) > 0.0]
    if not boost_heads:
        boost_heads = [int(ranked_indices[0])]

    sink_ranked = torch.argsort(sink_penalty, descending=True).tolist()
    dampen_heads = [
        int(i)
        for i in sink_ranked[: max(1, k // 2)]
        if float(sink_penalty[i]) > 0.05 and int(i) not in boost_heads
    ]

    return {
        "num_heads": num_heads,
        "head_spatial_scores": [round(float(v), 5) for v in spatial_scores.tolist()],
        "head_sink_penalties": [round(float(v), 5) for v in sink_penalty.tolist()],
        "boost_heads": boost_heads,
        "dampen_heads": dampen_heads,
    }


def _safe_loo_auc(
    states: Sequence[torch.Tensor] | torch.Tensor,
    labels: Sequence[int],
    ridge: float = 1.0,
) -> float | None:
    if len(states) < 6 or len(set(int(v) for v in labels)) < 2:
        return None
    scores = leave_one_out_scores(states, list(labels), ridge=ridge)
    if scores is None:
        return None
    return binary_auc([int(v) for v in labels], scores)


def diagnose_spatial_bottleneck(
    visual_pooled_states: Sequence[torch.Tensor] | torch.Tensor,
    decoder_prompt_states: Sequence[torch.Tensor] | torch.Tensor,
    correctness_labels: Sequence[int],
    layer_attention_stats: dict[int, dict[str, Any]] | None = None,
    *,
    sink_threshold: float = 0.45,
    low_visual_mass_threshold: float = 0.25,
    strong_probe_auc: float = 0.62,
    weak_probe_auc: float = 0.56,
) -> dict[str, Any]:
    """Diagnose the dominant VLM spatial reasoning bottleneck on fit examples.

    Routes the agent toward a prioritized combination of the three cross-modal
    intervention primitives:
      - ``visual_token_amplification``
      - ``spatial_attention_recalibration``
      - ``gated_decoder_residual``
    """
    labels = [int(v) for v in correctness_labels]
    if not labels:
        raise ValueError("Spatial bottleneck diagnosis requires non-empty fit examples.")
    baseline_accuracy = sum(labels) / len(labels)

    visual_auc = _safe_loo_auc(visual_pooled_states, labels)
    decoder_auc = _safe_loo_auc(decoder_prompt_states, labels)

    # Also compute normalized centroid separation on visual tokens as fallback when n < 6.
    vis_matrix = (
        visual_pooled_states.detach().float()
        if isinstance(visual_pooled_states, torch.Tensor)
        else torch.stack([x.detach().float().reshape(-1) for x in visual_pooled_states])
    )
    pos_mask = torch.tensor([v == 1 for v in labels], dtype=torch.bool)
    neg_mask = ~pos_mask
    if bool(pos_mask.any()) and bool(neg_mask.any()):
        vis_sep = float(
            torch.linalg.vector_norm(vis_matrix[pos_mask].mean(0) - vis_matrix[neg_mask].mean(0))
            / vis_matrix.std(dim=0, unbiased=False).norm().clamp_min(1e-6)
        )
    else:
        vis_sep = 0.0

    # Aggregate attention metrics across inspected layers if provided.
    mean_visual_mass = None
    mean_sink = None
    mean_entropy = None
    head_rankings: dict[str, Any] = {}
    if layer_attention_stats:
        masses, sinks, entropies = [], [], []
        for layer_idx, stats in sorted(layer_attention_stats.items()):
            if stats.get("visual_attention_mass") is not None:
                masses.append(float(stats["visual_attention_mass"]))
            if stats.get("sink_concentration") is not None:
                sinks.append(float(stats["sink_concentration"]))
            if stats.get("normalized_visual_entropy") is not None:
                entropies.append(float(stats["normalized_visual_entropy"]))
            if "head_ranking" in stats:
                head_rankings[str(layer_idx)] = stats["head_ranking"]
        if masses:
            mean_visual_mass = sum(masses) / len(masses)
        if sinks:
            mean_sink = sum(sinks) / len(sinks)
        if entropies:
            mean_entropy = sum(entropies) / len(entropies)

    # Score each of the three failure hypotheses in [0, 1].
    attn_score = 0.0
    if mean_sink is not None and mean_sink >= sink_threshold:
        attn_score += min(0.6, (mean_sink - sink_threshold) / max(1e-6, 1.0 - sink_threshold) + 0.35)
    if mean_visual_mass is not None and mean_visual_mass <= low_visual_mass_threshold:
        attn_score += min(0.6, (low_visual_mass_threshold - mean_visual_mass) / low_visual_mass_threshold + 0.35)
    if mean_entropy is not None and mean_entropy > 0.90:
        attn_score += 0.25
    attn_score = min(1.0, attn_score)

    vis_eff = visual_auc if visual_auc is not None else min(0.95, 0.5 + 0.25 * vis_sep)
    dec_eff = decoder_auc if decoder_auc is not None else 0.5

    # Weak visual spatial signal: visual representations themselves poorly separate success/failure.
    weak_visual_score = 0.0
    if vis_eff <= weak_probe_auc:
        weak_visual_score = min(1.0, 0.55 + (weak_probe_auc - vis_eff) * 3.0)
    else:
        weak_visual_score = max(0.0, 0.45 - (vis_eff - weak_probe_auc) * 2.0)

    # Language prior override: visual tokens carry spatial signal, or decoder pre-answer state
    # cleanly predicts errors while baseline accuracy remains low.
    prior_override_score = 0.0
    if (vis_eff >= strong_probe_auc or dec_eff >= strong_probe_auc) and baseline_accuracy < 0.75:
        gap_bonus = max(0.0, vis_eff - dec_eff) * 1.5
        prior_override_score = min(1.0, 0.5 + (max(vis_eff, dec_eff) - strong_probe_auc) * 2.5 + gap_bonus)
    elif dec_eff >= 0.55 and baseline_accuracy < 0.65:
        prior_override_score = 0.45

    bottleneck_scores = {
        "visual_attention_sink_or_unfocused": round(float(attn_score), 4),
        "weak_visual_spatial_signal": round(float(weak_visual_score), 4),
        "language_prior_override": round(float(prior_override_score), 4),
    }
    primary_bottleneck = max(
        bottleneck_scores, key=lambda key: (bottleneck_scores[key], key)
    )

    # Route to a prioritized, complementary dual-pathway primitive set.
    routing_map = {
        "visual_attention_sink_or_unfocused": [
            "spatial_attention_recalibration",
            "visual_token_amplification",
            "gated_decoder_residual",
        ],
        "weak_visual_spatial_signal": [
            "visual_token_amplification",
            "spatial_attention_recalibration",
            "gated_decoder_residual",
        ],
        "language_prior_override": [
            "gated_decoder_residual",
            "spatial_attention_recalibration",
            "visual_token_amplification",
        ],
    }
    ordered_primitives = routing_map[primary_bottleneck]
    # Keep primary primitive always active, plus secondary primitives whose bottleneck score >= 0.35.
    primitive_to_bottleneck = {
        "spatial_attention_recalibration": "visual_attention_sink_or_unfocused",
        "visual_token_amplification": "weak_visual_spatial_signal",
        "gated_decoder_residual": "language_prior_override",
    }
    recommended_primitives = [ordered_primitives[0]]
    for primitive in ordered_primitives[1:]:
        if bottleneck_scores[primitive_to_bottleneck[primitive]] >= 0.35:
            recommended_primitives.append(primitive)
    # Ensure dual-pathway coverage (at least one visual/attention pathway + decoder pathway when possible).
    if len(recommended_primitives) == 1:
        recommended_primitives.append(ordered_primitives[1])

    visual_probe_fit = fit_correctness_probe(vis_matrix, labels) is not None
    decoder_probe_fit = fit_correctness_probe(decoder_prompt_states, labels) is not None

    return {
        "fit_examples": len(labels),
        "fit_baseline_accuracy": round(float(baseline_accuracy), 4),
        "visual_probe_loo_auc": round(float(visual_auc), 4) if visual_auc is not None else None,
        "decoder_probe_loo_auc": round(float(decoder_auc), 4) if decoder_auc is not None else None,
        "visual_centroid_separation": round(float(vis_sep), 4),
        "mean_visual_attention_mass": round(float(mean_visual_mass), 4) if mean_visual_mass is not None else None,
        "mean_sink_concentration": round(float(mean_sink), 4) if mean_sink is not None else None,
        "mean_visual_entropy": round(float(mean_entropy), 4) if mean_entropy is not None else None,
        "bottleneck_scores": bottleneck_scores,
        "primary_bottleneck": primary_bottleneck,
        "recommended_primitives": recommended_primitives,
        "head_rankings_by_layer": head_rankings,
        "visual_probe_available": visual_probe_fit,
        "decoder_probe_available": decoder_probe_fit,
        "source_split": "fit",
    }
