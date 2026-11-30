"""Online matched null controls (random direction & permuted visual tokens).

Prevents few-shot selection overfitting by requiring candidate dual-pathway
interventions to beat matched null controls on the selection split before
entering full parameter selection or policy commitment:
  1. Matched random direction control (dimension permutation + random sign flip,
     preserving exact L2 norm).
  2. Permuted visual-token control (destroys spatial layout while keeping visual
     token values & text tokens intact, testing whether steering truly uses
     spatial layout rather than generic prior shifts).
  3. Anti-steering reversal control (negated strength).
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any

import torch

from strategies.dual_pathway_steering import DualPathwaySteeringSpec
from strategies.pair_construction import build_negative_answers


def make_matched_random_direction(
    direction: torch.Tensor,
    seed: int = 0,
) -> torch.Tensor:
    """Create a norm-matched random direction via coordinate permutation + sign flip."""
    flat = direction.detach().float().reshape(-1)
    if flat.numel() == 0:
        raise ValueError("Cannot create matched random direction from an empty tensor.")
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    perm = torch.randperm(flat.numel(), generator=generator)
    signs = torch.where(
        torch.randint(0, 2, (flat.numel(),), generator=generator) == 1,
        torch.ones(flat.numel(), dtype=torch.float32),
        -torch.ones(flat.numel(), dtype=torch.float32),
    )
    randomized = flat[perm] * signs
    return randomized.to(device=direction.device, dtype=direction.dtype).reshape_as(direction)


def make_matched_random_spec(
    spec: DualPathwaySteeringSpec,
    seed: int = 0,
) -> DualPathwaySteeringSpec:
    """Replace steering directions with matched random directions and flip head scales."""
    random_vis = (
        make_matched_random_direction(spec.visual_direction, seed=seed + 11)
        if spec.visual_direction is not None
        else None
    )
    random_dec = (
        make_matched_random_direction(spec.decoder_direction, seed=seed + 23)
        if spec.decoder_direction is not None
        else None
    )
    random_head_dirs = (
        {
            head_idx: make_matched_random_direction(vec, seed=seed + 100 + head_idx)
            for head_idx, vec in spec.head_directions.items()
        }
        if spec.head_directions
        else None
    )
    # Shuffle head_scales across random head indices when num_attention_heads is known.
    random_head_scales = dict(spec.head_scales)
    if spec.head_scales and spec.num_attention_heads and spec.num_attention_heads > 1:
        gen = torch.Generator(device="cpu").manual_seed(int(seed + 37))
        perm = torch.randperm(int(spec.num_attention_heads), generator=gen).tolist()
        random_head_scales = {int(perm[i]): float(v) for i, v in enumerate(spec.head_scales.values())}
    return replace(
        spec,
        visual_direction=random_vis,
        decoder_direction=random_dec,
        head_directions=random_head_dirs,
        head_scales=random_head_scales,
        permute_visual_seed=None,
    )


def make_anti_steering_spec(spec: DualPathwaySteeringSpec) -> DualPathwaySteeringSpec:
    """Negate steering strengths and invert head scale deltas around 1.0."""
    inverted_scales = {
        int(k): round(max(0.5, min(1.5, 2.0 - float(v))), 4)
        for k, v in spec.head_scales.items()
    }
    return replace(
        spec,
        visual_strength=-abs(float(spec.visual_strength)),
        visual_contrast_gain=-abs(float(spec.visual_contrast_gain)),
        attention_strength=-abs(float(spec.attention_strength)),
        head_scales=inverted_scales,
        decoder_strength=-abs(float(spec.decoder_strength)),
        permute_visual_seed=None,
    )


def make_permuted_visual_spec(
    spec: DualPathwaySteeringSpec,
    seed: int = 0,
) -> DualPathwaySteeringSpec:
    """Apply the exact same steering spec while permuting visual token order."""
    return replace(
        spec,
        permute_visual_seed=int(seed),
    )


def _score_margin_with_spec(
    runner: Any,
    row: dict[str, Any],
    positive: str,
    negative: str,
    spec: DualPathwaySteeringSpec | None,
) -> float:
    if spec is None:
        return runner.score_completion(row, positive) - runner.score_completion(row, negative)
    if hasattr(runner, "score_completion_dual_pathway"):
        pos = runner.score_completion_dual_pathway(row, positive, spec)
        neg = runner.score_completion_dual_pathway(row, negative, spec)
        return float(pos - neg)
    # Fallback for runners that only expose decoder-layer score_completion.
    pos = runner.score_completion(
        row,
        positive,
        layer=spec.decoder_layer,
        direction=spec.decoder_direction,
        strength=spec.decoder_strength,
    )
    neg = runner.score_completion(
        row,
        negative,
        layer=spec.decoder_layer,
        direction=spec.decoder_direction,
        strength=spec.decoder_strength,
    )
    return float(pos - neg)


def evaluate_online_null_controls(
    runner: Any,
    rows: list[dict[str, Any]],
    candidate_specs: dict[str, DualPathwaySteeringSpec],
    *,
    negative_strategy: str = "multi_negative",
    seed: int = 42,
    sample_limit: int = 6,
    min_lift_over_baseline: float = 0.0,
    min_lift_over_random: float = 0.0,
    require_spatial_layout_sensitivity: bool = True,
) -> dict[str, Any]:
    """Run paired online null controls on selection examples to falsify spurious steering.

    A candidate passes (``verdict == "commit"``) only if:
      1. Its mean teacher-forced answer margin exceeds baseline (``> min_lift_over_baseline``);
      2. It beats the matched random-direction control (``> min_lift_over_random``);
      3. It beats anti-steering reversal;
      4. When ``require_spatial_layout_sensitivity`` is enabled and visual pathways are active,
         real visual layout outperforms the permuted visual-token null control.
    """
    if not rows:
        raise ValueError("Online null-control evaluation requires selection examples.")
    samples = rows[: max(1, min(int(sample_limit), len(rows)))]

    baselines: list[tuple[dict[str, Any], str, str, float]] = []
    for index, row in enumerate(samples):
        target = float(row["answer"])
        negatives = build_negative_answers(
            target, None, strategy=negative_strategy, seed=seed + index, max_negatives=1
        )
        positive = str(int(target)) if target.is_integer() else f"{target:g}"
        negative = negatives[0]
        base_margin = _score_margin_with_spec(runner, row, positive, negative, None)
        baselines.append((row, positive, negative, base_margin))

    candidate_reports: list[dict[str, Any]] = []
    passed_candidates: list[str] = []

    for candidate_name, spec in candidate_specs.items():
        random_spec = make_matched_random_spec(spec, seed=seed + 101)
        anti_spec = make_anti_steering_spec(spec)
        perm_spec = make_permuted_visual_spec(spec, seed=seed + 202)

        real_deltas: list[float] = []
        random_deltas: list[float] = []
        anti_deltas: list[float] = []
        perm_deltas: list[float] = []

        for row, positive, negative, base_margin in baselines:
            real_m = _score_margin_with_spec(runner, row, positive, negative, spec)
            rand_m = _score_margin_with_spec(runner, row, positive, negative, random_spec)
            anti_m = _score_margin_with_spec(runner, row, positive, negative, anti_spec)
            perm_m = _score_margin_with_spec(runner, row, positive, negative, perm_spec)
            real_deltas.append(real_m - base_margin)
            random_deltas.append(rand_m - base_margin)
            anti_deltas.append(anti_m - base_margin)
            perm_deltas.append(perm_m - base_margin)

        mean_real = sum(real_deltas) / len(real_deltas)
        mean_rand = sum(random_deltas) / len(random_deltas)
        mean_anti = sum(anti_deltas) / len(anti_deltas)
        mean_perm = sum(perm_deltas) / len(perm_deltas)

        beats_baseline = mean_real > min_lift_over_baseline
        beats_random = (mean_real - mean_rand) > min_lift_over_random
        beats_anti = mean_real > mean_anti
        uses_visual_pathway = bool(
            set(spec.active_primitives)
            & {"visual_token_amplification", "spatial_attention_recalibration"}
        )
        beats_permuted_visual = (mean_real > mean_perm) if (require_spatial_layout_sensitivity and uses_visual_pathway) else True

        passed = all([beats_baseline, beats_random, beats_anti, beats_permuted_visual])
        verdict = "commit" if passed else "abstain"
        if passed:
            passed_candidates.append(candidate_name)

        candidate_reports.append({
            "candidate": candidate_name,
            "spec": spec.summary(),
            "mean_delta_real": round(float(mean_real), 6),
            "mean_delta_matched_random": round(float(mean_rand), 6),
            "mean_delta_anti_steering": round(float(mean_anti), 6),
            "mean_delta_permuted_visual": round(float(mean_perm), 6),
            "lift_over_random": round(float(mean_real - mean_rand), 6),
            "lift_over_permuted_visual": round(float(mean_real - mean_perm), 6),
            "checks": {
                "beats_baseline": beats_baseline,
                "beats_matched_random": beats_random,
                "beats_anti_steering": beats_anti,
                "beats_permuted_visual": beats_permuted_visual,
            },
            "passed": passed,
            "verdict": verdict,
        })

    return {
        "source_split": "selection",
        "sample_count": len(samples),
        "candidate_count": len(candidate_reports),
        "passed_candidates": passed_candidates,
        "candidate_reports": candidate_reports,
        "any_passed": bool(passed_candidates),
        "note": (
            "Online matched null controls (random direction, anti-steering, and "
            "permuted visual tokens) gate selection to falsify spurious steering."
        ),
    }
