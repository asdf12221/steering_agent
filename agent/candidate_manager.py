"""Rank and diversify generated vectors before spending model-generation budget."""
from __future__ import annotations

from typing import Any

import torch


def _unit(value: torch.Tensor) -> torch.Tensor:
    vector = value.detach().float().reshape(-1)
    return vector / torch.linalg.vector_norm(vector).clamp_min(1e-12)


def _cosine(first: torch.Tensor, second: torch.Tensor) -> float:
    if first.numel() != second.numel():
        return 0.0
    return float(torch.dot(_unit(first), _unit(second)).clamp(-1.0, 1.0))


def _bounded(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not torch.isfinite(torch.tensor(number)):
        return default
    return max(-1.0, min(1.0, number))


def candidate_quality_score(diagnostic: dict[str, Any]) -> dict[str, float]:
    """A transparent, norm-invariant score; metrics remain visible separately."""
    bootstrap = _bounded(
        diagnostic.get("bootstrap_cosine_p10",
                       diagnostic.get("bootstrap_cosine_mean")), 0.0
    )
    leave_one_out = _bounded(
        diagnostic.get("leave_one_out_cosine_p10",
                       diagnostic.get("leave_one_out_cosine_mean")), bootstrap
    )
    separation = diagnostic.get("standardized_projection_gap")
    if separation is None:
        gap = max(0.0, float(diagnostic.get("projection_gap") or 0.0))
        separation_score = min(1.0, gap / (gap + 1.0))
    else:
        separation_score = min(1.0, max(0.0, float(separation)) / 3.0)
    robust_z = max(0.0, float(diagnostic.get("max_robust_residual_z") or 0.0))
    outlier_score = 1.0 / (1.0 + max(0.0, robust_z - 1.0) / 4.0)
    stability_score = (bootstrap + 1.0) / 2.0
    loo_score = (leave_one_out + 1.0) / 2.0
    score = (
        0.35 * stability_score
        + 0.25 * loo_score
        + 0.30 * separation_score
        + 0.10 * outlier_score
    )
    return {
        "quality_score": float(score),
        "bootstrap_stability_score": float(stability_score),
        "leave_one_out_stability_score": float(loo_score),
        "separation_score": float(separation_score),
        "outlier_robustness_score": float(outlier_score),
    }


class CandidateManager:
    """Keep high-quality and directionally diverse vectors for later validation."""

    def __init__(
        self,
        top_k: int = 8,
        reserve_k: int = 4,
        redundancy_threshold: float = 0.985,
    ) -> None:
        if top_k < 1 or reserve_k < 0:
            raise ValueError("top_k must be positive and reserve_k non-negative.")
        if not 0.0 < redundancy_threshold <= 1.0:
            raise ValueError("redundancy_threshold must be in (0, 1].")
        self.top_k = int(top_k)
        self.reserve_k = int(reserve_k)
        self.redundancy_threshold = float(redundancy_threshold)

    def select(
        self,
        vector_bank: dict[str, dict[int, torch.Tensor]],
        diagnostics: dict[str, dict[str, dict[str, Any]]],
    ) -> dict[str, Any]:
        records: list[dict[str, Any]] = []
        vectors: dict[str, torch.Tensor] = {}
        for method, layers in vector_bank.items():
            for layer, vector in layers.items():
                candidate_id = f"{method}::layer_{int(layer)}"
                diagnostic = diagnostics.get(method, {}).get(str(layer), {})
                structural = diagnostic.get("structural_validation", {})
                finite = bool(diagnostic.get("finite", structural.get("finite", False)))
                norm = float(diagnostic.get("norm", structural.get("norm", 0.0)) or 0.0)
                structurally_valid = bool(
                    structural.get("passed", finite and norm > 1e-8)
                    and finite and norm > 1e-8
                    and torch.isfinite(vector).all()
                )
                scores = candidate_quality_score(diagnostic)
                projection_gap = float(diagnostic.get("projection_gap") or 0.0)
                if not structurally_valid:
                    status = "rejected_structural"
                    reason = structural.get("reason", "non_finite_or_degenerate")
                elif projection_gap <= 0:
                    status = "needs_orientation_review"
                    reason = "non_positive_fit_projection_gap"
                else:
                    status = "eligible"
                    reason = "fit_only_quality_analysis"
                record = {
                    "candidate_id": candidate_id,
                    "method": method,
                    "layer": int(layer),
                    "status": status,
                    "reason": reason,
                    "projection_gap": projection_gap,
                    **scores,
                    "diagnostics": diagnostic,
                }
                records.append(record)
                vectors[candidate_id] = vector.detach().float().reshape(-1).cpu()

        eligible = [row for row in records if row["status"] == "eligible"]
        eligible.sort(
            key=lambda row: (
                row["quality_score"],
                row.get("bootstrap_stability_score", 0.0),
                row.get("separation_score", 0.0),
                row["candidate_id"],
            ),
            reverse=True,
        )

        selected: list[dict[str, Any]] = []
        selected_ids: set[str] = set()
        # Ensure the first pass does not collapse onto a single decoder layer.
        for layer in sorted({row["layer"] for row in eligible}):
            best_for_layer = next((row for row in eligible if row["layer"] == layer), None)
            if best_for_layer is not None and len(selected) < self.top_k:
                selected.append(best_for_layer)
                selected_ids.add(best_for_layer["candidate_id"])

        for row in eligible:
            if len(selected) >= self.top_k:
                break
            if row["candidate_id"] in selected_ids:
                continue
            redundant_with = None
            for prior in selected:
                if prior["layer"] != row["layer"]:
                    continue
                similarity = _cosine(
                    vectors[prior["candidate_id"]], vectors[row["candidate_id"]]
                )
                if abs(similarity) >= self.redundancy_threshold:
                    redundant_with = {
                        "candidate_id": prior["candidate_id"],
                        "cosine_similarity": similarity,
                    }
                    break
            if redundant_with is not None:
                row["status"] = "reserve_redundant"
                row["reason"] = "near_duplicate_direction"
                row["redundant_with"] = redundant_with
                continue
            selected.append(row)
            selected_ids.add(row["candidate_id"])

        reserve: list[dict[str, Any]] = []
        for row in eligible:
            if row["candidate_id"] in selected_ids:
                row["status"] = "selected"
                row["reason"] = "top_quality_with_layer_and_direction_diversity"
            elif row["status"] in {"eligible", "reserve_redundant"}:
                row["status"] = "reserve"
                row.setdefault("reason", "retained_for_later_revalidation")
                reserve.append(row)
        reserve.extend(row for row in records if row["status"] == "needs_orientation_review")
        reserve.sort(key=lambda row: row["quality_score"], reverse=True)
        reserve = reserve[:self.reserve_k]

        rejected = [
            row for row in records
            if row["status"] == "rejected_structural"
        ]
        return {
            "schema_version": 1,
            "selection_source": "fit_only",
            "selection_policy": {
                "top_k": self.top_k,
                "reserve_k": self.reserve_k,
                "redundancy_threshold": self.redundancy_threshold,
                "score_weights": {
                    "bootstrap_stability": 0.35,
                    "leave_one_out_stability": 0.25,
                    "projection_separation": 0.30,
                    "outlier_robustness": 0.10,
                },
                "norm_is_not_a_quality_reward": True,
                "selection_labels_or_final_validation_used": False,
            },
            "generated_count": len(records),
            "eligible_count": len(eligible),
            "selected_count": len(selected),
            "reserve_count": len(reserve),
            "rejected_count": len(rejected),
            "selected": selected,
            "reserve": reserve,
            "all_candidates": records,
            "selected_candidate_ids": [row["candidate_id"] for row in selected],
            "reserve_candidate_ids": [row["candidate_id"] for row in reserve],
        }
