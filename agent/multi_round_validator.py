"""Aggregate candidate-level results across complementary development folds."""
from __future__ import annotations

from collections import defaultdict
from typing import Any


class MultiRoundValidator:
    """Summarize repeated Selection-fold evidence without touching Final data."""

    @staticmethod
    def candidate_key(method: str, layer: int, strength: float) -> str:
        return f"{method}::layer_{int(layer)}::strength_{float(strength):g}"

    def summarize(self, fold_results: list[dict[str, Any]]) -> dict[str, Any]:
        if not fold_results:
            raise ValueError("At least one development fold is required.")
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for fold_result in fold_results:
            fold = int(fold_result["fold"])
            for candidate in fold_result.get("candidates", []):
                key = self.candidate_key(
                    candidate["method"], candidate["layer"], candidate["strength"]
                )
                grouped[key].append({
                    "fold": fold,
                    "delta_mra": float(candidate["delta_mra"]),
                    "delta_exact_match": float(candidate["delta_exact_match"]),
                    "mra": float(candidate["mra"]),
                    "exact_match": float(candidate["exact_match"]),
                    "quality_score": candidate.get("quality_score"),
                })

        candidates: list[dict[str, Any]] = []
        for key, observations in grouped.items():
            deltas = [item["delta_mra"] for item in observations]
            mean_delta = sum(deltas) / len(deltas)
            positive_folds = sum(value > 0 for value in deltas)
            if len(observations) == 1:
                status = "provisional_positive" if mean_delta > 0 else "not_promoted"
            elif positive_folds == len(observations):
                status = "crossfit_consistent"
            elif mean_delta > 0:
                status = "promising_needs_revalidation"
            else:
                status = "not_promoted"
            candidates.append({
                "candidate_id": key,
                "method": observations[0]["method"] if "method" in observations[0] else key.split("::", 1)[0],
                "layer": int(key.split("::layer_", 1)[1].split("::", 1)[0]),
                "strength": float(key.rsplit("::strength_", 1)[1]),
                "fold_count": len(observations),
                "folds": observations,
                "mean_delta_mra": mean_delta,
                "min_delta_mra": min(deltas),
                "max_delta_mra": max(deltas),
                "positive_folds": positive_folds,
                "mean_delta_exact_match": sum(
                    item["delta_exact_match"] for item in observations
                ) / len(observations),
                "quality_score": next(
                    (item["quality_score"] for item in observations
                     if item.get("quality_score") is not None), None
                ),
                "status": status,
                "evidence_scope": "development_selection_only",
            })
        candidates.sort(
            key=lambda item: (
                item["status"] == "crossfit_consistent",
                item["status"] in {"provisional_positive", "promising_needs_revalidation"},
                item["mean_delta_mra"],
                item["quality_score"] if item["quality_score"] is not None else -1.0,
            ),
            reverse=True,
        )
        return {
            "schema_version": 1,
            "fold_count": len(fold_results),
            "fold_ids": [int(item["fold"]) for item in fold_results],
            "baseline_mra_by_fold": {
                str(item["fold"]): float(item["baseline_mra"])
                for item in fold_results
            },
            "candidate_count": len(candidates),
            "candidates": candidates,
            "promotion_rule": (
                "Crossfit consistency is a development signal only. One-fold results "
                "remain provisional; mixed two-fold results require revalidation. "
                "No candidate is declared final from Selection data."
            ),
            "uses_final_validation": False,
        }
