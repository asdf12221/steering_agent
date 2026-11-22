"""Executable direction-learning strategies exposed to Auto Steering Agent."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import random
from typing import Any, Mapping

import torch

from steering_toolbox.catalog import get_method
from steering_toolbox.construction.direction_builder import (
    build_caa_direction,
    build_labeled_direction,
    fit_caa_replicates,
    summarize_direction_stability,
)


@dataclass
class StrategyFit:
    method: str
    directions_by_layer: dict[int, torch.Tensor]
    diagnostics: dict[str, Any]


class DirectionStrategy(ABC):
    method_id: str
    description: str
    modalities: tuple[str, ...] = ("LLM", "VLM")
    implementation_status: str = "plugin"

    @abstractmethod
    def fit(
        self,
        pairs_by_layer: Mapping[int, tuple[torch.Tensor, torch.Tensor]],
        *,
        seed: int,
        repeats: int,
        sample_fraction: float,
        min_direction_cosine: float | None,
    ) -> StrategyFit:
        raise NotImplementedError


class CAAStrategy(DirectionStrategy):
    method_id = "caa"
    description = "Mean positive-minus-negative activation direction."

    def fit(self, pairs_by_layer, *, seed, repeats, sample_fraction,
            min_direction_cosine) -> StrategyFit:
        directions: dict[int, torch.Tensor] = {}
        diagnostics: dict[str, Any] = {}
        for layer, (positive, negative) in sorted(pairs_by_layer.items()):
            direction = build_caa_direction(positive, negative)
            try:
                replicates = fit_caa_replicates(
                    positive, negative, repeats=repeats,
                    sample_fraction=sample_fraction,
                    seed=seed + int(layer) * 101,
                )
                stability = summarize_direction_stability(replicates)
                stable = (
                    min_direction_cosine is None
                    or stability["mean_pairwise_cosine"] >= min_direction_cosine
                )
                norm = float(torch.linalg.vector_norm(direction))
                stable = stable and norm > 1e-8
            except ValueError as exc:
                stability = {"error": str(exc)}
                norm = float(torch.linalg.vector_norm(direction))
                stable = False
            diagnostics[str(layer)] = {
                **stability,
                "direction_norm": norm,
                "eligible": bool(stable),
                "fit_pairs": int(positive.shape[0]),
            }
            if stable:
                directions[int(layer)] = direction.detach().float().cpu()
        return StrategyFit(self.method_id, directions, diagnostics)


class RidgeProbeStrategy(DirectionStrategy):
    """Fit a supervised linear direction separating positive and negative states."""

    method_id = "ridge-probe"
    description = "Ridge discriminant direction over paired positive/negative states."

    @staticmethod
    def _fit(positive: torch.Tensor, negative: torch.Tensor, seed: int) -> torch.Tensor:
        states = torch.cat([positive, negative], dim=0)
        labels = torch.cat([
            torch.ones(positive.shape[0]),
            torch.zeros(negative.shape[0]),
        ])
        return build_labeled_direction(
            states, labels, method="ridge", ridge=1.0, seed=seed
        )

    def fit(self, pairs_by_layer, *, seed, repeats, sample_fraction,
            min_direction_cosine) -> StrategyFit:
        directions: dict[int, torch.Tensor] = {}
        diagnostics: dict[str, Any] = {}
        for layer, (positive, negative) in sorted(pairs_by_layer.items()):
            direction = self._fit(positive, negative, seed + int(layer) * 101)
            n = int(positive.shape[0])
            sample_n = max(2, int(n * sample_fraction))
            rng = random.Random(seed + int(layer) * 1031)
            replicates = []
            try:
                for repeat in range(repeats):
                    indices = sorted(rng.sample(range(n), sample_n))
                    index = torch.tensor(indices, dtype=torch.long)
                    replicates.append(self._fit(
                        positive.index_select(0, index),
                        negative.index_select(0, index),
                        seed + int(layer) * 101 + repeat + 1,
                    ))
                stability = summarize_direction_stability(replicates)
                norm = float(torch.linalg.vector_norm(direction))
                eligible = (
                    norm > 1e-8
                    and (
                        min_direction_cosine is None
                        or stability["mean_pairwise_cosine"] >= min_direction_cosine
                    )
                )
            except ValueError as exc:
                stability = {"error": str(exc)}
                norm = float(torch.linalg.vector_norm(direction))
                eligible = False
            diagnostics[str(layer)] = {
                **stability,
                "direction_norm": norm,
                "eligible": bool(eligible),
                "fit_pairs": n,
            }
            if eligible:
                directions[int(layer)] = direction.detach().float().cpu()
        return StrategyFit(self.method_id, directions, diagnostics)


class StrategyRegistry:
    """Only exposes methods with a complete, executable v1 direction recipe."""

    def __init__(self):
        self._strategies: dict[str, DirectionStrategy] = {
            "caa": CAAStrategy(),
            "ridge-probe": RidgeProbeStrategy(),
        }

    def register(self, strategy: DirectionStrategy, *, replace: bool = False) -> None:
        """Register an executable strategy plugin with an explicit method ID."""
        method_id = str(getattr(strategy, "method_id", "")).casefold().replace("_", "-")
        if not method_id:
            raise ValueError("A strategy plugin must define a non-empty method_id.")
        if method_id in self._strategies and not replace:
            raise ValueError(f"Strategy {method_id!r} is already registered.")
        if not callable(getattr(strategy, "fit", None)):
            raise TypeError("A strategy plugin must implement fit().")
        strategy.method_id = method_id
        self._strategies[method_id] = strategy

    def available(self, modality: str) -> list[DirectionStrategy]:
        available = []
        for method_id, strategy in self._strategies.items():
            try:
                metadata = get_method(method_id)
                status = metadata.get("implementation_status")
                modalities = metadata.get("modalities", [])
                executable = status == "native"
            except KeyError:
                # Third-party plugins are opt-in and must declare modalities.
                status = getattr(strategy, "implementation_status", "plugin")
                modalities = getattr(strategy, "modalities", ())
                executable = status == "plugin"
            if executable and modality.upper() in [str(value).upper() for value in modalities]:
                available.append(strategy)
        return available

    def get(self, method_id: str) -> DirectionStrategy:
        try:
            return self._strategies[method_id]
        except KeyError as exc:
            raise KeyError(
                f"Strategy {method_id!r} is not enabled in Auto Steering Agent v1. "
                f"Executable strategies: {sorted(self._strategies)}"
            ) from exc
