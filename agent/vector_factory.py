"""Fault-isolated batch construction for steering-vector candidates.

The factory owns method/layer iteration and provenance. A single estimator
failure is recorded against that candidate and never aborts the remaining bank.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import torch

from validation.vector_validator import validate_vector


@dataclass
class VectorFactoryResult:
    vector_bank: dict[str, dict[int, torch.Tensor]]
    candidates: list[dict[str, Any]]
    failures: list[dict[str, Any]]

    def summary(self) -> dict[str, Any]:
        return {
            "candidate_count": len(self.candidates) + len(self.failures),
            "built_count": len(self.candidates),
            "failed_count": len(self.failures),
            "methods": sorted(self.vector_bank),
            "layers": sorted({
                layer for method_bank in self.vector_bank.values()
                for layer in method_bank
            }),
            "failures": self.failures,
            "candidates": self.candidates,
        }


class VectorFactory:
    """Build a broad, reproducible bank from cached Fit-only activations."""

    def __init__(self, max_candidates: int = 128) -> None:
        if max_candidates < 1:
            raise ValueError("max_candidates must be positive.")
        self.max_candidates = int(max_candidates)

    def build(
        self,
        methods: list[str],
        layers: list[int],
        builder: Callable[[str, int], torch.Tensor],
        expected_dimensions: dict[int, int] | None = None,
    ) -> VectorFactoryResult:
        if not methods or len(set(methods)) != len(methods):
            raise ValueError("Vector methods must be non-empty and unique.")
        if not layers or len(set(layers)) != len(layers):
            raise ValueError("Layers must be non-empty and unique.")
        total = len(methods) * len(layers)
        if total > self.max_candidates:
            raise ValueError(
                f"Vector bank would contain {total} candidates, "
                f"exceeding factory limit {self.max_candidates}."
            )

        bank: dict[str, dict[int, torch.Tensor]] = {}
        built: list[dict[str, Any]] = []
        failures: list[dict[str, Any]] = []
        for method in methods:
            for layer in layers:
                candidate_id = f"{method}::layer_{int(layer)}"
                try:
                    vector = builder(method, int(layer)).detach().float().reshape(-1).cpu()
                    expected = (
                        expected_dimensions.get(int(layer))
                        if expected_dimensions is not None else None
                    )
                    validation = validate_vector(vector, expected_dim=expected)
                    if not validation["passed"]:
                        raise ValueError(
                            f"Structural vector validation failed: {validation['reason']}"
                        )
                    bank.setdefault(method, {})[int(layer)] = vector
                    built.append({
                        "candidate_id": candidate_id,
                        "method": method,
                        "layer": int(layer),
                        "dimension": int(vector.numel()),
                        "norm": float(torch.linalg.vector_norm(vector)),
                        "structural_validation": validation,
                        "status": "generated",
                    })
                except Exception as exc:
                    failures.append({
                        "candidate_id": candidate_id,
                        "method": method,
                        "layer": int(layer),
                        "status": "construction_failed",
                        "error_type": type(exc).__name__,
                        "error": str(exc)[:1200],
                    })
        return VectorFactoryResult(bank, built, failures)
