"""Portable, provenance-aware steering artifacts."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from .gates import AlwaysOnGate
from .pipeline import SteeringRule
from .transforms import AdditiveTransform


@dataclass
class SteeringArtifact:
    """A fitted steering vector plus the provenance needed to use it safely."""

    name: str
    target: str
    vector: torch.Tensor
    model_id: str
    model_revision: str | None = None
    estimator: str = "unknown"
    capture_site: str = "residual_stream"
    pooling: str = "last"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not self.name or not self.target or not self.model_id:
            raise ValueError("Artifact name, target and model_id are required.")
        if self.vector.ndim not in (1, 2):
            raise ValueError("Artifact vector must have shape [hidden] or [sequence, hidden].")

    def to_payload(self) -> dict[str, Any]:
        return {
            "format_version": 1,
            "name": self.name,
            "target": self.target,
            "vector": self.vector.detach().cpu(),
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "estimator": self.estimator,
            "capture_site": self.capture_site,
            "pooling": self.pooling,
            "metadata": self.metadata,
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(self.to_payload(), temporary)
        temporary.replace(path)

    @classmethod
    def load(cls, path: str | Path, *, map_location: str = "cpu") -> "SteeringArtifact":
        payload = torch.load(path, map_location=map_location, weights_only=True)
        if payload.get("format_version") != 1:
            raise ValueError("Unsupported steering artifact format version.")
        return cls(
            name=payload["name"],
            target=payload["target"],
            vector=payload["vector"],
            model_id=payload["model_id"],
            model_revision=payload.get("model_revision"),
            estimator=payload.get("estimator", "unknown"),
            capture_site=payload.get("capture_site", "residual_stream"),
            pooling=payload.get("pooling", "last"),
            metadata=payload.get("metadata", {}),
        )

    def to_rule(
        self,
        *,
        strength: float = 1.0,
        gate=None,
        transform=None,
        positions: str = "last",
        gate_scope: str = "request",
    ) -> SteeringRule:
        provenance = {
            **self.metadata,
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "estimator": self.estimator,
            "capture_site": self.capture_site,
            "pooling": self.pooling,
        }
        return SteeringRule(
            name=self.name,
            target=self.target,
            vector=self.vector,
            strength=strength,
            gate=AlwaysOnGate() if gate is None else gate,
            transform=AdditiveTransform() if transform is None else transform,
            positions=positions,
            gate_scope=gate_scope,
            metadata=provenance,
        )
