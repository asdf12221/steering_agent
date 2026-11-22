"""Composable gates decide whether a steering transform should fire."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Callable, Sequence
import torch

@dataclass
class AlwaysOnGate:
    def __call__(self, hidden: torch.Tensor, context=None) -> bool:
        return True

@dataclass
class ThresholdGate:
    """Gate on a linear score: (hidden - center) @ weight >= threshold."""
    weight: torch.Tensor
    threshold: float
    center: torch.Tensor | None = None
    greater_is_open: bool = True

    def __call__(self, hidden: torch.Tensor, context=None) -> torch.Tensor:
        weight = self.weight.to(device=hidden.device, dtype=hidden.dtype).reshape(-1)
        values = hidden
        if self.center is not None:
            center = self.center.to(device=hidden.device, dtype=hidden.dtype)
            values = values - center
        scores = torch.matmul(values, weight)
        return scores >= self.threshold if self.greater_is_open else scores <= self.threshold

@dataclass
class BenefitPredictorGate:
    """Use a CAS-v3 dual-ridge artifact to predict per-input treatment benefit.

    Artifact keys match scripts/cas_v3_utils.py: center, weight,
    activation_scale, target_mean.
    """
    model: dict[str, torch.Tensor]
    threshold: float = 0.0

    @classmethod
    def from_cas_v3(cls, model: dict[str, torch.Tensor], threshold: float):
        required = {"center", "weight", "activation_scale", "target_mean"}
        missing = required - set(model)
        if missing:
            raise ValueError(f"CAS-v3 benefit model is missing keys: {sorted(missing)}")
        return cls(model=model, threshold=float(threshold))

    def score(self, hidden: torch.Tensor) -> torch.Tensor:
        values = hidden.float()
        center = self.model["center"].to(device=hidden.device, dtype=torch.float32)
        weight = self.model["weight"].to(device=hidden.device, dtype=torch.float32)
        scale = self.model["activation_scale"].to(device=hidden.device, dtype=torch.float32)
        target_mean = self.model["target_mean"].to(device=hidden.device, dtype=torch.float32)
        normalized = values / scale.clamp_min(1e-8)
        return target_mean + torch.matmul(normalized - center, weight.reshape(-1))

    def __call__(self, hidden: torch.Tensor, context=None) -> torch.Tensor:
        return self.score(hidden) > self.threshold

@dataclass
class CallableGate:
    function: Callable[[torch.Tensor, Any], Any]
    def __call__(self, hidden: torch.Tensor, context=None):
        return self.function(hidden, context)

@dataclass
class AndGate:
    gates: Sequence[Callable]
    def __call__(self, hidden: torch.Tensor, context=None):
        result = torch.ones(hidden.shape[:-1], dtype=torch.bool, device=hidden.device)
        for gate in self.gates:
            result = result & torch.as_tensor(gate(hidden, context), device=hidden.device, dtype=torch.bool)
        return result

@dataclass
class OrGate:
    gates: Sequence[Callable]
    def __call__(self, hidden: torch.Tensor, context=None):
        result = torch.zeros(hidden.shape[:-1], dtype=torch.bool, device=hidden.device)
        for gate in self.gates:
            result = result | torch.as_tensor(gate(hidden, context), device=hidden.device, dtype=torch.bool)
        return result


@dataclass
class LinearProbeGate:
    """Gate when a fitted binary probe score crosses its calibrated threshold."""
    weight: torch.Tensor
    bias: torch.Tensor
    threshold: float
    greater_is_open: bool = True

    def score(self, hidden: torch.Tensor) -> torch.Tensor:
        values = hidden.float()
        weight = self.weight.to(device=hidden.device, dtype=torch.float32).reshape(-1)
        bias = self.bias.to(device=hidden.device, dtype=torch.float32)
        scores = torch.matmul(values, weight) + bias
        return scores

    def __call__(self, hidden: torch.Tensor, context=None) -> torch.Tensor:
        scores = self.score(hidden)
        return scores >= self.threshold if self.greater_is_open else scores <= self.threshold
