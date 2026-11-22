"""Composable steering rules and request-scoped gate decisions."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence
import torch
from .gates import AlwaysOnGate
from .transforms import AdditiveTransform
from .types import SteeringContext

def _mask_tensor(value: Any, batch: int, sequence: int, device: torch.device) -> torch.Tensor:
    if isinstance(value, bool):
        return torch.full((batch, sequence), value, dtype=torch.bool, device=device)
    mask = torch.as_tensor(value, device=device, dtype=torch.bool)
    if mask.ndim == 0:
        return mask.expand(batch, sequence)
    if mask.ndim == 1:
        if mask.shape[0] == batch:
            return mask[:, None].expand(batch, sequence)
        if mask.shape[0] == sequence:
            return mask[None, :].expand(batch, sequence)
    if mask.ndim == 2 and mask.shape == (batch, sequence):
        return mask
    if mask.ndim == 2 and mask.shape == (batch, 1):
        return mask.expand(batch, sequence)
    raise ValueError(f"Gate returned incompatible mask shape {tuple(mask.shape)} for {(batch, sequence)}.")

@dataclass
class SteeringRule:
    name: str
    target: str
    vector: torch.Tensor | None
    strength: float = 1.0
    gate: Callable = field(default_factory=AlwaysOnGate)
    transform: Any = field(default_factory=AdditiveTransform)
    positions: str = "last"  # last, all, prefill_last, decode
    phases: tuple[str, ...] = ("prefill", "decode")
    gate_scope: str = "request"  # request or token
    selector: Callable | None = None  # optional modality/token mask callback
    hook_type: str = "output"  # output or input (e.g. pre-o_proj head intervention)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not self.name or not self.target:
            raise ValueError("Every steering rule needs a name and target module path.")
        if self.positions not in {"last", "all", "prefill_last", "decode"}:
            raise ValueError("positions must be last, all, prefill_last, or decode.")
        if self.gate_scope not in {"request", "token"}:
            raise ValueError("gate_scope must be request or token.")
        if self.hook_type not in {"input", "output"}:
            raise ValueError("hook_type must be input or output.")
        if self.gate_scope == "request" and "prefill" not in self.phases:
            raise ValueError("A request-scoped gate must include the prefill phase.")
        if self.gate_scope == "request" and self.positions == "decode":
            raise ValueError("A decode-only rule must use gate_scope='token'.")
        if self.strength < 0:
            raise ValueError("strength must be non-negative.")
        if self.vector is None and not getattr(self.transform, "owns_parameters", False) and not hasattr(self.transform, "feature_indices"):
            raise ValueError("A vector is required unless the transform owns its steering features.")

    def apply(self, hidden: torch.Tensor, context: SteeringContext, gate_cache: dict[str, torch.Tensor]):
        if hidden.ndim == 2:
            x, squeeze_batch = hidden.unsqueeze(0), True
        elif hidden.ndim == 3:
            x, squeeze_batch = hidden, False
        else:
            raise ValueError(f"Expected activation shape [batch, seq, hidden], got {tuple(hidden.shape)}.")
        batch, sequence, _ = x.shape
        if context.phase not in self.phases:
            return hidden

        positions = torch.zeros((batch, sequence), dtype=torch.bool, device=x.device)
        if self.positions == "all":
            positions[:] = True
        elif self.positions == "last":
            positions[:, -1] = True
        elif self.positions == "prefill_last" and context.phase == "prefill":
            positions[:, -1] = True
        elif self.positions == "decode" and context.phase == "decode":
            positions[:] = True
        if self.selector is not None:
            selected = _mask_tensor(self.selector(x, context), batch, sequence, x.device)
            positions = positions & selected
        if not positions.any():
            return hidden

        if self.gate_scope == "request":
            if self.name not in gate_cache:
                if context.phase != "prefill":
                    raise RuntimeError(
                        f"Request-scoped gate '{self.name}' was first evaluated during decode. "
                        "Run prefill inside the same steering session."
                    )
                decision = self.gate(x[:, -1:, :], context)
                gate_cache[self.name] = _mask_tensor(decision, batch, 1, x.device)[:, 0].detach()
            request_mask = gate_cache[self.name].to(device=x.device, dtype=torch.bool)
            if request_mask.shape[0] != batch:
                raise RuntimeError("Cached request gate batch size changed during generation.")
            gate_mask = request_mask[:, None].expand(batch, sequence)
        else:
            gate_mask = _mask_tensor(self.gate(x, context), batch, sequence, x.device)

        active = positions & gate_mask
        if not active.any():
            return hidden
        transformed = self.transform.apply(x, self.vector, self.strength, context)
        output = torch.where(active.unsqueeze(-1), transformed, x)
        return output.squeeze(0) if squeeze_batch else output

@dataclass
class SteeringPipeline:
    rules: Sequence[SteeringRule]
    name: str = "unnamed-pipeline"

    def __post_init__(self):
        names = [rule.name for rule in self.rules]
        if len(names) != len(set(names)):
            raise ValueError("Steering rule names must be unique within a pipeline.")

    def by_target(self) -> dict[str, list[SteeringRule]]:
        grouped: dict[str, list[SteeringRule]] = {}
        for rule in self.rules:
            grouped.setdefault(rule.target, []).append(rule)
        return grouped

    def manifest(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "rules": [
                {"name": rule.name, "target": rule.target, "strength": rule.strength,
                 "positions": rule.positions, "phases": list(rule.phases),
                 "gate_scope": rule.gate_scope, "gate": type(rule.gate).__name__,
                 "transform": type(rule.transform).__name__, "hook_type": rule.hook_type,
                 "selector": type(rule.selector).__name__ if rule.selector is not None else None,
                 "metadata": rule.metadata}
                for rule in self.rules
            ],
        }
