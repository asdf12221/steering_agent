"""Steering artifact estimators."""
from __future__ import annotations
from dataclasses import dataclass
import torch

def _as_tensor(value) -> torch.Tensor:
    return torch.as_tensor(value, dtype=torch.float32)

def _pool(states: torch.Tensor, pooling: str) -> torch.Tensor:
    if states.ndim == 2:
        return states
    if states.ndim != 3:
        raise ValueError("Activations must have shape [examples, hidden] or [examples, sequence, hidden].")
    if pooling == "last":
        return states[:, -1, :]
    if pooling == "mean":
        return states.mean(dim=1)
    if pooling == "none":
        raise ValueError("'none' pooling preserves sequence positions and is only valid for ActAdd.")
    raise ValueError("pooling must be 'last', 'mean', or 'none'.")

@dataclass
class CAAEstimator:
    """Contrastive Activation Addition: mean positive-minus-negative activation."""
    pooling: str = "last"

    def fit(self, positive, negative) -> torch.Tensor:
        pos, neg = _as_tensor(positive), _as_tensor(negative)
        if pos.shape != neg.shape:
            raise ValueError("Positive and negative activation tensors must have identical shapes.")
        if pos.ndim == 1:
            return pos - neg
        if pos.ndim == 2:
            return (pos - neg).mean(dim=0)
        if pos.ndim != 3:
            raise ValueError("Expected [examples, hidden] or [examples, sequence, hidden] activations.")
        if self.pooling == "none":
            return (pos - neg).mean(dim=0)
        return (_pool(pos, self.pooling) - _pool(neg, self.pooling)).mean(dim=0)

@dataclass
class ActAddEstimator:
    """Single-pair, position-aware activation difference (prompt-position vector)."""
    def fit(self, positive, negative) -> torch.Tensor:
        pos, neg = _as_tensor(positive), _as_tensor(negative)
        if pos.shape != neg.shape:
            raise ValueError("Positive and negative activation tensors must have identical shapes.")
        if pos.ndim not in (1, 2):
            raise ValueError("ActAdd expects one activation [hidden] or [sequence, hidden] per prompt.")
        return pos - neg

@dataclass
class RidgeDirectionEstimator:
    """Dual-ridge discriminative direction; labels 1 should indicate the target state."""
    ridge: float = 1.0
    normalize: bool = True

    def fit(self, states, labels) -> torch.Tensor:
        x = _as_tensor(states)
        y = _as_tensor(labels).reshape(-1)
        if x.ndim != 2 or x.shape[0] != y.numel():
            raise ValueError("states must be [n, hidden] and align with labels.")
        if x.shape[0] < 3:
            raise ValueError("At least three examples are required.")
        if self.ridge <= 0:
            raise ValueError("ridge must be positive.")
        center = x.mean(dim=0)
        centered = x - center
        target = y - y.mean()
        gram = centered @ centered.T
        dual = torch.linalg.solve(
            gram + self.ridge * torch.eye(gram.shape[0], dtype=gram.dtype),
            target,
        )
        direction = centered.T @ dual
        norm = torch.linalg.vector_norm(direction)
        if not torch.isfinite(norm) or float(norm) < 1e-8:
            raise ValueError("The fitted ridge direction is degenerate.")
        return direction / norm if self.normalize else direction
