"""Activation- and output-space transforms."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence
import torch

def _vector_for(hidden: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    vector = torch.as_tensor(vector, device=hidden.device, dtype=hidden.dtype)
    if vector.ndim == 1:
        if vector.shape[0] != hidden.shape[-1]:
            raise ValueError("Steering vector hidden dimension does not match activation.")
        return vector.view(*([1] * (hidden.ndim - 1)), -1)
    if vector.ndim == 2:
        if vector.shape[-1] != hidden.shape[-1]:
            raise ValueError("Position-wise steering vector hidden dimension mismatch.")
        if hidden.ndim == 2:
            if vector.shape[0] == 1:
                return vector.view(1, -1)
            if vector.shape[0] == hidden.shape[0]:
                return vector
            raise ValueError("Position-wise vectors for 2D activations must have one row or match the batch.")
        if vector.shape[0] == 1:
            return vector.view(1, 1, -1)
        if hidden.ndim != 3:
            raise ValueError("Position-wise vectors require [batch, sequence, hidden] activations.")
        if vector.shape[0] < hidden.shape[1]:
            raise ValueError(
                f"Position-wise vector has {vector.shape[0]} positions, "
                f"but activation has {hidden.shape[1]}."
            )
        return vector[:hidden.shape[1]].unsqueeze(0)
    raise ValueError("Steering vector must have shape [hidden] or [sequence, hidden].")

@dataclass
class AdditiveTransform:
    """Add a direction, optionally matching its norm to each token activation."""
    norm_match: bool = False
    max_norm_ratio: float | None = None

    def apply(self, hidden: torch.Tensor, vector: torch.Tensor, strength: float, context=None):
        direction = _vector_for(hidden, vector)
        if self.norm_match:
            direction_norm = torch.linalg.vector_norm(direction, dim=-1, keepdim=True).clamp_min(1e-8)
            hidden_norm = torch.linalg.vector_norm(hidden, dim=-1, keepdim=True)
            delta = direction * (float(strength) * hidden_norm / direction_norm)
        else:
            delta = float(strength) * direction
        if self.max_norm_ratio is not None:
            if self.max_norm_ratio < 0:
                raise ValueError("max_norm_ratio must be non-negative.")
            delta_norm = torch.linalg.vector_norm(delta, dim=-1, keepdim=True).clamp_min(1e-8)
            limit = self.max_norm_ratio * torch.linalg.vector_norm(hidden, dim=-1, keepdim=True)
            delta = delta * torch.clamp(limit / delta_norm, max=1.0)
        return hidden + delta

@dataclass
class ProjectionRemovalTransform:
    """Remove a scaled component parallel to a unit direction."""
    def apply(self, hidden: torch.Tensor, vector: torch.Tensor, strength: float, context=None):
        direction = _vector_for(hidden, vector)
        direction = direction / torch.linalg.vector_norm(direction, dim=-1, keepdim=True).clamp_min(1e-8)
        component = torch.sum(hidden * direction, dim=-1, keepdim=True) * direction
        return hidden - float(strength) * component

@dataclass
class SAEFeatureTransform:
    """Intervene on selected SAE features using a user-supplied encode/decode object.

    The SAE must expose encode(tensor) and decode(tensor). This deliberately
    avoids assuming one SAELens checkpoint's centering or API conventions.
    """
    sae: object
    feature_indices: Sequence[int]
    feature_delta: float = 1.0

    def apply(self, hidden: torch.Tensor, vector=None, strength: float = 1.0, context=None):
        latent = self.sae.encode(hidden)
        if isinstance(latent, (tuple, list)):
            latent = latent[0]
        updated = latent.clone()
        indices = torch.as_tensor(self.feature_indices, device=updated.device, dtype=torch.long)
        updated[..., indices] = updated[..., indices] + float(self.feature_delta) * float(strength)
        decoded = self.sae.decode(updated)
        if isinstance(decoded, (tuple, list)):
            decoded = decoded[0]
        if decoded.shape != hidden.shape:
            raise ValueError("SAE decode output shape must match the residual activation shape.")
        return decoded

def apply_logit_bias(logits: torch.Tensor, token_ids: Sequence[int], bias: float) -> torch.Tensor:
    """Return logits with a constant bias added to selected vocabulary IDs."""
    if logits.ndim < 2:
        raise ValueError("logits must include a vocabulary dimension.")
    if not token_ids:
        return logits
    result = logits.clone()
    ids = torch.as_tensor(token_ids, device=logits.device, dtype=torch.long)
    if torch.any(ids < 0) or torch.any(ids >= logits.shape[-1]):
        raise ValueError("A token ID is outside the vocabulary range.")
    result[..., ids] += float(bias)
    return result


@dataclass
class HeadwiseAdditiveTransform:
    """Add per-head directions to a flattened pre-output-projection activation."""
    num_heads: int
    selected_heads: Sequence[int]
    norm_match: bool = False
    max_norm_ratio: float | None = None

    def apply(self, hidden: torch.Tensor, vector: torch.Tensor, strength: float, context=None):
        if hidden.shape[-1] % self.num_heads:
            raise ValueError("Hidden dimension must be divisible by num_heads.")
        head_dim = hidden.shape[-1] // self.num_heads
        directions = torch.as_tensor(vector, device=hidden.device, dtype=hidden.dtype)
        if directions.shape != (self.num_heads, head_dim):
            raise ValueError("Head directions must have shape [num_heads, head_dim].")
        selected = tuple(int(i) for i in self.selected_heads)
        if not selected or min(selected) < 0 or max(selected) >= self.num_heads:
            raise ValueError("selected_heads must contain valid head indices.")
        x = hidden.reshape(*hidden.shape[:-1], self.num_heads, head_dim)
        direction = directions[list(selected)]
        delta = torch.zeros_like(x)
        if self.norm_match:
            norms = torch.linalg.vector_norm(x[..., list(selected), :], dim=-1, keepdim=True)
            unit = direction / torch.linalg.vector_norm(direction, dim=-1, keepdim=True).clamp_min(1e-8)
            delta[..., list(selected), :] = float(strength) * norms * unit
        else:
            delta[..., list(selected), :] = float(strength) * direction
        if self.max_norm_ratio is not None:
            if self.max_norm_ratio < 0:
                raise ValueError("max_norm_ratio must be non-negative.")
            delta_norm = torch.linalg.vector_norm(delta, dim=-1, keepdim=True).clamp_min(1e-8)
            limit = self.max_norm_ratio * torch.linalg.vector_norm(x, dim=-1, keepdim=True)
            delta = delta * torch.clamp(limit / delta_norm, max=1.0)
        return (x + delta).reshape_as(hidden)


@dataclass
class TokenAdaptiveAdditiveTransform:
    """Scale steering independently per token using a supplied sensitivity map."""
    sensitivity_key: str = "token_sensitivity"
    min_scale: float = 0.0
    max_scale: float = 1.0
    sensitivity_min: float = 0.0
    sensitivity_max: float = 1.0
    norm_match: bool = False
    max_norm_ratio: float | None = None

    def apply(self, hidden: torch.Tensor, vector: torch.Tensor, strength: float, context=None):
        if context is None or self.sensitivity_key not in context.metadata:
            raise ValueError(f"Missing {self.sensitivity_key!r} in steering session metadata.")
        if not 0 <= self.min_scale <= self.max_scale:
            raise ValueError("Require 0 <= min_scale <= max_scale.")
        if self.sensitivity_max <= self.sensitivity_min:
            raise ValueError("sensitivity_max must exceed sensitivity_min.")
        direction = _vector_for(hidden, vector)
        scores = torch.as_tensor(
            context.metadata[self.sensitivity_key], device=hidden.device, dtype=hidden.dtype
        )
        batch, sequence = hidden.shape[0], hidden.shape[1]
        if scores.ndim == 0:
            scores = scores.expand(batch, sequence)
        if scores.ndim == 1:
            if scores.shape[0] == sequence:
                scores = scores.unsqueeze(0).expand(batch, sequence)
            elif scores.shape[0] == batch:
                scores = scores.unsqueeze(1).expand(batch, sequence)
        if scores.ndim == 2 and scores.shape == (batch, 1):
            scores = scores.expand(batch, sequence)
        if scores.shape != (batch, sequence):
            raise ValueError(f"Sensitivity map must broadcast to {(batch, sequence)}.")
        scale = ((scores - self.sensitivity_min) /
                 (self.sensitivity_max - self.sensitivity_min)).clamp(0, 1)
        scale = self.min_scale + scale * (self.max_scale - self.min_scale)
        if self.norm_match:
            direction = direction / torch.linalg.vector_norm(direction, dim=-1, keepdim=True).clamp_min(1e-8)
            delta = direction * torch.linalg.vector_norm(hidden, dim=-1, keepdim=True)
        else:
            delta = direction
        delta = float(strength) * scale.unsqueeze(-1) * delta
        if self.max_norm_ratio is not None:
            if self.max_norm_ratio < 0:
                raise ValueError("max_norm_ratio must be non-negative.")
            delta_norm = torch.linalg.vector_norm(delta, dim=-1, keepdim=True).clamp_min(1e-8)
            limit = self.max_norm_ratio * torch.linalg.vector_norm(hidden, dim=-1, keepdim=True)
            delta = delta * torch.clamp(limit / delta_norm, max=1.0)
        return hidden + delta


@dataclass
class NormPreservingRotationTransform:
    """Rotate each activation toward a target direction while preserving its norm."""
    def apply(self, hidden: torch.Tensor, vector: torch.Tensor, strength: float, context=None):
        if not 0.0 <= float(strength) <= 1.0:
            raise ValueError("Norm-preserving rotation strength must be in [0, 1].")
        direction = _vector_for(hidden, vector)
        direction_norm = torch.linalg.vector_norm(direction, dim=-1, keepdim=True)
        if torch.any(direction_norm < 1e-8):
            raise ValueError("Target direction must be non-zero.")
        target = direction / direction_norm
        hidden_norm = torch.linalg.vector_norm(hidden, dim=-1, keepdim=True)
        unit = hidden / hidden_norm.clamp_min(1e-8)
        cosine = torch.sum(unit * target, dim=-1, keepdim=True).clamp(-1.0, 1.0)
        orthogonal = target - cosine * unit
        orth_norm = torch.linalg.vector_norm(orthogonal, dim=-1, keepdim=True)
        # Stable fallback for parallel/anti-parallel vectors; the rotation angle is zero or pi.
        axis = torch.argmin(unit.abs(), dim=-1)
        basis = torch.nn.functional.one_hot(axis, num_classes=unit.shape[-1]).to(unit.dtype)
        fallback = basis - torch.sum(basis * unit, dim=-1, keepdim=True) * unit
        fallback = fallback / torch.linalg.vector_norm(fallback, dim=-1, keepdim=True).clamp_min(1e-8)
        orthogonal_unit = torch.where(
            orth_norm > 1e-8,
            orthogonal / orth_norm.clamp_min(1e-8),
            fallback,
        )
        angle = torch.acos(cosine) * float(strength)
        rotated = torch.cos(angle) * unit + torch.sin(angle) * orthogonal_unit
        return rotated * hidden_norm


@dataclass
class LowRankInterventionTransform:
    """Apply a fitted low-rank affine residual map to hidden representations."""
    left_factor: torch.Tensor
    right_factor: torch.Tensor
    center: torch.Tensor
    offset: torch.Tensor
    explained_energy: float = 0.0
    owns_parameters: bool = True

    def apply(self, hidden: torch.Tensor, vector=None, strength: float = 1.0, context=None):
        left = self.left_factor.to(device=hidden.device, dtype=hidden.dtype)
        right = self.right_factor.to(device=hidden.device, dtype=hidden.dtype)
        center = self.center.to(device=hidden.device, dtype=hidden.dtype)
        offset = self.offset.to(device=hidden.device, dtype=hidden.dtype)
        if left.shape[0] != hidden.shape[-1] or right.shape[1] != hidden.shape[-1]:
            raise ValueError("Low-rank factors do not match the activation hidden dimension.")
        delta = (hidden - center) @ left @ right + offset
        return hidden + float(strength) * delta
