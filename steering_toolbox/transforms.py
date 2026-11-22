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
