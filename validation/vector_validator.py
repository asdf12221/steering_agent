"""Fail-closed structural checks for candidate steering vectors."""
from __future__ import annotations

from typing import Any

import torch


def validate_vector(vector: torch.Tensor, expected_dim: int | None = None) -> dict[str, Any]:
    value = vector.detach().float().reshape(-1)
    finite = bool(torch.isfinite(value).all())
    norm = float(torch.linalg.vector_norm(value)) if finite else 0.0
    dimension_ok = expected_dim is None or value.numel() == expected_dim
    return {
        "passed": bool(finite and dimension_ok and norm > 1e-8),
        "finite": finite,
        "dimension": int(value.numel()),
        "expected_dimension": expected_dim,
        "dimension_ok": bool(dimension_ok),
        "norm": norm,
        "reason": (
            "ok" if finite and dimension_ok and norm > 1e-8
            else "non_finite" if not finite
            else "dimension_mismatch" if not dimension_ok
            else "zero_or_near_zero_vector"
        ),
    }
