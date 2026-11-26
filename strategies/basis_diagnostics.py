"""Diagnostics for multi-atom, same-layer steering bases."""
from __future__ import annotations

import math
from typing import Any

import torch

from strategies.vector_basis import normalize_atom


def diagnose_basis(
    basis_bank: dict[str, dict[int, torch.Tensor]],
    support: dict[str, int] | None = None,
    redundancy_threshold: float = 0.98,
) -> dict[str, Any]:
    if not basis_bank:
        raise ValueError("Basis diagnostics require at least one atom.")
    if not 0.0 < redundancy_threshold <= 1.0:
        raise ValueError("redundancy_threshold must be in (0, 1].")

    layers = sorted({int(layer) for values in basis_bank.values() for layer in values})
    reports: dict[str, Any] = {}
    for layer in layers:
        modes = sorted(mode for mode, values in basis_bank.items() if layer in values)
        atoms = [normalize_atom(basis_bank[mode][layer]) for mode in modes]
        dimensions = sorted({int(atom.numel()) for atom in atoms})
        if len(dimensions) != 1:
            reports[str(layer)] = {
                "passed": False, "modes": modes, "dimensions": dimensions,
                "reason": "dimension_mismatch",
            }
            continue

        matrix = torch.stack(atoms)
        cosine = matrix @ matrix.T
        pairs = []
        for i, left in enumerate(modes):
            for j in range(i + 1, len(modes)):
                value = float(cosine[i, j])
                pairs.append({
                    "left": left, "right": modes[j], "cosine": value,
                    "redundant": abs(value) >= redundancy_threshold,
                })

        singular = torch.linalg.svdvals(matrix)
        positive = singular[singular > 1e-8]
        if positive.numel():
            probabilities = positive / positive.sum()
            effective_rank = float(torch.exp(-(probabilities * torch.log(probabilities)).sum()))
            condition = (
                float(singular.max() / singular.min())
                if singular.numel() and float(singular.min()) > 1e-8 else None
            )
        else:
            effective_rank = 0.0
            condition = None

        reports[str(layer)] = {
            "passed": bool(torch.isfinite(matrix).all()),
            "modes": modes,
            "atom_count": len(modes),
            "dimension": dimensions[0],
            "support": {mode: int((support or {}).get(mode, 0)) for mode in modes},
            "pairwise_cosine": pairs,
            "redundant_pairs": [item for item in pairs if item["redundant"]],
            "effective_rank": effective_rank,
            "condition_number": condition if condition is None or math.isfinite(condition) else None,
            "rank": int(positive.numel()),
            "rank_deficient": bool(positive.numel() < min(matrix.shape)),
            "singular_values": [float(value) for value in singular],
        }

    return {
        "schema_version": 1,
        "passed": all(value.get("passed", False) for value in reports.values()),
        "redundancy_threshold": float(redundancy_threshold),
        "layers": reports,
        "notes": (
            "Atoms are compared only within the same decoder layer. Diagnostics do not "
            "orthogonalize or silently rotate the semantic error-mode directions."
        ),
    }


def diagnose_cross_fold_stability(
    full_basis: dict[str, torch.Tensor],
    fold_bases: dict[int, dict[str, torch.Tensor]],
    min_mean_cosine: float = 0.8,
    min_fold_cosine: float = 0.5,
) -> dict[str, Any]:
    """Compare OOF-training-fold atoms with the final Fit-built atom."""
    if not full_basis or not fold_bases:
        return {"passed": False, "reason": "missing_full_or_fold_basis", "atoms": {}}
    reports: dict[str, Any] = {}
    for mode, reference in full_basis.items():
        ref = normalize_atom(reference)
        cosines = []
        missing_folds = []
        for fold, values in sorted(fold_bases.items()):
            if mode not in values:
                missing_folds.append(int(fold))
                continue
            atom = normalize_atom(values[mode])
            if atom.shape != ref.shape:
                missing_folds.append(int(fold))
                continue
            cosines.append(float(torch.dot(ref, atom).clamp(-1.0, 1.0)))
        mean_cosine = sum(cosines) / len(cosines) if cosines else None
        min_cosine = min(cosines) if cosines else None
        max_cosine = max(cosines) if cosines else None
        stable = (
            not missing_folds
            and mean_cosine is not None
            and min_cosine is not None
            and mean_cosine >= min_mean_cosine
            and min_cosine >= min_fold_cosine
        )
        reports[mode] = {
            "fold_cosines": cosines,
            "mean_cosine": mean_cosine,
            "min_cosine": min_cosine,
            "max_cosine": max_cosine,
            "missing_folds": missing_folds,
            "stable": stable,
        }
    return {
        "passed": all(value["stable"] for value in reports.values()),
        "min_mean_cosine": float(min_mean_cosine),
        "min_fold_cosine": float(min_fold_cosine),
        "atoms": reports,
        "note": "Signed cosine is used because a sign flip reverses the steering intervention.",
    }
