"""Dual-pathway cross-modal spatial steering primitives and hook orchestration.

Implements the three complementary intervention primitives routed by the
diagnosis-driven spatial steering agent:
  1. ``visual_token_amplification`` — amplifies distributed spatial ordering
     signals across visual tokens (including background/context tokens).
  2. ``spatial_attention_recalibration`` — boosts spatially sensitive attention
     heads and dampens sink-dominated heads inside ``layer.self_attn``.
  3. ``gated_decoder_residual`` — applies fit-calibrated correctness-probe
     gated residual steering at decoder block outputs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import torch

from strategies.prompt_correctness import fit_correctness_probe, score_prompt_state
from validation.hook_validator import (
    permute_visual_tokens_hidden,
    recalibrate_attention_heads,
    steer_module_output,
    steer_visual_tokens,
)


@dataclass
class DualPathwaySteeringSpec:
    """Complete specification for a dual-pathway cross-modal intervention."""

    active_primitives: tuple[str, ...] = ("gated_decoder_residual",)
    # Primitive 1: Visual-token spatial representation amplification
    visual_layer: int | None = None
    visual_direction: torch.Tensor | None = None
    visual_strength: float = 0.0
    visual_contrast_gain: float = 0.0
    # Primitive 2: Spatial-sensitive attention head recalibration (self_attn)
    attention_layer: int | None = None
    num_attention_heads: int | None = None
    head_scales: dict[int, float] = field(default_factory=dict)
    head_directions: dict[int, torch.Tensor] | None = None
    attention_strength: float = 0.0
    # Primitive 3: Conditionally gated decoder residual steering
    decoder_layer: int | None = None
    decoder_direction: torch.Tensor | None = None
    decoder_strength: float = 0.0
    gate_probe: dict[str, torch.Tensor] | None = None
    gate_threshold: float | None = None
    # Online null-control hook option (permuted visual tokens)
    permute_visual_seed: int | None = None
    permute_visual_layer: int | None = None

    def summary(self) -> dict[str, Any]:
        return {
            "active_primitives": list(self.active_primitives),
            "visual_layer": self.visual_layer,
            "visual_strength": float(self.visual_strength),
            "visual_contrast_gain": float(self.visual_contrast_gain),
            "attention_layer": self.attention_layer,
            "head_scales": {str(k): float(v) for k, v in self.head_scales.items()},
            "attention_strength": float(self.attention_strength),
            "decoder_layer": self.decoder_layer,
            "decoder_strength": float(self.decoder_strength),
            "gated": self.gate_probe is not None and self.gate_threshold is not None,
            "permute_visual_seed": self.permute_visual_seed,
        }


def build_visual_spatial_direction(
    visual_states: Sequence[torch.Tensor] | torch.Tensor,
    correctness_labels: Sequence[int],
    ridge: float = 1.0,
) -> dict[str, Any]:
    """Construct a distributed visual-token spatial ordering direction on fit data.

    Uses a ridge correctness probe over visual-token representations when both
    classes have >= 2 examples; otherwise falls back to centroid difference.
    """
    matrix = (
        visual_states.detach().float()
        if isinstance(visual_states, torch.Tensor)
        else torch.stack([x.detach().float().reshape(-1) for x in visual_states])
    )
    labels = [int(v) for v in correctness_labels]
    if len(matrix) != len(labels) or not labels:
        raise ValueError("Visual states and correctness labels must have matching non-empty length.")

    probe = fit_correctness_probe(matrix, labels, ridge=ridge)
    if probe is not None:
        return {
            "method": "visual_ridge_probe",
            "direction": probe["direction"],
            "probe": probe,
            "norm": float(torch.linalg.vector_norm(probe["direction"])),
        }

    pos = [matrix[i] for i, y in enumerate(labels) if y == 1]
    neg = [matrix[i] for i, y in enumerate(labels) if y == 0]
    if pos and neg:
        direction = torch.stack(pos).mean(dim=0) - torch.stack(neg).mean(dim=0)
    else:
        direction = torch.zeros(matrix.shape[1], dtype=torch.float32)
    return {
        "method": "visual_centroid_diff",
        "direction": direction.detach().float().cpu(),
        "probe": None,
        "norm": float(torch.linalg.vector_norm(direction)),
    }


def build_head_recalibration_plan(
    head_ranking: dict[str, Any],
    boost_gain: float = 0.25,
    dampen_gain: float = 0.20,
) -> dict[int, float]:
    """Convert diagnosed spatial/sink head rankings into bounded per-head scales.

    Scales stay within ``[0.5, 1.5]`` so attention norms remain stable.
    """
    boost_gain = max(0.0, min(0.5, float(boost_gain)))
    dampen_gain = max(0.0, min(0.5, float(dampen_gain)))
    scales: dict[int, float] = {}
    for head_idx in head_ranking.get("boost_heads", []):
        scales[int(head_idx)] = round(1.0 + boost_gain, 4)
    for head_idx in head_ranking.get("dampen_heads", []):
        if int(head_idx) not in scales:
            scales[int(head_idx)] = round(max(0.5, 1.0 - dampen_gain), 4)
    return scales


def should_apply_decoder_gate(
    prompt_state: torch.Tensor | None,
    gate_probe: dict[str, torch.Tensor] | None,
    gate_threshold: float | None,
) -> bool:
    """Return True if decoder residual steering should fire on this example."""
    if gate_probe is None or gate_threshold is None or prompt_state is None:
        return True
    score = score_prompt_state(prompt_state, gate_probe)
    return score <= float(gate_threshold)


class DualPathwayHookManager:
    """Context manager attaching bounded dual-pathway hooks and guaranteeing cleanup."""

    def __init__(
        self,
        decoder_layers: Sequence[torch.nn.Module],
        spec: DualPathwaySteeringSpec,
        visual_mask: torch.Tensor | None = None,
        decoder_start: int | None = None,
        decoder_end: int | None = None,
        apply_decoder_residual: bool = True,
    ) -> None:
        self.decoder_layers = decoder_layers
        self.spec = spec
        self.visual_mask = visual_mask
        self.decoder_start = decoder_start
        self.decoder_end = decoder_end
        self.apply_decoder_residual = apply_decoder_residual
        self._handles: list[Any] = []

    def __enter__(self) -> "DualPathwayHookManager":
        active = set(self.spec.active_primitives)
        n_layers = len(self.decoder_layers)

        # Optional online null-control: permute visual tokens before downstream processing.
        if self.spec.permute_visual_seed is not None and self.visual_mask is not None:
            perm_layer = (
                self.spec.permute_visual_layer
                if self.spec.permute_visual_layer is not None
                else (self.spec.visual_layer if self.spec.visual_layer is not None else 0)
            )
            if 0 <= perm_layer < n_layers:
                seed = int(self.spec.permute_visual_seed)
                mask = self.visual_mask

                def permute_pre_hook(_module: Any, args: tuple[Any, ...]):
                    if not args or not isinstance(args[0], torch.Tensor):
                        return args
                    hidden = args[0]
                    if hidden.ndim == 3 and hidden.shape[1] == mask.shape[-1]:
                        permuted = permute_visual_tokens_hidden(hidden, mask, seed=seed)
                        return (permuted, *args[1:])
                    return args

                self._handles.append(
                    self.decoder_layers[perm_layer].register_forward_pre_hook(permute_pre_hook)
                )

        # Primitive 1: Distributed visual-token spatial representation amplification.
        if (
            "visual_token_amplification" in active
            and self.spec.visual_layer is not None
            and self.visual_mask is not None
            and (
                (self.spec.visual_direction is not None and self.spec.visual_strength != 0.0)
                or self.spec.visual_contrast_gain != 0.0
            )
        ):
            v_layer = int(self.spec.visual_layer)
            if not (0 <= v_layer < n_layers):
                raise ValueError(f"Invalid visual_layer {v_layer} for {n_layers} layers.")
            v_dir = self.spec.visual_direction
            v_strength = float(self.spec.visual_strength)
            v_contrast = float(self.spec.visual_contrast_gain)
            v_mask = self.visual_mask

            def visual_hook(_module: Any, _inputs: Any, output: Any) -> Any:
                hidden = output[0] if isinstance(output, (tuple, list)) else output
                # Only apply on prefill / full-sequence passes where visual tokens are present.
                if hidden.ndim != 3 or hidden.shape[1] != v_mask.shape[-1]:
                    return output
                updated = steer_visual_tokens(
                    hidden,
                    visual_mask=v_mask,
                    direction=v_dir,
                    strength=v_strength,
                    contrast_gain=v_contrast,
                )
                if isinstance(output, tuple):
                    return (updated, *output[1:])
                if isinstance(output, list):
                    return [updated, *output[1:]]
                return updated

            self._handles.append(self.decoder_layers[v_layer].register_forward_hook(visual_hook))

        # Primitive 2: Spatial-sensitive attention head recalibration (unlocks self_attn).
        if (
            "spatial_attention_recalibration" in active
            and self.spec.attention_layer is not None
            and self.spec.num_attention_heads is not None
            and (self.spec.head_scales or self.spec.head_directions)
            and self.spec.attention_strength != 0.0
        ):
            a_layer = int(self.spec.attention_layer)
            if not (0 <= a_layer < n_layers):
                raise ValueError(f"Invalid attention_layer {a_layer} for {n_layers} layers.")
            attn_module = getattr(self.decoder_layers[a_layer], "self_attn", None)
            if attn_module is None:
                raise RuntimeError(f"Decoder layer {a_layer} does not expose self_attn.")
            num_heads = int(self.spec.num_attention_heads)
            head_scales = dict(self.spec.head_scales)
            head_dirs = self.spec.head_directions
            a_strength = float(self.spec.attention_strength)

            def attn_hook(_module: Any, _inputs: Any, output: Any) -> Any:
                attn_hidden = output[0] if isinstance(output, (tuple, list)) else output
                updated = recalibrate_attention_heads(
                    attn_hidden,
                    num_heads=num_heads,
                    head_scales=head_scales,
                    head_directions=head_dirs,
                    strength=a_strength,
                )
                if isinstance(output, tuple):
                    return (updated, *output[1:])
                if isinstance(output, list):
                    return [updated, *output[1:]]
                return updated

            self._handles.append(attn_module.register_forward_hook(attn_hook))

        # Primitive 3: Conditionally gated decoder residual steering.
        if (
            "gated_decoder_residual" in active
            and self.apply_decoder_residual
            and self.spec.decoder_layer is not None
            and self.spec.decoder_direction is not None
            and self.spec.decoder_strength != 0.0
        ):
            d_layer = int(self.spec.decoder_layer)
            if not (0 <= d_layer < n_layers):
                raise ValueError(f"Invalid decoder_layer {d_layer} for {n_layers} layers.")
            d_dir = self.spec.decoder_direction
            d_strength = float(self.spec.decoder_strength)
            d_start = self.decoder_start
            d_end = self.decoder_end

            def decoder_hook(_module: Any, _inputs: Any, output: Any) -> Any:
                return steer_module_output(
                    output,
                    d_dir,
                    d_strength,
                    start=d_start,
                    end=d_end,
                )

            self._handles.append(self.decoder_layers[d_layer].register_forward_hook(decoder_hook))

        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
