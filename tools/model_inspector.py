"""Read-only model structure inspection for steering-target discovery."""
from __future__ import annotations

from typing import Any


def inspect_model(runner: Any, enable_dual_pathway: bool = False) -> dict[str, Any]:
    model = runner.model
    config = getattr(model, "config", None)
    text_config = getattr(config, "text_config", config)
    layers = getattr(runner, "decoder_layers", None)
    if layers is None:
        raise RuntimeError("Runner does not expose decoder_layers for inspection.")
    hidden_size = getattr(text_config, "hidden_size", None)
    num_attention_heads = getattr(text_config, "num_attention_heads", None)
    model_type = getattr(config, "model_type", type(model).__name__)
    layer_profiles = []
    for index, layer in enumerate(layers):
        targets = {"decoder_block_output": type(layer).__name__}
        for attr in ("self_attn", "mlp"):
            module = getattr(layer, attr, None)
            if module is not None:
                targets[attr] = type(module).__name__
        layer_profiles.append({"index": index, "module_type": type(layer).__name__, "targets": targets})

    dual_pathway_ready = bool(enable_dual_pathway or getattr(runner, "supports_dual_pathway", False))
    supported_targets = ["decoder_block_output"]
    if dual_pathway_ready:
        supported_targets.append("visual_token_residual")
        if any("self_attn" in item["targets"] for item in layer_profiles):
            supported_targets.append("self_attn_heads")

    return {
        "model_name": getattr(runner, "model_name", None),
        "model_class": type(model).__name__,
        "model_type": model_type,
        "num_decoder_layers": len(layers),
        "hidden_size": hidden_size,
        "num_attention_heads": num_attention_heads,
        "discovered_module_targets": sorted({target for item in layer_profiles for target in item["targets"]}),
        "supported_intervention_targets": supported_targets,
        "layer_profiles": layer_profiles,
        "active_hook_target": "dual_pathway_cross_modal" if dual_pathway_ready else "decoder_block_output",
        "dual_pathway_enabled": dual_pathway_ready,
        "note": (
            "Dual-pathway cross-modal hooks active: decoder_block_output, visual_token_residual, and self_attn_heads."
            if dual_pathway_ready
            else "Inspection is read-only. Current runtime steering hook supports decoder block output only; attention/MLP are discovered, not yet hooked."
        ),
    }
