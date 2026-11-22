"""Read-only model structure inspection for steering-target discovery."""
from __future__ import annotations

from typing import Any


def inspect_model(runner: Any) -> dict[str, Any]:
    model = runner.model
    config = getattr(model, "config", None)
    text_config = getattr(config, "text_config", config)
    layers = getattr(runner, "decoder_layers", None)
    if layers is None:
        raise RuntimeError("Runner does not expose decoder_layers for inspection.")
    hidden_size = getattr(text_config, "hidden_size", None)
    model_type = getattr(config, "model_type", type(model).__name__)
    layer_profiles = []
    for index, layer in enumerate(layers):
        targets = {"decoder_block_output": type(layer).__name__}
        for attr in ("self_attn", "mlp"):
            module = getattr(layer, attr, None)
            if module is not None:
                targets[attr] = type(module).__name__
        layer_profiles.append({"index": index, "module_type": type(layer).__name__, "targets": targets})
    return {
        "model_name": getattr(runner, "model_name", None),
        "model_class": type(model).__name__,
        "model_type": model_type,
        "num_decoder_layers": len(layers),
        "hidden_size": hidden_size,
        "discovered_module_targets": sorted({target for item in layer_profiles for target in item["targets"]}),
        "supported_intervention_targets": ["decoder_block_output"],
        "layer_profiles": layer_profiles,
        "active_hook_target": "decoder_block_output",
        "note": "Inspection is read-only. Current runtime steering hook supports decoder block output only; attention/MLP are discovered, not yet hooked.",
    }
