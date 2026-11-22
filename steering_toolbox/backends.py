"""Optional external backends: detect availability without importing them."""
from __future__ import annotations
import importlib.util

BACKENDS = {
    "native_hf_hooks": {
        "package": None, "surface": "state", "modalities": ["LLM", "VLM"],
        "purpose": "Minimal request-scoped PyTorch forward hooks", "status": "included",
        "url": "https://huggingface.co/docs/transformers/",
    },
    "pyvene": {
        "package": "pyvene", "surface": "state", "modalities": ["LLM", "VLM", "general PyTorch"],
        "purpose": "Composable, serializable interventions at arbitrary model components",
        "status": "optional", "url": "https://github.com/stanfordnlp/pyvene",
    },
    "nnsight": {
        "package": "nnsight", "surface": "state", "modalities": ["LLM", "VLM"],
        "purpose": "Remote/local activation tracing and intervention",
        "status": "optional", "url": "https://github.com/ndif-team/nnsight",
    },
    "transformer_lens": {
        "package": "transformer_lens", "surface": "state", "modalities": ["decoder-only LLM"],
        "purpose": "Research hooks, activation cache and mechanistic interpretability",
        "status": "optional", "url": "https://github.com/TransformerLensOrg/TransformerLens",
    },
    "sae_lens": {
        "package": "sae_lens", "surface": "state", "modalities": ["LLM", "compatible PyTorch VLM layers"],
        "purpose": "Load/analyse/train SAEs and expose feature encode/decode",
        "status": "optional", "url": "https://github.com/decoderesearch/SAELens",
    },
    "vllm_lens": {
        "package": "vllm_lens", "surface": "state", "modalities": ["LLM serving"],
        "purpose": "Per-request activation capture, steering vectors and hooks in vLLM",
        "status": "optional", "url": "https://github.com/UKGovernmentBEIS/vllm-lens",
    },
    "ai_steerability_360": {
        "package": None, "detect": False, "surface": "input/structure/state/output",
        "modalities": ["LLM", "model-dependent VLM"],
        "purpose": "Composable estimator-selector-transform-gate pipelines and evaluation",
        "status": "external toolkit; install and verify upstream", "url": "https://github.com/IBM/AISteer360",
    },
    "easyedit2": {
        "package": None, "detect": False, "surface": "state/structure",
        "modalities": ["LLM", "model-dependent VLM"],
        "purpose": "Unified inference-time steering and model-editing workflows",
        "status": "external toolkit; install and verify upstream", "url": "https://github.com/zjunlp/EasyEdit",
    },
    "vlm_lens": {
        "package": None, "detect": False, "surface": "state", "modalities": ["VLM"],
        "purpose": "Extract and inspect vision-language model internal representations",
        "status": "external research tool; install and verify upstream", "url": "https://github.com/compling-wat/vlm-lens",
    },
}

def available_backends() -> dict[str, dict]:
    result = {}
    for name, spec in BACKENDS.items():
        if spec.get("detect", True):
            available = spec["package"] is None or importlib.util.find_spec(spec["package"]) is not None
        else:
            available = None  # Manual install / compatibility check; no guessed import name.
        result[name] = {**spec, "available": available}
    return result
