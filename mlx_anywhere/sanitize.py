"""
Model-specific weight key sanitization.

Converts HuggingFace weight key names to MLX-compatible names,
and handles tensor reshaping (e.g. MoE expert splitting).
"""

import numpy as np
from typing import Iterator


def _noop(weights: dict) -> Iterator[tuple[str, np.ndarray]]:
    for k, v in weights.items():
        if "rotary_emb.inv_freq" not in k:
            yield k, v


def _gemma4(weights: dict) -> Iterator[tuple[str, np.ndarray]]:
    """
    Gemma 4 sanitization (dense 31B and 26B MoE):
      1. Strip leading 'model.'
      2. Remap language_model.X -> language_model.model.X
      3. Split MoE gate_up_proj -> gate_proj + up_proj
      4. Rename experts.down_proj -> experts.switch_glu.down_proj.weight
    """
    for k, v in weights.items():
        if "rotary_emb.inv_freq" in k or "rotary_emb" in k:
            continue
        if any(s in k for s in ["input_max", "input_min", "output_max", "output_min"]):
            continue

        if k.startswith("model."):
            k = k[len("model."):]
        if k.startswith("language_model.") and not k.startswith("language_model.model."):
            k = "language_model.model." + k[len("language_model."):]

        if k.endswith(".experts.gate_up_proj"):
            v = v.swapaxes(-1, -2)
            mid = v.shape[-1] // 2
            base = k[: -len(".experts.gate_up_proj")]
            yield base + ".experts.switch_glu.gate_proj.weight", v[..., :mid].swapaxes(-1, -2)
            yield base + ".experts.switch_glu.up_proj.weight",   v[..., mid:].swapaxes(-1, -2)
            continue

        if k.endswith(".experts.down_proj"):
            k = k[: -len(".experts.down_proj")] + ".experts.switch_glu.down_proj.weight"

        yield k, v


def _llama(weights: dict) -> Iterator[tuple[str, np.ndarray]]:
    """Llama / Mistral: strip 'model.' prefix."""
    for k, v in weights.items():
        if "rotary_emb.inv_freq" in k:
            continue
        yield k, v


# Registry: model_type -> sanitizer
_SANITIZERS = {
    "gemma4":  _gemma4,
    "llama":   _llama,
    "mistral": _llama,
}


def sanitize(weights: dict, model_type: str) -> dict:
    """Apply model-specific key renaming and tensor reshaping."""
    fn = _SANITIZERS.get(model_type, _noop)
    return dict(fn(weights))
