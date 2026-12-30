"""Validate the official MOSS-Image-Base bundle without executing Hub code."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from ..utils.errors import ServiceError
from .image_bundle import component_sources, read_config, validate_weights

PROFILE_ID = "moss_image_base"
FEATURE_VERSION = "moss_image_sft_v1"
ENCODING_VERSION = "moss_image_prompt_v1"
CHECKPOINT_FORMAT = "diffsynth_moss_image_v1"
TARGETS = {"proj.q", "proj.k", "proj.v", "proj.o", "proj.ffn_up_gate", "proj.ffn_down"}
_COMPONENTS = {
    "transformer": "MOSSImageTransformer",
    "text_encoder": "Qwen3_5Model",
    "vae": "AutoencoderKLFlux2",
    "tokenizer": "Qwen2Tokenizer",
}


def sources(mode: str, paths: dict[str, str]) -> Iterator[tuple[Path, Path]]:
    return component_sources(mode, paths, _COMPONENTS, "MOSS-Image-Base")


def validate_bundle(files: Path) -> None:
    """Check the same files that the fixed DiffSynth implementation will see."""
    index = read_config(files / "model_index.json")
    if index.get("_class_name") != "MOSSImagePipeline":
        raise ServiceError(400, "model_index.json 与 MOSS-Image-Base 不匹配")
    for name, expected in _COMPONENTS.items():
        component = index.get(name)
        if not isinstance(component, list) or len(component) != 2 or component[1] != expected:
            raise ServiceError(400, f"model_index.json 中 {name} 应为 {expected}")
    dit = read_config(files / "transformer/config.json")
    required = {
        "_class_name": _COMPONENTS["transformer"], "num_layers": 42, "num_heads": 24,
        "dim": 3072, "ffn_dim": 8192, "latent_channels": 128, "text_dim": 4096,
    }
    if any(dit.get(k) != v for k, v in required.items()):
        raise ServiceError(400, "transformer 与 MOSS-Image-Base 的 42 层 DiT 不匹配")
    vae = read_config(files / "vae/config.json")
    if (vae.get("_class_name") != _COMPONENTS["vae"] or vae.get("latent_channels") != 32
            or vae.get("in_channels") != 3 or vae.get("out_channels") != 3 or vae.get("patch_size") != [2, 2]):
        raise ServiceError(400, "vae 与 MOSS-Image-Base 的 Flux2 RGB VAE 不匹配")
    encoder = read_config(files / "text_encoder/config.json")
    text = encoder.get("text_config")
    if (encoder.get("model_type") != "qwen3_5" or not isinstance(text, dict)
            or text.get("hidden_size") != 4096 or text.get("num_hidden_layers") != 32):
        raise ServiceError(400, "text_encoder 与 MOSS-Image-Base 的 Qwen3.5 编码器不匹配")
    tokenizer = files / "tokenizer"
    config = read_config(tokenizer / "tokenizer_config.json")
    if (config.get("tokenizer_class") != _COMPONENTS["tokenizer"]
            or not isinstance(read_config(tokenizer / "tokenizer.json").get("model"), dict)
            or not (config.get("chat_template") or (tokenizer / "chat_template.jinja").is_file())):
        raise ServiceError(400, "MOSS 缺少有效的 Qwen2 tokenizer 或 chat_template")
    for name in ("transformer", "text_encoder", "vae"):
        validate_weights(files / name)
