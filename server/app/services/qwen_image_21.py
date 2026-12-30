"""Validate local Qwen-Image-2.1 bundles without importing GPU libraries."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from ..utils.errors import ServiceError
from .image_bundle import component_sources, read_config, validate_weights

PROFILE_ID = "qwen_image_21"
# The P3 image inherits the P2 encoder. Only accept this alias after the Agent has
# checked the selected image's digest and its encoder_digest label on the nodes.
P2_ENCODER = "sha256:8fb98c803bab672f562268cff9e5ba2e6da959f7a69ff94b327635f849b14d38"


def encoder_digest(image_digest: str, reported: str | None) -> str:
    if reported is None or reported == image_digest:
        return image_digest
    if reported != P2_ENCODER:
        raise ServiceError(409, "镜像的 Qwen 验证词编码版本未经确认，请检查 Agent 和镜像标签")
    return reported


_COMPONENTS = {
    "transformer": "QwenImage21Transformer2DModel",
    "text_encoder": "Qwen3VLForConditionalGeneration",
    "vae": "AutoencoderKLQwenImage21",
    "processor": "Qwen3VLProcessor",
}
# Standard and Turbo share the component classes. Reject known Turbo shards even
# when a snapshot is renamed. Source: Qwen/Qwen-Image-2.1-Turbo/transformer on HF.
TURBO_SHARDS = {
    "6cccd922767f01694461bdcf1f34ea7b771f3442e4d5e338ea9aa55277431cc0",
    "69f53ebb063d2f606bdaff7e22e0e2144f28d978d73dc75e6e4293fc5982eab5",
}


def sources(mode: str, paths: dict[str, str]) -> Iterator[tuple[Path, Path]]:
    return component_sources(mode, paths, _COMPONENTS, "Qwen-Image-2.1")


def validate_bundle(files: Path) -> None:
    """Validate what will be visible inside the container, before publishing the mount."""
    index = read_config(files / "model_index.json")
    if index.get("_class_name") != "QwenImage21Pipeline":
        raise ServiceError(400, "model_index.json 与 Qwen-Image-2.1 标准版不匹配")
    for name, expected in _COMPONENTS.items():
        component = index.get(name)
        if not isinstance(component, list) or len(component) != 2 or component[1] != expected:
            raise ServiceError(400, f"model_index.json 中 {name} 应为 {expected}")
    dit = read_config(files / "transformer/config.json")
    if (dit.get("_class_name") != _COMPONENTS["transformer"] or dit.get("num_layers") != 32
            or dit.get("in_channels") != 64 or dit.get("context_in_dim", 4096) != 4096):
        raise ServiceError(400, "transformer 与 Qwen-Image-2.1 32 层 DiT 不匹配")
    vae = read_config(files / "vae/config.json")
    if (vae.get("_class_name") != _COMPONENTS["vae"] or vae.get("z_dim") != 64
            or vae.get("in_channels") != 4 or vae.get("out_channels") != 4):
        raise ServiceError(400, "vae 与 Qwen-Image-2.1 的 64 通道 RGBA VAE 不匹配")
    encoder = read_config(files / "text_encoder/config.json")
    text = encoder.get("text_config")
    if (encoder.get("model_type") != "qwen3_vl" or not isinstance(text, dict)
            or text.get("hidden_size") != 4096 or text.get("num_hidden_layers") != 36):
        raise ServiceError(400, "text_encoder 与 Qwen3-VL-8B 不匹配")
    processor = files / "processor"
    tokenizer = read_config(processor / "tokenizer_config.json")
    if read_config(processor / "preprocessor_config.json").get("processor_class") != _COMPONENTS["processor"]:
        raise ServiceError(400, "processor 与 Qwen3-VL 不匹配")
    if not (processor / "tokenizer.json").is_file() and not all(
        (processor / f).is_file() for f in ("vocab.json", "merges.txt")
    ):
        raise ServiceError(400, "processor 缺少 tokenizer.json 或 vocab.json 与 merges.txt")
    if not tokenizer.get("chat_template") and not (processor / "chat_template.jinja").is_file():
        raise ServiceError(400, "processor 缺少 chat_template")
    for name in ("transformer", "text_encoder", "vae"):
        validate_weights(files / name)
