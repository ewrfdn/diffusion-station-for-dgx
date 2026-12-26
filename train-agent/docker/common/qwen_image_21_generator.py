"""One Qwen-Image-2.1 sampler for in-training rounds, evaluations and candidate batches."""
from __future__ import annotations

import math
from pathlib import Path

from image_generation import GenerationContext as BaseGenerationContext
from image_generation import generate_round, load_round
from qwen_image_21 import PROMPT_FIELDS, QwenImage21Cache, validate_prompt

__all__ = [
    "GenerationContext", "encode_negative", "generate_round", "generation_settings",
    "load_pipeline", "load_round", "sample_image",
]


def generation_settings(cfg: dict) -> dict:
    steps = cfg.get("steps", cfg.get("inference_steps", 40))
    scale = cfg.get("cfg_scale", 1.0)
    negative = cfg.get("negative_prompt") or ""
    width, height = cfg.get("width", 1024), cfg.get("height", 1024)
    if (type(steps) is not int or not 1 <= steps <= 100
            or type(scale) not in (float, int) or not math.isfinite(scale) or not 1 <= scale <= 10
            or any(type(d) is not int or d % 32 or not 256 <= d <= 8192 for d in (width, height))
            or cfg.get("min_generation_area") or cfg.get("sampler") or cfg.get("scheduler")):
        raise ValueError("Invalid Qwen-Image-2.1 sampling parameters")
    if not isinstance(negative, str) or len(negative) > 4000 or (scale == 1 and negative):
        raise ValueError("Qwen negative prompts require CFG > 1 and at most 4000 characters")
    return {"width": width, "height": height, "steps": steps, "cfg_scale": scale, "negative_prompt": negative}


def encode_negative(root: Path, components: dict, settings: dict, *, empty=None) -> dict | None:
    """Use the model's own template once per job. No mutable cross-job embedding cache."""
    if settings["cfg_scale"] == 1:
        return None
    text = settings["negative_prompt"]
    if not text and empty is not None:
        validate_prompt(empty)
        if empty.get("text", ""):
            raise ValueError("Expected a cached empty condition")
        return empty
    import torch

    encoder = QwenImage21Cache({"components": components})
    try:
        with torch.inference_mode():
            encoder._load(root, with_vae=False)
            return encoder._prompt({"index": 0, "text": text, "label": "__negative__"})
    finally:
        # The standalone path has not allocated the DiT or VAE yet.
        del encoder
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def load_pipeline(root: Path, components: dict, spec: dict):
    import torch
    from contract_sdk import resolve_weight_paths
    from diffsynth.pipelines.qwen_image_21 import ModelConfig, QwenImage21Pipeline

    settings = generation_settings(spec)
    negative = None if spec.get("image_conditioned") else encode_negative(root, components, settings)
    pipe = QwenImage21Pipeline.from_pretrained(
        torch_dtype=torch.bfloat16, device="cuda",
        model_configs=[ModelConfig(path=resolve_weight_paths(root / components[key]))
                       for key in ("dit_subpath", "vae_subpath")],
    )
    if pipe.dit is None or pipe.vae is None or len(pipe.dit.transformer_blocks) != 32:
        raise ValueError("Expected the standard Qwen-Image-2.1 DiT and RGBA VAE")
    pipe.negative_condition = negative
    return pipe


def _to_device(item, device):
    return {name: value.to(device) if (value := item[name]) is not None else None for name in PROMPT_FIELDS}


class _CachedPrompt:
    """Only replace text encoding. The upstream pipeline owns noise, shift, KV and decode."""

    take_over = True

    def __init__(self, positive, negative):
        self.positive = positive
        self.negative = negative

    def process(self, pipe, inputs_shared, inputs_posi, inputs_nega):
        inputs_posi.update(_to_device(self.positive, pipe.device))
        if self.negative is not None:
            inputs_nega.update(_to_device(self.negative, pipe.device))
        return inputs_shared, inputs_posi, inputs_nega


class GenerationContext(BaseGenerationContext):
    model_profile_id = "qwen_image_21"

    def validate_prompt(self, data):
        if not data.get("edit_image"):
            validate_prompt(data)
            return
        import torch

        for condition in (data, data.get("negative_condition")):
            if condition is None:
                continue
            embeds, mask, padding = (condition[k] for k in PROMPT_FIELDS)
            if (not torch.is_tensor(embeds) or embeds.dtype != torch.bfloat16 or embeds.ndim != 3
                    or embeds.shape[0] != 1 or embeds.shape[2] != 4096 or not torch.isfinite(embeds).all()
                    or not torch.is_tensor(padding) or padding.dtype != torch.bool
                    or padding.shape != embeds.shape[:2] or not padding.any()
                    or (mask is not None and (not torch.is_tensor(mask) or mask.shape != padding.shape
                                              or mask.dtype not in (torch.int32, torch.int64) or not mask.any()
                                              or not ((mask == 0) | (mask == 1)).all()))):
                raise ValueError("Invalid Qwen image validation condition")

    def sample_image(self, params, tensors):
        return sample_image(self, params, tensors)


def sample_image(context: GenerationContext, params: dict, tensors: dict):
    from diffsynth.pipelines.qwen_image_21 import QwenImage21Unit_PromptEmbedder

    context.validate_prompt(tensors)
    settings = generation_settings(params)
    pipe = context.pipe
    negative = None
    images = tensors.get("edit_image")
    if bool(images) != bool(params.get("image_sha256s")):
        raise ValueError("Missing or unexpected Qwen image inputs")
    if images:
        negative = tensors.get("negative_condition")
        if (negative is not None) != (settings["cfg_scale"] > 1):
            raise ValueError("Wrong Qwen image negative condition")
    elif settings["cfg_scale"] > 1:
        negative = getattr(pipe, "negative_condition", None)
        validate_prompt(negative)
        if negative.get("text") != settings["negative_prompt"]:
            raise ValueError("Wrong negative condition for Qwen sampling")
    original = pipe.units
    index, = [i for i, unit in enumerate(original) if isinstance(unit, QwenImage21Unit_PromptEmbedder)]
    try:
        pipe.units = list(original)
        pipe.units[index] = _CachedPrompt(tensors, negative)
        image = pipe(
            **({"edit_image": images} if images else {}),
            height=settings["height"], width=settings["width"], num_inference_steps=settings["steps"],
            cfg_scale=settings["cfg_scale"], seed=int(params["seed"]), progress_bar_cmd=iter,
        )
        if image.mode != "RGBA" or image.size != (settings["width"], settings["height"]):
            raise ValueError("Unexpected Qwen-Image-2.1 validation output")
        return image
    finally:
        pipe.units = original
