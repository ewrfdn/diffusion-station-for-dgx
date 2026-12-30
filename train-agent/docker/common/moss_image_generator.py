"""MOSS text-to-image sampling shared by validation, evaluation and preference batches."""
from __future__ import annotations

import math
from pathlib import Path

from image_generation import GenerationContext as BaseGenerationContext
from image_generation import generate_round, load_round
from moss_image import PROMPT_FIELDS, MossImageCache, load_components, validate_prompt

__all__ = [
    "GenerationContext", "encode_negative", "generate_round", "generation_settings",
    "load_pipeline", "load_round", "sample_image",
]


def generation_settings(cfg: dict) -> dict:
    steps = cfg.get("steps", cfg.get("inference_steps", 50))
    scale = cfg.get("cfg_scale", 3.0)
    negative = cfg.get("negative_prompt") or ""
    width, height = cfg.get("width", 1024), cfg.get("height", 1024)
    if (type(steps) is not int or not 1 <= steps <= 100
            or type(scale) not in (float, int) or not math.isfinite(scale) or not 1 <= scale <= 10
            or any(type(d) is not int or d % 16 or not 256 <= d <= 8192 for d in (width, height))
            or cfg.get("min_generation_area") or cfg.get("sampler") or cfg.get("scheduler")):
        raise ValueError("Invalid MOSS sampling parameters")
    if not isinstance(negative, str) or len(negative) > 4000 or (scale == 1 and negative):
        raise ValueError("MOSS negative prompts require CFG > 1 and at most 4000 characters")
    if any(cfg.get(k) for k in ("image_conditioning", "image_conditioned", "image_sha256s", "edit_image")):
        raise ValueError("MOSS-Image-Base supports text-to-image only")
    return {"width": width, "height": height, "steps": steps, "cfg_scale": scale, "negative_prompt": negative}


def encode_negative(root: Path, components: dict, settings: dict, *, empty=None) -> dict | None:
    if settings["cfg_scale"] == 1:
        return None
    text = settings["negative_prompt"]
    if not text and empty is not None:
        validate_prompt(empty)
        if empty.get("text") != "":
            raise ValueError("Expected a cached empty MOSS condition")
        return empty
    import torch

    encoder = MossImageCache({"components": components})
    try:
        with torch.inference_mode():
            encoder._load(root, with_vae=False)
            return encoder._prompt({"index": 0, "text": text, "label": "__negative__"})
    finally:
        del encoder
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def load_pipeline(root: Path, components: dict, spec: dict):
    settings = generation_settings(spec)
    negative = encode_negative(root, components, settings)
    pipe = load_components(root, components, "dit", "vae")
    pipe.negative_condition = negative
    return pipe


class _CachedPrompt:
    """Replace only the prompt encoder, preserving the unconditional branch's skip_layers."""

    take_over = True

    def __init__(self, positive, negative):
        self.positive = positive
        self.negative = negative

    def process(self, pipe, inputs_shared, inputs_posi, inputs_nega):
        for target, condition in ((inputs_posi, self.positive), (inputs_nega, self.negative)):
            if condition is not None:
                target.update({k: condition[k].to(pipe.device) for k in PROMPT_FIELDS})
        return inputs_shared, inputs_posi, inputs_nega


class GenerationContext(BaseGenerationContext):
    model_profile_id = "moss_image_base"

    def validate_prompt(self, data):
        validate_prompt(data)
        if data.get("edit_image") or "negative_condition" in data:
            raise ValueError("Unexpected MOSS image condition")

    def sample_image(self, params, tensors):
        return sample_image(self, params, tensors)


def sample_image(context: GenerationContext, params: dict, tensors: dict):
    from diffsynth.pipelines.moss_image import MOSSImageUnit_PromptEmbedder

    context.validate_prompt(tensors)
    settings = generation_settings(params)
    pipe = context.pipe
    negative = None
    if settings["cfg_scale"] > 1:
        negative = getattr(pipe, "negative_condition", None)
        validate_prompt(negative)
        if negative.get("text") != settings["negative_prompt"]:
            raise ValueError("Wrong negative condition for MOSS sampling")
    original = pipe.units
    index, = [i for i, unit in enumerate(original) if isinstance(unit, MOSSImageUnit_PromptEmbedder)]
    try:
        pipe.units = list(original)
        pipe.units[index] = _CachedPrompt(tensors, negative)
        image = pipe(
            prompt=params.get("positive_prompt", tensors.get("text", "")), negative_prompt=settings["negative_prompt"],
            width=settings["width"], height=settings["height"], seed=int(params["seed"]),
            num_inference_steps=settings["steps"], cfg_scale=settings["cfg_scale"],
            sigma_shift=5.0, uncond_skip_layers=(22,), progress_bar_cmd=iter,
        )
        if image.mode != "RGB" or image.size != (settings["width"], settings["height"]):
            raise ValueError("Unexpected MOSS validation output")
        return image
    finally:
        pipe.units = original
