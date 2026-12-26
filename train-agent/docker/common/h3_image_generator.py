"""H3 inference shared by training and standalone evaluations."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from image_generation import GenerationContext as BaseGenerationContext
from image_generation import (
    GenerationRound,
    ImageContext,
    generate_one,
    generate_round,
    load_round,
)

__all__ = [
    "GenerationContext", "GenerationRound", "ImageContext", "generate_one", "generate_round",
    "load_pipeline", "load_round", "sample_image",
]


def load_pipeline(root: Path, components: dict) -> Any:
    """Standalone evaluations use a cached prompt and only load the DiT, PDD and VAE."""
    import torch
    from contract_sdk import resolve_weight_paths
    from diffsynth.pipelines.minimax_h3_image import MiniMaxH3ImagePipeline, ModelConfig

    configs = [
        ModelConfig(path=resolve_weight_paths(root / components[name]))
        for name in ("dit_subpath", "pdd_fused_heads_subpath", "vae_subpath")
    ]
    return MiniMaxH3ImagePipeline.from_pretrained(torch_dtype=torch.bfloat16, device="cuda", model_configs=configs)


class GenerationContext(BaseGenerationContext):
    model_profile_id = "minimax_h3_image"

    def validate_prompt(self, data: dict) -> None:
        import torch

        embeds, tags = data["prompt_embeds"], data["text_token_tags"]
        if (not torch.is_tensor(embeds) or not torch.is_tensor(tags)
                or embeds.ndim not in (2, 3) or not embeds.is_floating_point() or not embeds.numel()
                or tags.ndim not in (1, 2, 3) or not tags.numel() or tags.is_floating_point() or tags.is_complex()):
            raise ValueError("Invalid H3 prompt tensor structure")

    def sample_image(self, params: dict, tensors: dict) -> Any:
        return sample_image(self, params, tensors)


def sample_image(context: GenerationContext, params: dict, tensors: dict) -> Any:
    """The in-memory path is also used by legacy runs without per-image IDs."""
    import torch
    from diffsynth.pipelines.minimax_h3_image import (
        MINIMAX_H3_IMAGE_MAX_SEQUENCE_LENGTH,
        MINIMAX_H3_IMAGE_MIN_GENERATION_AREA,
        MiniMaxH3ImageUnit_InputImageEmbedder,
        MiniMaxH3ImageUnit_PromptEmbedder,
    )
    from PIL import Image

    pipe = context.pipe
    cfg = params.get("cfg_scale", 1.0)
    steps = params.get("steps", 6)
    width, height = params["width"], params["height"]
    if bool(tensors.get("edit_image")) != bool(params.get("image_sha256s")):
        raise ValueError("Missing or unexpected H3 image inputs")
    if (type(steps) is not int or not 1 <= steps <= 100
            or type(cfg) not in (int, float) or not math.isfinite(cfg) or not 0 <= cfg <= 20
            or any(type(d) is not int or d <= 0 for d in (width, height))
            or params.get("negative_prompt") or params.get("sampler") or params.get("scheduler")):
        raise ValueError("Unsupported H3 generation parameters")
    with torch.inference_mode():
        pipe.scheduler.set_timesteps(steps, distilled=True)
        positive = {
            "prompt_embeds": tensors["prompt_embeds"].to(device=context.device, dtype=context.dtype),
            "text_token_tags": tensors["text_token_tags"].to(device="cpu", dtype=torch.long),
        }
        negative = {}
        shared = {
            "cfg_scale": cfg, "edit_image": tensors.get("edit_image"), "height": height, "width": width,
            "min_generation_area": context.settings.get("min_generation_area", MINIMAX_H3_IMAGE_MIN_GENERATION_AREA),
            "max_sequence_length": MINIMAX_H3_IMAGE_MAX_SEQUENCE_LENGTH,
            "seed": int(params["seed"]), "rand_device": "cpu", "latents": None, "reference_noise": None,
            "tiling": True, "tile_encode_batch_size": 4,
        }
        for unit in context.units:
            if isinstance(unit, (MiniMaxH3ImageUnit_PromptEmbedder, MiniMaxH3ImageUnit_InputImageEmbedder)):
                continue
            shared, positive, negative = pipe.unit_runner(unit, pipe, shared, positive, negative)
        models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
        for step, timestep in enumerate(pipe.scheduler.timesteps):
            noise = pipe.cfg_guided_model_fn(
                pipe.model_fn, cfg, shared, positive, negative, **models, timestep=timestep.to(dtype=torch.float32),
            )
            shared["latents"] = pipe.step(pipe.scheduler, progress_id=step, noise_pred=noise, **shared)
        image = pipe.decode_latents(shared["latents"], tiling=True)
        size = (width, height)
        return image if image.size == size else image.resize(size, Image.LANCZOS)
