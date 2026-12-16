"""Standalone H3 inference entry point staged into pinned DiffSynth images by Master."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any


def check_prompts(requested: list[dict], cached: list[dict]) -> None:
    for prompt, item in zip(requested, cached, strict=True):
        if any(item.get(key) != value for key, value in prompt.items()):
            raise ValueError(f"Validation prompt snapshot mismatch at index {prompt['index']}")


def attach_published_lora(dit: Any, path: Path, strength: float) -> None:
    """Apply the published ComfyUI triples without modifying the base weights."""
    if strength == 0.0:
        return
    import torch
    from safetensors import safe_open
    from torch.nn.functional import linear

    modules = dict(dit.named_modules())
    prefix, suffix = "diffusion_model.", ".lora_down.weight"
    with safe_open(str(path), framework="pt", device="cpu") as weights:
        keys = set(weights.keys())
        bases = {k.removesuffix(suffix) for k in keys if k.endswith(suffix)}
        if not bases or keys != {b + s for b in bases for s in (suffix, ".lora_up.weight", ".alpha")}:
            raise ValueError("Expected a published LoRA with complete down/up/alpha triples")
        for base in sorted(bases):
            layer = modules.get(base.removeprefix(prefix))
            if not base.startswith(prefix) or not isinstance(layer, torch.nn.Linear):
                raise ValueError(f"Unknown DiT linear layer {base}")
            down = weights.get_tensor(base + suffix)
            up = weights.get_tensor(base + ".lora_up.weight")
            alpha = float(weights.get_tensor(base + ".alpha").item())
            if (not math.isfinite(alpha) or down.ndim != 2 or not down.shape[0]
                    or down.shape[1] != layer.in_features or up.shape != (layer.out_features, down.shape[0])):
                raise ValueError(f"Invalid published LoRA weights for {base}")
            scale = strength * alpha / down.shape[0]
            down, up = down.to(layer.weight), up.to(layer.weight)

            def apply_delta(_layer, args, output, a=down, b=up, factor=scale):
                delta = linear(linear(args[0].to(a.dtype), a), b)
                return output + (delta * factor).to(output.dtype)

            layer.register_forward_hook(apply_delta)


def generate(pipe: Any, spec: dict, item: dict) -> Any:
    """Use the same distilled sampler and native generation area as mid-training validation."""
    import torch
    from diffsynth.pipelines.minimax_h3_image import (
        MINIMAX_H3_IMAGE_MAX_SEQUENCE_LENGTH,
        MINIMAX_H3_IMAGE_MIN_GENERATION_AREA,
        MiniMaxH3ImageUnit_InputImageEmbedder,
        MiniMaxH3ImageUnit_PromptEmbedder,
    )
    from PIL import Image

    pipe.scheduler.set_timesteps(spec["inference_steps"], distilled=True)
    positive = {
        "prompt_embeds": item["prompt_embeds"].to(device="cuda", dtype=torch.bfloat16),
        "text_token_tags": item["text_token_tags"].to(device="cpu", dtype=torch.long),
    }
    negative = {}
    shared = {
        "cfg_scale": spec["cfg_scale"], "edit_image": None,
        "height": spec["height"], "width": spec["width"],
        "min_generation_area": MINIMAX_H3_IMAGE_MIN_GENERATION_AREA,
        "max_sequence_length": MINIMAX_H3_IMAGE_MAX_SEQUENCE_LENGTH,
        "seed": item["seed"], "rand_device": "cpu", "latents": None, "reference_noise": None,
        "tiling": True, "tile_encode_batch_size": 4,
    }
    for unit in pipe.units:
        if isinstance(unit, (MiniMaxH3ImageUnit_PromptEmbedder, MiniMaxH3ImageUnit_InputImageEmbedder)):
            continue
        shared, positive, negative = pipe.unit_runner(unit, pipe, shared, positive, negative)
    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    for step, timestep in enumerate(pipe.scheduler.timesteps):
        noise = pipe.cfg_guided_model_fn(
            pipe.model_fn, spec["cfg_scale"], shared, positive, negative, **models,
            timestep=timestep.to(dtype=torch.float32),
        )
        shared["latents"] = pipe.step(pipe.scheduler, progress_id=step, noise_pred=noise, **shared)
    image = pipe.decode_latents(shared["latents"], tiling=True)
    size = (spec["width"], spec["height"])
    return image if image.size == size else image.resize(size, Image.LANCZOS)


def render_batch(pipe: Any, spec: dict, prompts: list[dict], output: Path) -> None:
    from contract_sdk import write_json_atomic

    for item in prompts:
        stem = f"prompt_{item['index']:02d}"
        tmp = output / (stem + ".png.tmp")
        try:
            image = generate(pipe, spec, item)
            image.save(tmp, format="PNG")
            tmp.replace(output / (stem + ".png"))
            result = {"status": "succeeded"}
        except Exception as exc:  # noqa: BLE001 - isolate per-prompt failures
            tmp.unlink(missing_ok=True)
            result = {"status": "failed", "error_detail": f"{type(exc).__name__}: {exc}"[:1000]}
        write_json_atomic(output / (stem + ".json"), result)


def main(workspace: Path = Path("/workspace")) -> None:
    import torch
    from contract_sdk import resolve_weight_paths, sha256_file
    from diffsynth.pipelines.minimax_h3_image import MiniMaxH3ImagePipeline, ModelConfig
    from val_cache import load_cached_prompts

    os.umask(0o022)
    output = workspace / "output"
    spec = json.loads((output / "run_spec.json").read_text(encoding="utf-8"))
    asset = workspace / "asset.safetensors"
    if sha256_file(asset) != spec["lora_sha256"]:
        raise ValueError("Published LoRA changed after preflight")
    prompts = load_cached_prompts(workspace / "val-cache" / spec["val_cache_id"])
    check_prompts(spec["prompts"], prompts)
    model_root = workspace / "models" / spec["model_id"] / "files"
    configs = [
        ModelConfig(path=resolve_weight_paths(model_root / spec["components"][name]))
        for name in ("dit_subpath", "pdd_fused_heads_subpath", "vae_subpath")
    ]
    pipe = MiniMaxH3ImagePipeline.from_pretrained(torch_dtype=torch.bfloat16, device="cuda", model_configs=configs)
    pipe.dit.eval()
    pipe.vae.eval()
    with torch.inference_mode():
        attach_published_lora(pipe.dit, asset, spec["lora_weight"])
        render_batch(pipe, spec, prompts, output)


if __name__ == "__main__":
    main()
