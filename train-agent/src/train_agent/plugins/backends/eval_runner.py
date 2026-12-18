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
    """Legacy batches have no generated_image_id but share the H3 sampler."""
    import torch
    from h3_image_generator import GenerationContext, sample_image

    context = GenerationContext(pipe, pipe.units, "cuda", torch.bfloat16, {})
    params = {**spec, "steps": spec["inference_steps"], "seed": item["seed"]}
    return sample_image(context, params, item)


def render_batch(pipe: Any, spec: dict, prompts: list[dict], output: Path) -> None:
    from contract_sdk import write_json_atomic

    # The full prompt manifest was checked above. Keep original indices on partial retries.
    selected = set(spec.get("retry_indices", []))
    for item in prompts:
        if selected and item["index"] not in selected:
            continue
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
    from h3_image_generator import GenerationContext, generate_round, load_round
    from val_cache import load_cached_prompts

    os.umask(0o022)
    output = workspace / "output"
    spec = json.loads((output / "run_spec.json").read_text(encoding="utf-8"))
    if spec.get("type") == "batch" and ("generation_round_id" not in spec
            or not spec["val_cache_id"].startswith("vc2_") or spec.get("images_per_prompt", 1) < 2):
        raise ValueError("Batch generation requires an assigned round, a v2 cache and multiple images")
    asset = workspace / "asset.safetensors"
    if sha256_file(asset) != spec["lora_sha256"]:
        raise ValueError("Published LoRA changed after preflight")
    plan = None
    if "generation_round_id" in spec:
        plan = load_round(workspace / "generation", spec["generation_round_id"])
        if not plan.images:
            plan.finish()
            return
    else:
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
        if plan is None:
            render_batch(pipe, spec, prompts, output)
            return
        settings = {name: spec[name] for name in ("width", "height", "cfg_scale", "lora_weight")}
        settings["steps"] = spec["inference_steps"]
        if spec.get("type") == "batch":
            settings.update(images_per_prompt=spec["images_per_prompt"], job_id=spec["job_id"])
        context = GenerationContext(pipe, pipe.units, "cuda", torch.bfloat16, settings, allow_seed_override=True)
        generate_round(context, plan, workspace / "val-cache" / spec["val_cache_id"])
        plan.finish()


if __name__ == "__main__":
    main()
