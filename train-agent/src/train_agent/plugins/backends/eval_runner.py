"""Standalone H3 inference entry point staged into pinned DiffSynth images by Master."""
from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any

_PEFT_PREFIXES = ("base_model.model.", "pipe.dit.", "transformer.", "dit.", "module.")


def check_prompts(requested: list[dict], cached: list[dict]) -> None:
    for prompt, item in zip(requested, cached, strict=True):
        if any(item.get(key) != value for key, value in prompt.items()):
            raise ValueError(f"Validation prompt snapshot mismatch at index {prompt['index']}")


def _attach_delta(layer: Any, down: Any, up: Any, scale: float) -> None:
    from torch.nn.functional import linear

    def apply_delta(_layer, args, output):
        delta = linear(linear(args[0].to(down.dtype), down), up)
        return output + (delta * scale).to(output.dtype)

    layer.register_forward_hook(apply_delta)


def attach_published_lora(dit: Any, path: Path, strength: float) -> None:
    """Apply the published ComfyUI triples without modifying the base weights."""
    if strength == 0.0:
        return
    import torch
    from safetensors import safe_open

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
            _attach_delta(layer, down.to(layer.weight), up.to(layer.weight), scale)


def _checkpoint_pairs(keys: list[str]) -> dict[str, dict[str, str]]:
    """Pair PEFT keys before removing wrappers so different adapters cannot be mixed."""
    pairs = {}
    for key in keys:
        match = re.fullmatch(r"(.+)\.lora_([AB])(\.default)?\.weight", key)
        if not match:
            raise ValueError(f"Unexpected checkpoint tensor {key}")
        module, role, adapter = match.groups()
        pair = pairs.setdefault((module, adapter), {})
        if role in pair:
            raise ValueError(f"Duplicate checkpoint tensor {key}")
        pair[role] = key
    if not pairs:
        raise ValueError("Empty LoRA checkpoint")

    layers = {}
    for (name, _adapter), pair in pairs.items():
        if pair.keys() != {"A", "B"}:
            raise ValueError(f"Incomplete checkpoint LoRA pair for {name}")
        # The trainer normally saves the unwrapped DiT. Older PEFT saves may
        # retain the pipeline or adapter wrapper in front of the DiT path.
        while prefix := next((p for p in _PEFT_PREFIXES if name.startswith(p)), None):
            name = name[len(prefix):]
        if not name or name in layers:
            raise ValueError(f"Ambiguous checkpoint target {name}")
        layers[name] = pair
    return layers


def attach_checkpoint_lora(dit: Any, path: Path, strength: float, checkpoint: dict) -> None:
    """Read the trainer's original PEFT tensors directly from the read-only mount."""
    if strength == 0.0:
        return
    import torch
    from safetensors import safe_open

    rank, alpha = checkpoint.get("rank"), checkpoint.get("alpha")
    if (type(rank) is not int or rank <= 0 or type(alpha) not in (float, int)
            or not math.isfinite(alpha) or alpha <= 0):
        raise ValueError("Invalid checkpoint rank or alpha")
    scale = strength * alpha / rank
    if not math.isfinite(scale):
        raise ValueError("Invalid checkpoint scale")
    modules = dict(dit.named_modules())
    pending = []
    with safe_open(str(path), framework="pt", device="cpu") as weights:
        metadata = weights.metadata() or {}
        if (metadata.get("lora_rank") != str(rank) or float(metadata.get("lora_alpha", "nan")) != alpha
                or metadata.get("model_profile_id", "minimax_h3_image") != "minimax_h3_image"
                or metadata.get("format_version", "diffsynth_h3_v1") != "diffsynth_h3_v1"
                or metadata.get("comfyui_converted") == "true"):
            raise ValueError("Checkpoint metadata does not match the requested H3 LoRA")
        for name, keys in _checkpoint_pairs(weights.keys()).items():
            layer = modules.get(name)
            if layer is None or not isinstance(layer, torch.nn.Linear):
                raise ValueError(f"Unknown DiT linear layer {name}")
            down, up = weights.get_tensor(keys["A"]), weights.get_tensor(keys["B"])
            if (down.shape != (rank, layer.in_features) or up.shape != (layer.out_features, rank)
                    or not down.is_floating_point() or not up.is_floating_point()):
                raise ValueError(f"Invalid checkpoint LoRA weights for {name}")
            pending.append((layer, down.to(layer.weight), up.to(layer.weight)))
    # An invalid or missing later layer must not leave a partially adapted model.
    for layer, down, up in pending:
        _attach_delta(layer, down, up, scale)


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
        raise ValueError("Evaluation weights changed after preflight")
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
        if spec.get("checkpoint") is None:
            attach_published_lora(pipe.dit, asset, spec["lora_weight"])
        else:
            attach_checkpoint_lora(pipe.dit, asset, spec["lora_weight"], spec["checkpoint"])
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
