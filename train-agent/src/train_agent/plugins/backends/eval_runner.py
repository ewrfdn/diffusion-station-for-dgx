"""Standalone evaluation entry point staged into pinned DiffSynth images by Master."""
from __future__ import annotations

import json
import math
import os
import re
from importlib import import_module
from pathlib import Path
from typing import Any, NamedTuple

_PEFT_PREFIXES = ("base_model.model.", "pipe.dit.", "transformer.", "dit.", "module.")
LEGACY_PROFILE = "minimax_h3_image"
QWEN_PROFILE = "qwen_image_21"
MOSS_PROFILE = "moss_image_base"
MOSS_TARGETS = frozenset({"proj.q", "proj.k", "proj.v", "proj.o", "proj.ffn_up_gate", "proj.ffn_down"})
QWEN_TARGETS = frozenset({
    "attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "img_mlp.proj", "img_mlp.out", "img_mlp.gate_layer",
})


class EvaluationAdapter(NamedTuple):
    generator_module: str
    checkpoint_format: str
    published_prefix: str


# The Master and its standalone script share this allowlist. No executable
# module name is read from the model TOML or the request.
ADAPTERS = {
    LEGACY_PROFILE: EvaluationAdapter("h3_image_generator", "diffsynth_h3_v1", "diffusion_model."),
    MOSS_PROFILE: EvaluationAdapter("moss_image_generator", "diffsynth_moss_image_v1", "diffusion_model."),
    QWEN_PROFILE: EvaluationAdapter("qwen_image_21_generator", "diffsynth_qwen_image_21_v1", "transformer."),
}


def evaluation_adapter(profile_id: str) -> EvaluationAdapter:
    if profile_id not in ADAPTERS:
        raise ValueError(f"No evaluation implementation for {profile_id}")
    return ADAPTERS[profile_id]


def _verify_weight_profile(metadata: dict, profile_id: str) -> None:
    expected = evaluation_adapter(profile_id).checkpoint_format
    # Only the original H3 files can predate the two metadata fields.
    legacy_format = expected if profile_id == LEGACY_PROFILE else None
    if (metadata.get("model_profile_id", LEGACY_PROFILE) != profile_id
            or metadata.get("format_version", legacy_format) != expected):
        raise ValueError(f"LoRA model profile or format does not match {profile_id}")


def check_prompts(requested: list[dict], cached: list[dict]) -> None:
    for prompt, item in zip(requested, cached, strict=True):
        if (any(item.get(key) != value for key, value in prompt.items())
                or any(item.get(key) != prompt.get(key) for key in ("mode", "image_sha256s"))):
            raise ValueError(f"Validation prompt snapshot mismatch at index {prompt['index']}")


def _attach_delta(layer: Any, down: Any, up: Any, scale: float) -> None:
    from torch.nn.functional import linear

    def apply_delta(_layer, args, output):
        delta = linear(linear(args[0].to(down.dtype), down), up)
        return output + (delta * scale).to(output.dtype)

    layer.register_forward_hook(apply_delta)


def _block_pairs(keys: set[str], published: bool) -> dict[str, tuple[str, ...]]:
    """Accept only the canonical native PEFT or published ComfyUI layout, without prefix guessing."""
    prefix = ADAPTERS[QWEN_PROFILE].published_prefix if published else ""
    suffixes = ((".lora_down.weight", ".lora_up.weight", ".alpha") if published else
                (".lora_A.default.weight", ".lora_B.default.weight"))
    pairs = {}
    for key in keys:
        if key.startswith(prefix) and key.endswith(suffixes[0]):
            base = key.removesuffix(suffixes[0])
            pairs[base.removeprefix(prefix)] = tuple(base + suffix for suffix in suffixes)
    if not pairs or {key for group in pairs.values() for key in group} != keys:
        raise ValueError("Expected complete LoRA pairs or published triples")
    return pairs


def _attach_block_lora(dit: Any, path: Path, strength: float, revision: str | None, checkpoint: dict | None,
                       profile_id: str) -> None:
    """Validate all blocks before attaching any hooks, including for the zero-strength baseline."""
    import torch
    from safetensors import safe_open

    published = checkpoint is None
    if profile_id == MOSS_PROFILE:
        if published:
            raise ValueError("MOSS requires a native checkpoint")
        block_prefix, count, allowed = "layers", 42, MOSS_TARGETS
    else:
        block_prefix, count, allowed = "transformer_blocks", 32, QWEN_TARGETS
    if not revision or not 0 <= strength <= 1:
        raise ValueError("A model revision and valid LoRA strength are required")
    pending = []
    with safe_open(str(path), framework="pt", device="cpu") as weights:
        meta = weights.metadata() or {}
        _verify_weight_profile(meta, profile_id)
        if (meta.get("model_revision_sha256") != revision or (meta.get("comfyui_converted") == "true") != published
                or meta.get("tensor_dtype", "bf16") != "bf16"):
            raise ValueError(f"{profile_id} LoRA revision, dtype or conversion flag mismatch")
        rank, alpha = int(meta.get("lora_rank", 0)), float(meta.get("lora_alpha", "nan"))
        if not 4 <= rank <= 256 or not math.isfinite(alpha) or alpha <= 0:
            raise ValueError(f"Invalid {profile_id} LoRA rank or alpha")
        # P3 checkpoints predate source and target metadata; their keys remain authoritative.
        if checkpoint is not None and (
            rank != checkpoint["rank"] or alpha != checkpoint["alpha"]
            or ("source_step" in meta and meta["source_step"] != str(checkpoint["step"]))
            or ("source_job_id" in meta and meta["source_job_id"] != checkpoint["job_id"])
        ):
            raise ValueError(f"{profile_id} checkpoint source or scaling mismatch")
        pairs = _block_pairs(set(weights.keys()), published)
        targets = {name.split(".", 2)[-1] for name in pairs}
        if not targets <= allowed or pairs.keys() != {
            f"{block_prefix}.{block}.{target}" for block in range(count) for target in targets
        }:
            raise ValueError(f"Missing {profile_id} blocks or unexpected target modules")
        declarations = [json.loads(meta["target_modules"])] if "target_modules" in meta else []
        if checkpoint and checkpoint.get("target_modules") is not None:
            declarations.append(checkpoint["target_modules"])
        for declared in declarations:
            if (not isinstance(declared, list) or len(declared) != len(targets)
                    or not all(isinstance(t, str) for t in declared) or set(declared) != targets):
                raise ValueError(f"{profile_id} LoRA target module mismatch")
        modules = dict(dit.named_modules())
        alpha32 = torch.tensor(alpha, dtype=torch.float32).item()
        if not math.isfinite(alpha32) or alpha32 <= 0:
            raise ValueError(f"Invalid {profile_id} FP32 LoRA alpha")
        for name, keys in sorted(pairs.items()):
            layer = modules.get(name)
            if layer is None or not isinstance(layer, torch.nn.Linear):
                raise ValueError(f"Unknown {profile_id} DiT linear layer {name}")
            down, up = weights.get_tensor(keys[0]), weights.get_tensor(keys[1])
            if (down.shape != (rank, layer.in_features) or up.shape != (layer.out_features, rank)
                    or down.dtype != torch.bfloat16 or up.dtype != torch.bfloat16
                    or not torch.isfinite(down).all() or not torch.isfinite(up).all()):
                raise ValueError(f"Invalid {profile_id} LoRA tensor at {name}")
            if published:
                stored = weights.get_tensor(keys[2])
                if stored.ndim != 0 or stored.dtype != torch.float32 or stored.item() != alpha32:
                    raise ValueError(f"{profile_id} LoRA alpha mismatch at {name}")
            if strength:
                pending.append((layer, down.to(layer.weight), up.to(layer.weight)))
    for layer, down, up in pending:
        _attach_delta(layer, down, up, strength * alpha / rank)


def attach_published_lora(dit: Any, path: Path, strength: float, *, profile_id: str = LEGACY_PROFILE,
                          model_revision_sha256: str | None = None) -> None:
    """Apply the published ComfyUI triples without modifying the base weights."""
    if profile_id in (QWEN_PROFILE, MOSS_PROFILE):
        return _attach_block_lora(dit, path, strength, model_revision_sha256, None, profile_id)
    if strength == 0.0:
        return
    import torch
    from safetensors import safe_open

    modules = dict(dit.named_modules())
    prefix, suffix = evaluation_adapter(profile_id).published_prefix, ".lora_down.weight"
    pending = []
    with safe_open(str(path), framework="pt", device="cpu") as weights:
        _verify_weight_profile(weights.metadata() or {}, profile_id)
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
            pending.append((layer, down.to(layer.weight), up.to(layer.weight), scale))
    for layer, down, up, scale in pending:
        _attach_delta(layer, down, up, scale)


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


def attach_checkpoint_lora(dit: Any, path: Path, strength: float, checkpoint: dict,
                           *, profile_id: str = LEGACY_PROFILE, model_revision_sha256: str | None = None) -> None:
    """Read the trainer's original PEFT tensors directly from the read-only mount."""
    if profile_id in (QWEN_PROFILE, MOSS_PROFILE):
        return _attach_block_lora(dit, path, strength, model_revision_sha256, checkpoint, profile_id)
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
        _verify_weight_profile(metadata, profile_id)
        if (metadata.get("lora_rank") != str(rank) or float(metadata.get("lora_alpha", "nan")) != alpha
                or metadata.get("comfyui_converted") == "true"):
            raise ValueError(f"Checkpoint metadata does not match the requested {profile_id} LoRA")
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
    """Legacy batches have no generated_image_id but share the model sampler."""
    import torch

    renderer = import_module(evaluation_adapter(spec.get("model_profile_id", LEGACY_PROFILE)).generator_module)
    context = renderer.GenerationContext(pipe, pipe.units, "cuda", torch.bfloat16, {})
    params = {**spec, "steps": spec["inference_steps"], "seed": item["seed"]}
    return context.sample_image(params, item)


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
    from contract_sdk import sha256_file
    from val_cache import load_cached_prompts

    os.umask(0o022)
    output = workspace / "output"
    spec = json.loads((output / "run_spec.json").read_text(encoding="utf-8"))
    profile_id = spec.get("model_profile_id", LEGACY_PROFILE)
    adapter = evaluation_adapter(profile_id)
    renderer = import_module(adapter.generator_module)
    if spec.get("type") == "batch":
        count = spec.get("images_per_prompt")
        if (not spec.get("generation_round_id") or not spec["val_cache_id"].startswith("vc2_")
                or type(count) is not int or not 1 <= count <= 32):
            raise ValueError("Batch generation requires an assigned round, a v2 cache and 1–32 images per prompt")
    asset = None
    if spec.get("base_only") is True:
        if (spec.get("type", "evaluation") != "evaluation" or spec["lora_weight"] != 0
                or any(spec.get(k) is not None for k in ("lora_sha256", "checkpoint", "lora_asset_id", "lora_filename"))):
            raise ValueError("Base-only evaluation cannot include LoRA weights or a checkpoint")
    else:
        asset = workspace / "asset.safetensors"
        if sha256_file(asset) != spec["lora_sha256"]:
            raise ValueError("Evaluation weights changed after preflight")
    plan = None
    if "generation_round_id" in spec:
        plan = renderer.load_round(workspace / "generation", spec["generation_round_id"])
        if not plan.images:
            plan.finish()
            return
    else:
        prompts = load_cached_prompts(workspace / "val-cache" / spec["val_cache_id"], profile_id)
        check_prompts(spec["prompts"], prompts)
    model_root = workspace / "models" / spec["model_id"] / "files"
    binding = {"profile_id": profile_id}
    if profile_id in (QWEN_PROFILE, MOSS_PROFILE):
        revision = spec["model_revision_sha256"]
        registered = json.loads((model_root.parent / "manifest.json").read_bytes())
        if (not revision or registered.get("model_profile_id") != profile_id
                or registered.get("revision_sha256") != revision
                or (model_root.parent / ".verified").read_text().strip() != revision
                or spec.get("checkpoint_format") != adapter.checkpoint_format):
            raise ValueError(f"{profile_id} evaluation registration or weight format changed")
        binding["model_revision_sha256"] = revision
        pipe = renderer.load_pipeline(model_root, spec["components"], spec)
    else:
        pipe = renderer.load_pipeline(model_root, spec["components"])
    pipe.dit.eval()
    pipe.vae.eval()
    with torch.inference_mode():
        if asset is not None:
            if spec.get("checkpoint") is None:
                attach_published_lora(pipe.dit, asset, spec["lora_weight"], **binding)
            else:
                attach_checkpoint_lora(pipe.dit, asset, spec["lora_weight"], spec["checkpoint"], **binding)
        if plan is None:
            render_batch(pipe, spec, prompts, output)
            return
        settings = {name: spec[name] for name in ("width", "height", "cfg_scale", "lora_weight")}
        settings["steps"] = spec["inference_steps"]
        if spec.get("prompt_sizes"):
            settings["prompt_sizes"] = spec["prompt_sizes"]
        if profile_id in (QWEN_PROFILE, MOSS_PROFILE):
            settings["negative_prompt"] = spec.get("negative_prompt") or ""
        if spec.get("type") == "batch":
            settings.update(images_per_prompt=spec["images_per_prompt"], job_id=spec["job_id"])
        context = renderer.GenerationContext(pipe, pipe.units, "cuda", torch.bfloat16, settings, allow_seed_override=True)
        renderer.generate_round(context, plan, workspace / "val-cache" / spec["val_cache_id"])
        plan.finish()


if __name__ == "__main__":
    main()
