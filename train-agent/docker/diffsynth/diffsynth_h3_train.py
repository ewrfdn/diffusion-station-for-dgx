#!/usr/bin/env python3
"""Self-maintained DDP LoRA training loop for MiniMax H3-Image on dual DGX Spark.

Design boundaries (P0-1 / P0-2 / P0-3 / P0-4):
- Consumes pinned read-only upstream `diffsynth` library (NEVER forks/patches diffsynth/ internals).
- Owns the training loop to enforce Container Runtime Contract v1:
    1. Explicit ProcessGroup timeout via InitProcessGroupKwargs(timeout=...).
    2. Fail-fast static rank assertion (RANK == TRAIN_AGENT_EXPECTED_RANK).
    3. Loads transformer + pdd_fused_heads.safetensors (6-step distillation compatibility).
    4. Passes explicit lora_rank and lora_alpha to PEFT LoraConfig.
    5. Supports cosine / constant_with_warmup / constant LR schedulers.
    6. Counts steps strictly by optimizer updates (accelerator.sync_gradients).
    7. Applies caption_dropout using pre-cached empty_prompt_embed.pt without loading Qwen3-VL.
    8. Registers LoRA-only save/load state hooks so save_state() skips frozen 62GB base DiT weights
       and gathers rank-1 random_states_1.pkl to Spark-0 via dist.gather_object() before finalizing latest.json.
    9. Writes lora_rank/lora_alpha metadata into safetensors checkpoints for lossless ComfyUI export.
   10. Supports server-authorized per-rank validation and legacy rank-zero sample manifests.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

from contract_sdk import ContractWriter, resolve_weight_paths, write_json_atomic
from h3_image_generator import (
    GenerationContext,
    generate_round,
    load_round,
    sample_image,
)


def _assert_expected_rank() -> tuple[int, int]:
    actual_rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    expected_raw = os.environ.get("TRAIN_AGENT_EXPECTED_RANK")
    if expected_raw is not None:
        expected_rank = int(expected_raw)
        if actual_rank != expected_rank:
            role = os.environ.get("TRAIN_AGENT_NODE_ROLE", "unknown")
            raise RuntimeError(
                f"FATAL: expected RANK={expected_rank} on {role}, got RANK={actual_rank}. "
                "Verify accelerate static rendezvous configuration."
            )
    return actual_rank, world_size


class CachedFeatureDataset:
    """Reads merged DiffSynth-Studio .pth feature files across shard_0/ and shard_1/."""

    def __init__(self, cache_dir: Path) -> None:
        files = sorted(p for p in cache_dir.glob("shard_*/**/*.pth") if p.is_file())
        if not files:
            files = sorted(p for p in cache_dir.rglob("*.pth") if p.is_file())
        if not files:
            raise FileNotFoundError(f"No cached .pth feature files found under {cache_dir}")
        self.files = files

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Any:
        import torch

        return torch.load(self.files[idx], map_location="cpu", weights_only=False)


def _build_lr_scheduler(optimizer: Any, name: str, warmup_steps: int, total_steps: int) -> Any:
    import torch

    def lr_lambda(current_step: int) -> float:
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step + 1) / float(max(1, warmup_steps))
        if name == "constant" or name == "constant_with_warmup":
            return 1.0
        # Cosine annealing down to 0.05 * peak LR
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


TIMESTEP_WEIGHTING_PRESETS: dict[str, tuple[float, ...]] = {
    "uniform": (1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
    "pdd_balanced": (0.20, 0.50, 1.00, 1.40, 1.60, 1.30),
    "detail_focus": (0.05, 0.15, 0.60, 1.40, 1.90, 1.90),
}
SUPPORTED_TIMESTEP_WEIGHTINGS = frozenset({"uniform", "pdd_balanced", "bell", "detail_focus"})

_TA_STRIP_PREFIXES = (
    "base_model.model.",
    "pipe.dit.",
    "diffusion_model.",
    "transformer.",
    "dit.",
    "model.",
)


def _compute_timestep_weights(num_steps: int, mode: str) -> list[float] | None:
    """Return mean-normalized timestep weights for `mode`, or None to preserve DiffSynth's native `bell` weights."""
    normalized = (mode or "uniform").strip().lower()
    if normalized not in SUPPORTED_TIMESTEP_WEIGHTINGS:
        raise ValueError(
            f"Unsupported timestep_weighting {mode!r}; expected one of {sorted(SUPPORTED_TIMESTEP_WEIGHTINGS)}"
        )
    if normalized == "bell":
        return None
    preset = TIMESTEP_WEIGHTING_PRESETS[normalized]
    n = max(1, int(num_steps))
    if n == len(preset):
        return [float(v) for v in preset]
    if n == 1:
        return [1.0]
    # Linear interpolation across preset anchors when scheduler has != 6 timesteps, normalized to mean=1.0
    out: list[float] = []
    max_idx = len(preset) - 1
    for i in range(n):
        pos = (float(i) / float(n - 1)) * max_idx
        lo = math.floor(pos)
        hi = min(max_idx, lo + 1)
        frac = pos - lo
        out.append(preset[lo] * (1.0 - frac) + preset[hi] * frac)
    mean_v = sum(out) / float(len(out))
    return [v / mean_v for v in out] if mean_v > 0 else [1.0] * n


def _apply_timestep_weighting(scheduler: Any, mode: str) -> list[float]:
    """Apply configured timestep loss weighting curve to DiffSynth FlowMatchScheduler."""
    weights_tensor = getattr(scheduler, "linear_timesteps_weights", None)
    if weights_tensor is None:
        return []
    computed = _compute_timestep_weights(len(weights_tensor), mode)
    if computed is not None:
        import torch

        target = torch.tensor(computed, dtype=weights_tensor.dtype, device=weights_tensor.device)
        weights_tensor.copy_(target)
    return [round(float(v), 4) for v in weights_tensor.detach().cpu().tolist()]


def _parse_lora_safetensors_key(raw_key: str) -> tuple[str, str] | None:
    """Parse a LoRA safetensors key into (canonical_module_key, role) where role in {'down', 'up', 'alpha'}."""
    key = raw_key
    changed = True
    while changed:
        changed = False
        for prefix in _TA_STRIP_PREFIXES:
            if key.startswith(prefix):
                key = key[len(prefix) :]
                changed = True

    if key.endswith(".alpha"):
        return key[: -len(".alpha")], "alpha"
    if key.endswith(".lora_down.weight"):
        return key[: -len(".lora_down.weight")], "down"
    if key.endswith(".lora_up.weight"):
        return key[: -len(".lora_up.weight")], "up"
    if key.endswith(".lora_A.weight"):
        return key[: -len(".lora_A.weight")], "down"
    if key.endswith(".lora_B.weight"):
        return key[: -len(".lora_B.weight")], "up"
    for marker, role in ((".lora_A.", "down"), (".lora_B.", "up")):
        idx = key.find(marker)
        if idx != -1 and key.endswith(".weight"):
            return key[:idx], role
    return None


def _translate_diffusers_module_key(module_key: str) -> tuple[str, str | None, bool]:
    """Translate Diffusers MiniMaxH3Transformer3DModel paths to DiffSynth DiT module paths.

    Returns (target_module_name, qkv_slot_or_None, swiglu_swap_up_halves).
    """
    key = module_key
    if key.startswith("transformer_blocks."):
        key = "blocks." + key[len("transformer_blocks.") :]
    elif key.startswith("token_refiner.refiner_blocks."):
        key = "token_refiner.blocks." + key[len("token_refiner.refiner_blocks.") :]

    for suffix, slot in ((".attn.to_q", "q"), (".attn.to_k", "k"), (".attn.to_v", "v")):
        if key.endswith(suffix):
            return key[: -len(suffix)] + ".attn.qkv_proj", slot, False
    if key.endswith(".attn.to_out.0"):
        return key[: -len(".attn.to_out.0")] + ".attn.out_proj", None, False
    if key.endswith(".ff.net.0.proj"):
        return key[: -len(".ff.net.0.proj")] + ".mlp.fc1", None, True
    if key.endswith(".ff.net.2"):
        return key[: -len(".ff.net.2")] + ".mlp.fc2", None, False
    return key, None, False


class FrozenTrainingAdapterController:
    """Frozen de-distillation assistant LoRA active during training and losslessly disabled during validation.

    Stores adapter tensors outside `dit.parameters()` so:
      1. Optimizer and DDP gradient AllReduce never touch frozen training adapter weights.
      2. `_extract_lora_state_dict(dit)` never leaks training adapter tensors into published checkpoints.
      3. Validation (including Step 0 baseline) toggles `enabled=False` with zero bf16 merge/unmerge drift.
    """

    def __init__(self, entries: list[dict[str, Any]], handles: list[Any], *, strength: float, source_path: str) -> None:
        self.entries = entries
        self._handles = handles
        self.strength = float(strength)
        self.source_path = source_path
        self.enabled = True

    @property
    def matched_modules(self) -> int:
        return len(self.entries)

    def to(self, *, device: Any, dtype: Any) -> None:
        for entry in self.entries:
            entry["down"] = entry["down"].to(device=device, dtype=dtype)
            entry["up"] = entry["up"].to(device=device, dtype=dtype)

    @contextmanager
    def disabled(self) -> Any:
        prev = self.enabled
        self.enabled = False
        try:
            yield
        finally:
            self.enabled = prev

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    @classmethod
    def attach_from_safetensors(
        cls,
        model: Any,
        adapter_path: Path,
        *,
        strength: float = 1.0,
    ) -> FrozenTrainingAdapterController:
        import torch
        import torch.nn.functional as F
        from safetensors import safe_open

        if not adapter_path.is_file():
            raise FileNotFoundError(f"Training adapter file not found: {adapter_path}")

        raw_tensors: dict[str, Any] = {}
        metadata: dict[str, str] = {}
        with safe_open(str(adapter_path), framework="pt", device="cpu") as f:
            metadata = dict(f.metadata() or {})
            for k in f.keys():  # noqa: SIM118 - safe_open exposes keys(), not dict iteration.
                raw_tensors[k] = f.get_tensor(k)

        default_meta_alpha: float | None = None
        for meta_key in ("lora_alpha", "ss_network_alpha", "alpha"):
            raw_alpha = metadata.get(meta_key)
            if raw_alpha is not None:
                try:
                    default_meta_alpha = float(raw_alpha)
                    break
                except (TypeError, ValueError):
                    pass

        grouped: dict[str, dict[str, Any]] = {}
        for raw_key, tensor in raw_tensors.items():
            parsed = _parse_lora_safetensors_key(raw_key)
            if parsed is None:
                continue
            mod_key, role = parsed
            grouped.setdefault(mod_key, {})[role] = tensor

        named_modules = dict(model.named_modules())
        underscore_lookup = {name.replace(".", "_"): name for name in named_modules if name}

        def _resolve_direct_module(mod_key: str) -> str | None:
            if mod_key in named_modules:
                return mod_key
            if mod_key.startswith("lora_unet_"):
                stripped = mod_key[len("lora_unet_") :]
                if stripped in underscore_lookup:
                    return underscore_lookup[stripped]
            if mod_key in underscore_lookup:
                return underscore_lookup[mod_key]
            return None

        resolved_layers: dict[str, tuple[Any, Any, float]] = {}
        pending_qkv: dict[str, dict[str, tuple[Any, Any, float]]] = {}
        unmatched_keys: list[str] = []

        for mod_key, parts in grouped.items():
            if "down" not in parts or "up" not in parts:
                continue
            down = parts["down"].detach().to(dtype=torch.float32, device="cpu")
            up = parts["up"].detach().to(dtype=torch.float32, device="cpu")
            rank = max(1, int(down.shape[0]))
            if "alpha" in parts:
                alpha = float(parts["alpha"].detach().float().item())
            elif default_meta_alpha is not None:
                alpha = default_meta_alpha
            else:
                alpha = float(rank)
            layer_scale = (alpha / float(rank)) * float(strength)

            direct = _resolve_direct_module(mod_key)
            if direct is not None:
                resolved_layers[direct] = (down, up, layer_scale)
                continue

            translated, qkv_slot, swiglu_swap = _translate_diffusers_module_key(mod_key)
            if qkv_slot is not None and translated in named_modules:
                pending_qkv.setdefault(translated, {})[qkv_slot] = (down, up, layer_scale)
                continue
            if translated in named_modules:
                if swiglu_swap and up.shape[0] % 2 == 0:
                    mid = up.shape[0] // 2
                    up = torch.cat([up[mid:], up[:mid]], dim=0).contiguous()
                resolved_layers[translated] = (down, up, layer_scale)
                continue
            unmatched_keys.append(mod_key)

        # Fuse Diffusers split to_q/to_k/to_v adapters into block-diagonal qkv_proj
        for qkv_name, slots in pending_qkv.items():
            if not all(s in slots for s in ("q", "k", "v")):
                unmatched_keys.append(f"{qkv_name}(incomplete:{sorted(slots.keys())})")
                continue
            dq, uq, sq = slots["q"]
            dk, uk, sk = slots["k"]
            dv, uv, sv = slots["v"]
            down_fused = torch.cat([dq, dk, dv], dim=0).contiguous()
            out_q, rq = int(uq.shape[0]), int(uq.shape[1])
            out_k, rk = int(uk.shape[0]), int(uk.shape[1])
            out_v, rv = int(uv.shape[0]), int(uv.shape[1])
            up_fused = torch.zeros((out_q + out_k + out_v, rq + rk + rv), dtype=torch.float32)
            up_fused[:out_q, :rq] = uq * sq
            up_fused[out_q : out_q + out_k, rq : rq + rk] = uk * sk
            up_fused[out_q + out_k :, rq + rk :] = uv * sv
            resolved_layers[qkv_name] = (down_fused, up_fused, 1.0)

        if not resolved_layers:
            sample_adapter_keys = sorted(raw_tensors.keys())[:8]
            sample_model_keys = [k for k in sorted(named_modules.keys()) if ".attn." in k or ".mlp." in k][:8]
            raise RuntimeError(
                f"Training adapter {adapter_path.name} matched 0 modules on DiT! "
                f"Adapter sample keys={sample_adapter_keys}; DiT sample modules={sample_model_keys}"
            )

        entries: list[dict[str, Any]] = []
        handles: list[Any] = []
        ctrl = cls(entries, handles, strength=strength, source_path=str(adapter_path))

        for target_name, (down, up, scale) in sorted(resolved_layers.items()):
            mod = named_modules[target_name]
            hook_target = getattr(mod, "base_layer", mod)
            base_w = getattr(hook_target, "weight", None)
            if isinstance(base_w, torch.Tensor) and base_w.ndim == 2:
                expected_out, expected_in = int(base_w.shape[0]), int(base_w.shape[1])
                if int(down.shape[1]) != expected_in or int(up.shape[0]) != expected_out:
                    raise RuntimeError(
                        f"Training adapter shape mismatch on {target_name}: "
                        f"adapter down={tuple(down.shape)} up={tuple(up.shape)}, "
                        f"expected base linear weight={(expected_out, expected_in)}"
                    )

            entry = {
                "module": target_name,
                "down": down.to(dtype=torch.bfloat16).requires_grad_(False),
                "up": up.to(dtype=torch.bfloat16).requires_grad_(False),
                "scale": float(scale),
            }
            entries.append(entry)

            def _ta_hook(
                _mod: Any,
                inputs: tuple[Any, ...],
                output: Any,
                _entry: dict[str, Any] = entry,
            ) -> Any:
                if not ctrl.enabled or not inputs:
                    return output
                x = inputs[0]
                if not isinstance(x, torch.Tensor) or not isinstance(output, torch.Tensor):
                    return output
                d_w = _entry["down"]
                u_w = _entry["up"]
                if d_w.device != x.device:
                    d_w = d_w.to(device=x.device, dtype=torch.bfloat16)
                    u_w = u_w.to(device=x.device, dtype=torch.bfloat16)
                    _entry["down"] = d_w
                    _entry["up"] = u_w
                delta = F.linear(F.linear(x.to(dtype=d_w.dtype), d_w), u_w) * _entry["scale"]
                return output + delta.to(dtype=output.dtype)

            handles.append(hook_target.register_forward_hook(_ta_hook))

        ctrl.unmatched_count = len(unmatched_keys)
        return ctrl


def _compute_epoch_batch_plan(per_rank_batches: int, grad_accum: int) -> tuple[int, int]:
    """Return (usable_batches_per_epoch, steps_per_epoch), dropping incomplete tail accumulation batches.

    When per_rank_batches >= grad_accum, truncates to an exact multiple of grad_accum so every
    optimizer update uses the exact same global batch size (eliminating high-variance tail spikes).
    For tiny smoke-test datasets smaller than one accumulation window, falls back to 1 step/epoch.
    """
    if per_rank_batches <= 0:
        return 0, 1
    accum = max(1, int(grad_accum))
    if per_rank_batches >= accum:
        steps_per_epoch = per_rank_batches // accum
        return steps_per_epoch * accum, steps_per_epoch
    return per_rank_batches, 1


@dataclass(frozen=True)
class BatchPlan:
    """One shared permutation, split exactly once across ranks and optimizer windows."""

    samples: int
    world_size: int
    micro_batch_size: int
    gradient_accumulation_steps: int
    seed: int
    epochs: int
    cache_manifest: str

    @classmethod
    def from_spec(cls, spec: dict, dataset: CachedFeatureDataset) -> BatchPlan:
        cfg = spec["training"]
        root = Path(spec["train_cache_dir"])
        names = [path.relative_to(root).as_posix() for path in dataset.files]
        manifest = hashlib.sha256(json.dumps([root.name, names]).encode()).hexdigest()
        return cls(len(dataset), spec["world_size"], cfg.get("micro_batch_size", 1),
                   cfg["gradient_accumulation_steps"], cfg.get("seed", 42), cfg["epochs"], manifest)

    def __post_init__(self) -> None:
        if type(self.micro_batch_size) is not int or self.micro_batch_size not in (1, 2):
            raise ValueError("H3 micro_batch_size must be 1 or 2")
        if type(self.gradient_accumulation_steps) is not int or not 1 <= self.gradient_accumulation_steps <= 256:
            raise ValueError("gradient_accumulation_steps must be an integer in 1..256")
        if self.world_size not in (1, 2) or self.samples < 1:
            raise ValueError("H3 training requires a nonempty cache and one or two ranks")
        if self.micro_batch_size > 1 and self.samples < self.world_size * self.micro_batch_size:
            raise ValueError("Insufficient cached images for one full micro-batch per rank. Use B=1 or fewer nodes.")

    @property
    def batches(self) -> int:
        count = self.samples // (self.world_size * self.micro_batch_size)
        # Preserve the legacy two-rank B=1 smoke test with one image.
        return _compute_epoch_batch_plan(max(1, count), self.gradient_accumulation_steps)[0]

    @property
    def accumulation(self) -> int:
        return min(self.batches, self.gradient_accumulation_steps)

    @property
    def steps(self) -> int:
        return self.batches // self.accumulation

    @property
    def effective_batch(self) -> int:
        return self.micro_batch_size * self.world_size * self.accumulation

    def metadata(self) -> dict:
        return {**asdict(self), "version": 1, "actual_accumulation_steps": self.accumulation,
                "steps_per_epoch": self.steps, "effective_batch_size": self.effective_batch}

    def rank_batches(self, epoch: int, rank: int, skip: int = 0) -> list[list[int]]:
        indices = list(range(self.samples))
        random.Random(self.seed + epoch).shuffle(indices)
        width = self.micro_batch_size
        stride = width * self.world_size
        if len(indices) < stride:
            indices *= stride  # Only the legacy one-image, two-rank case above.
        return [indices[i:i + width] for i in range(skip * stride + rank * width, self.batches * stride, stride)]

    def check_resume(self, meta: dict) -> None:
        previous = meta.get("batch_plan")
        if previous != self.metadata() and not (previous is None and self.micro_batch_size == 1):
            raise ValueError("Batch plan changed. Start a new job from the checkpoint instead of exact resume.")
        step, epoch, cursor = (meta.get(key) for key in ("step", "epoch_index", "micro_batch_in_epoch"))
        if (any(type(value) is not int for value in (step, epoch, cursor))
                or not 0 <= epoch < self.epochs or not 0 < cursor <= self.batches or cursor % self.accumulation
                or step != epoch * self.steps + cursor // self.accumulation):
            raise ValueError("Inconsistent optimizer step or micro-batch cursor in trainer_meta.json")


def _keep_samples(samples: list) -> list:
    """Cached tuples have variable image and prompt lengths. Do not stack or pad them."""
    return samples


def _sample_inputs(sample, empty_prompt, dropout, builder) -> dict:
    if isinstance(sample, (tuple, list)) and len(sample) == 3:
        shared, positive, _negative = sample
        inputs = {**shared, **positive}
    else:
        inputs = dict(sample)
    inputs.update(use_gradient_checkpointing=True, use_gradient_checkpointing_offload=False)
    if dropout > 0 and empty_prompt is not None and random.random() < dropout:
        tags = empty_prompt["text_token_tags"]
        height, width = inputs["input_latents"].shape[-2:]
        pos, tokens, image_idx, text_idx, _ = builder.build_packed_sequence(
            tags.cpu(), reference_grids=inputs.get("reference_grids") or [],
            latent_height=height, latent_width=width,
        )
        inputs.update(prompt_embeds=empty_prompt["prompt_embeds"], text_token_tags=tags,
                      position_ids=pos.unsqueeze(0), token_tags=tokens, image_indices=image_idx, text_indices=text_idx)
    return inputs


def _update_ema(prev_ema: float | None, value: float, beta: float) -> float:
    clamped_beta = min(max(float(beta), 0.0), 0.999)
    if prev_ema is None:
        return float(value)
    return clamped_beta * float(prev_ema) + (1.0 - clamped_beta) * float(value)


def _attach_lora_output_dtype_hooks(model: Any) -> int:
    """Keep FP32 LoRA adapter outputs aligned with the base layer's bf16/fp16 activation dtype.

    Trainable LoRA weights remain FP32 master weights (eliminating bfloat16 ULP underflow under
    AdamW/AdamW8bit at low learning rates such as 1e-5..4e-5), while this hook guarantees outputs
    like `qkv_proj` stay in bf16 so FlashAttention2 never receives FP32 Q/K/V tensors.
    """
    import torch

    hooked = 0
    for module in model.modules():
        if not (hasattr(module, "lora_A") and hasattr(module, "lora_B")):
            continue
        base_layer = getattr(module, "base_layer", None)
        base_weight = getattr(base_layer, "weight", None)
        fallback_dtype = (
            base_weight.dtype
            if isinstance(base_weight, torch.Tensor) and base_weight.dtype in (torch.bfloat16, torch.float16)
            else None
        )

        def _cast_hook(
            _mod: Any,
            inputs: tuple[Any, ...],
            output: Any,
            _fallback: Any = fallback_dtype,
        ) -> Any:
            target_dtype = None
            if inputs and isinstance(inputs[0], torch.Tensor) and inputs[0].dtype in (
                torch.bfloat16,
                torch.float16,
            ):
                target_dtype = inputs[0].dtype
            elif _fallback is not None:
                target_dtype = _fallback
            if target_dtype is not None and isinstance(output, torch.Tensor) and output.dtype != target_dtype:
                return output.to(dtype=target_dtype)
            return output

        module.register_forward_hook(_cast_hook)
        hooked += 1
    return hooked


def _extract_lora_state_dict(model: Any, *, dtype: Any | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        tensor = param.detach().to("cpu")
        if dtype is not None and tensor.is_floating_point():
            tensor = tensor.to(dtype)
        out[name] = tensor
    return out


def _save_lora_safetensors(
    model: Any,
    path: Path,
    spec: dict[str, Any],
    *,
    dtype: Any | None = None,
) -> None:
    from safetensors.torch import save_file

    state = _extract_lora_state_dict(model, dtype=dtype)
    metadata = {
        "lora_rank": str(spec["lora"]["rank"]),
        "lora_alpha": str(spec["lora"]["alpha"]),
        "model_profile_id": str(spec["model_profile_id"]),
        "format_version": "diffsynth_h3_v1",
        "master_weight_dtype": "float32",
    }
    tmp_path = path.with_suffix(".safetensors.tmp")
    save_file(state, str(tmp_path), metadata=metadata)
    os.chmod(tmp_path, 0o644)
    tmp_path.replace(path)


def _gather_rng_states_and_finalize(
    *,
    accelerator: Any,
    writer: ContractWriter | None,
    step: int,
    epoch: float,
    step_dir: Path,
    keep_last_snapshots: int,
) -> None:
    """Gather all ranks' random_states_<rank>.pkl onto Spark-0 before atomically committing latest.json."""
    import torch.distributed as dist

    rank = accelerator.process_index
    world_size = accelerator.num_processes
    local_rng_file = step_dir / f"random_states_{rank}.pkl"

    if world_size > 1 and dist.is_initialized():
        local_payload: dict[str, Any] = {
            "rank": rank,
            "filename": local_rng_file.name,
            "bytes": local_rng_file.read_bytes() if local_rng_file.is_file() else None,
        }
        gathered = [None for _ in range(world_size)] if rank == 0 else None
        dist.gather_object(local_payload, gathered, dst=0)

        if rank == 0:
            assert gathered is not None and writer is not None
            complete_ranks: list[int] = []
            for entry in gathered:
                if entry is None or entry["bytes"] is None:
                    continue
                target = step_dir / entry["filename"]
                if entry["rank"] != 0:
                    tmp = target.with_suffix(".pkl.tmp")
                    tmp.write_bytes(entry["bytes"])
                    os.chmod(tmp, 0o644)
                    tmp.replace(target)
                if target.is_file():
                    complete_ranks.append(int(entry["rank"]))
            if len(complete_ranks) != world_size:
                raise RuntimeError(
                    f"Incomplete multi-rank resume state at step {step}: got ranks {complete_ranks}, expected {world_size}"
                )
            for item in step_dir.rglob("*"):
                if item.is_file():
                    try:
                        os.chmod(item, 0o644)
                    except OSError:
                        pass
            writer.finalize_resume_state(
                step=step,
                epoch=epoch,
                step_dir=step_dir,
                complete_ranks=complete_ranks,
                keep_last_snapshots=keep_last_snapshots,
            )
        dist.barrier()
        # Clean up Worker's local temporary staging snapshot after Spark-0 has committed complete state
        if rank != 0:
            shutil.rmtree(step_dir, ignore_errors=True)
    elif rank == 0 and writer is not None:
        writer.finalize_resume_state(
            step=step,
            epoch=epoch,
            step_dir=step_dir,
            complete_ranks=[0],
            keep_last_snapshots=keep_last_snapshots,
        )


@contextmanager
def _validation_context(pipe, dit_unwrapped, units, spec, adapter):
    """Isolate validation from training, including on VAE load or sampling failure."""
    import numpy as np
    import torch
    from diffsynth.pipelines.minimax_h3_image import MiniMaxH3ImagePipeline, ModelConfig

    cfg = spec["validation"]
    settings = {k: cfg[k] for k in ("width", "height", "steps", "cfg_scale", "min_generation_area") if k in cfg}
    wrapped, scheduler, old_vae = pipe.dit, pipe.scheduler, getattr(pipe, "vae", None)
    was_training = dit_unwrapped.training
    py_state, np_state = random.getstate(), np.random.get_state()
    vae_pipe = None
    try:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            # Keep the training scheduler (including its timestep weights) untouched.
            pipe.scheduler = copy.deepcopy(scheduler)
            pipe.dit = dit_unwrapped
            dit_unwrapped.eval()
            vae_path = Path("/workspace/models") / spec["model_id"] / "files" / spec["components"]["vae_subpath"]
            vae_pipe = MiniMaxH3ImagePipeline.from_pretrained(
                torch_dtype=torch.bfloat16, device="cuda",
                model_configs=[ModelConfig(path=resolve_weight_paths(vae_path))],
            )
            pipe.vae = vae_pipe.vae
            pipe.vae.eval()
            with adapter.disabled() if adapter is not None else nullcontext():
                yield GenerationContext(pipe, units, pipe.device, torch.bfloat16, settings)
    finally:
        pipe.dit, pipe.scheduler, pipe.vae = wrapped, scheduler, old_vae
        dit_unwrapped.train(was_training)
        random.setstate(py_state)
        np.random.set_state(np_state)
        del vae_pipe
        torch.cuda.empty_cache()


def _legacy_samples(context: GenerationContext, cfg: dict, writer: ContractWriter, step: int,
                    checkpoint_file: str | None) -> None:
    """Preserve v1 rank-zero filenames and manifest publication."""
    import torch

    prompts = torch.load(Path(cfg["val_cache_dir"]) / "embeddings.pt", map_location="cpu", weights_only=True)
    step_dir = writer.samples_dir / f"step_{step:06d}"
    step_dir.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    images = []
    for prompt in prompts:
        index = int(prompt["index"])
        seed = int(prompt.get("seed", 42))
        params = {"width": 1920, "height": 1088, "steps": 6, "cfg_scale": 1.0, **context.settings, "seed": seed}
        image = sample_image(context, params, prompt)
        path = step_dir / f"prompt_{index:02d}.png"
        image.save(path)
        images.append({
            "prompt_index": index, "prompt_text": prompt["text"], "seed": seed,
            "steps": params["steps"], "cfg_scale": params["cfg_scale"],
            "width": image.size[0], "height": image.size[1], "image_path": str(path),
        })
    writer.write_sample_manifest(step=step, checkpoint_file=checkpoint_file, images=images)
    print(f"[val] step={step}: saved {len(images)} samples in {time.monotonic() - start:.1f}s", flush=True)


def _validation_reason(step: int, total: int, interval: int, at_zero: bool, *, resumed: bool) -> str | None:
    if step == 0:
        return "initial" if at_zero else None
    if step != total and step % interval:
        return None
    if resumed:
        return "resume"
    return "final" if step == total else "periodic"


def _request_validation(root: Path, step: int, total: int, reason: str, rank: int, dist,
                        *, timeout: float = 300.0) -> str | None:
    """Keep every rank in the same short collective while the host handles HTTP."""
    name = f"step_{step:06d}.json"
    decision = root / "decisions" / name
    deadline = time.monotonic() + timeout
    requested = False
    while True:
        message = [None]
        if rank == 0:
            try:
                if not requested:
                    write_json_atomic(root / "requests" / name, {"step": step, "total_steps": total, "reason": reason})
                    requested = True
                if decision.is_file():
                    response = json.loads(decision.read_text(encoding="utf-8"))
                    action = response["action"]
                    if (type(response["step"]) is not int or response["step"] != step
                            or action not in ("generate", "skip", "abort")):
                        raise ValueError("Invalid validation decision")
                    message[0] = (action, response["round_id"] if action == "generate" else response.get("reason"))
                elif time.monotonic() >= deadline:
                    # Agent handles temporary service outages by writing an explicit skip.
                    raise TimeoutError("No decision received from the local training agent")
            except (OSError, ValueError, TypeError, KeyError) as exc:
                message[0] = ("abort", str(exc)[:500])
        if dist is not None:
            dist.broadcast_object_list(message, src=0)
        if message[0] is None:
            time.sleep(0.5)
            continue
        action, value = message[0]
        if action == "generate" and isinstance(value, str) and value:
            return value
        if action == "skip":
            print(f"[val] step={step} skipped: {value}", flush=True)
            return None
        raise RuntimeError(f"Validation aborted at step {step}: {value}")


@contextmanager
def _collective_phase(dist, world_size: int):
    """Propagate local setup or execution errors before another DDP update."""
    if dist is None:
        yield
        return
    error = None
    try:
        yield
    except Exception as exc:  # noqa: BLE001 - all ranks must exchange even unexpected local failures.
        error = exc
    failures = [None] * world_size
    dist.all_gather_object(failures, None if error is None else f"{type(error).__name__}: {error}"[:500])
    if error is not None:
        raise error
    if any(failures):
        raise RuntimeError(f"Distributed phase failed: {failures}")


def _parallel_validation(*, root: Path, step: int, total: int, reason: str, rank: int, world_size: int,
                         dist, spec: dict, prepare_model) -> None:
    round_id = _request_validation(root, step, total, reason, rank, dist)
    if round_id is None:
        return
    with _collective_phase(dist, world_size):
        plan = load_round(root, round_id)
    with _collective_phase(dist, world_size):
        if plan.images:
            with prepare_model() as context:
                generate_round(context, plan, root / "cache" / spec["validation"]["val_cache_id"])
        # Empty shards still acknowledge this round and participate in both collectives.
        plan.finish()


def _train(spec: dict[str, Any]) -> int:
    os.umask(0o022)
    import torch
    import torch.distributed as dist
    from accelerate import Accelerator
    from accelerate.utils import DistributedDataParallelKwargs, InitProcessGroupKwargs
    from peft import LoraConfig, inject_adapter_in_model
    from safetensors.torch import load_file
    from torch.utils.data import DataLoader

    pg_timeout = int(os.environ.get("TRAIN_PG_TIMEOUT_SEC", str(spec.get("pg_timeout_seconds", 1800))))
    training_cfg = spec["training"]
    lora_cfg = spec["lora"]
    objective = training_cfg.get("objective", "sft")
    if objective not in ("sft", "flow_dpo") or (objective == "flow_dpo") != bool(spec.get("preference")):
        raise ValueError("Training objective and preference binding are inconsistent")
    dpo = objective == "flow_dpo"
    grad_accum = int(training_cfg["gradient_accumulation_steps"])

    accelerator = Accelerator(
        mixed_precision="no",
        gradient_accumulation_steps=grad_accum,
        kwargs_handlers=[
            InitProcessGroupKwargs(timeout=timedelta(seconds=pg_timeout)),
            DistributedDataParallelKwargs(find_unused_parameters=False),
        ],
    )
    actual_rank, world_size = _assert_expected_rank()
    is_main = accelerator.is_main_process
    if (actual_rank != accelerator.process_index or actual_rank != spec["node_rank"]
            or world_size != accelerator.num_processes or world_size != spec["world_size"]):
        raise RuntimeError("Launched ranks do not match the submitted training plan")
    print(
        f"[init] rank={actual_rank}/{world_size} device={accelerator.device} "
        f"pg_timeout={pg_timeout}s grad_accum={grad_accum}",
        flush=True,
    )

    output_dir = Path(spec["output_dir"])
    writer = ContractWriter(output_dir) if is_main else None
    packed = not dpo and training_cfg.get("micro_batch_size", 1) == 2
    meta = None
    with _collective_phase(dist if world_size > 1 else None, world_size):
        if packed and spec.get("model_precision", "bf16") != "bf16":
            raise ValueError("H3 B=2 requires a BF16 base model")
        if dpo:
            import h3_pair_loss
            from pair_data import PairDataset

            fingerprint = h3_pair_loss.validate_job(spec, world_size)
            dataset = PairDataset(Path(spec["train_cache_dir"]), spec["preference"])
            if len(dataset) != spec["preference"]["pair_count"]:
                raise ValueError("Frozen pair count differs from the submitted version")
            plan = BatchPlan(len(dataset), world_size, 1, grad_accum, h3_pair_loss.permutation_seed(spec),
                             training_cfg["epochs"], fingerprint)
            print(f"[flow_dpo] version={spec['preference']['version_id']} pairs={len(dataset)} "
                  f"mode={training_cfg['dpo_mode']} beta={training_cfg['dpo_beta']} "
                  f"reference={spec['preference']['reference_sha256']} fingerprint={fingerprint}", flush=True)
        else:
            dataset = CachedFeatureDataset(Path(spec["train_cache_dir"]))
            plan = BatchPlan.from_spec(spec, dataset)
        if spec.get("resume_mode") == "exact_state":
            resume_dir = Path(spec["resume_state_dir"])
            meta = json.loads((resume_dir / "trainer_meta.json").read_text(encoding="utf-8"))
            if dpo and not meta.get("batch_plan"):
                raise ValueError("Flow-DPO exact resume requires a frozen preference batch plan")
            plan.check_resume(meta)
            if not (resume_dir / f"random_states_{actual_rank}.pkl").is_file():
                raise ValueError(f"Missing RNG state for rank {actual_rank}")
    if world_size > 1:
        local_plan = (plan.metadata(), meta["step"] if meta is not None else 0)
        plans = [None] * world_size
        dist.all_gather_object(plans, local_plan)
        if any(other != local_plan for other in plans):
            raise ValueError("Cache order, batch plan or resume cursor differs across ranks")
    accelerator.gradient_accumulation_steps = plan.accumulation
    used = plan.steps * plan.effective_batch
    print(f"[batch] rank={actual_rank} world_size={world_size} micro_batch_size={plan.micro_batch_size} "
          f"gradient_accumulation_steps={plan.gradient_accumulation_steps} actual_K={plan.accumulation} "
          f"effective_batch_size={plan.effective_batch} samples_per_epoch={used} "
          f"dropped={max(0, plan.samples - used)} repeated={max(0, used - plan.samples)}", flush=True)
    effective_path = output_dir / f"effective_config_rank{actual_rank}.json"
    if effective_path.is_file():
        effective = json.loads(effective_path.read_text(encoding="utf-8"))
        effective["run_token"] = spec.get("run_token")
        effective["batch_plan"] = plan.metadata()
        write_json_atomic(effective_path, effective)
        if is_main:
            write_json_atomic(output_dir / "effective_config.json", effective)

    # Load frozen 33.1B DiT + 12MB pdd_fused_heads.safetensors from pinned read-only DiffSynth library
    from diffsynth.diffusion import FlowMatchSFTLoss
    from diffsynth.pipelines.minimax_h3_image import (
        MiniMaxH3ImagePipeline,
        MiniMaxH3ImageUnit_PackedSequenceBuilder,
        ModelConfig,
    )

    model_root = Path(f"/workspace/models/{spec['model_id']}/files")
    comps = spec["components"]
    model_configs = [ModelConfig(path=resolve_weight_paths(model_root / comps["dit_subpath"]))]
    if comps.get("pdd_fused_heads_subpath"):
        pdd_path = model_root / comps["pdd_fused_heads_subpath"]
        if not pdd_path.is_file():
            raise FileNotFoundError(f"Required PDD fused heads missing: {pdd_path}")
        model_configs.append(ModelConfig(path=resolve_weight_paths(pdd_path)))

    pipe = MiniMaxH3ImagePipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device="cpu",
        model_configs=model_configs,
    )
    val_units = list(pipe.units)
    packed_seq_builder = MiniMaxH3ImageUnit_PackedSequenceBuilder()
    timestep_weighting = str(training_cfg.get("timestep_weighting", "uniform"))
    pipe.scheduler.set_timesteps(6, training=True, distilled=True)
    applied_ts_weights = _apply_timestep_weighting(pipe.scheduler, timestep_weighting)
    if is_main:
        print(f"[loss] timestep_weighting={timestep_weighting} weights={applied_ts_weights}", flush=True)
    dit = pipe.dit
    dit.requires_grad_(False)
    if pipe.pdd_heads is not None:
        pipe.pdd_heads.requires_grad_(False)
    if dpo:
        h3_pair_loss.check_schedule(pipe)

    # Inject PEFT LoRA honoring explicit lora_alpha (never silently defaulting alpha=rank).
    # Keep trainable LoRA weights in FP32 master precision so AdamW/AdamW8bit updates never
    # suffer bfloat16 ULP underflow at low LRs (1e-5..4e-5), and attach output-dtype hooks so
    # FlashAttention2 always receives bf16 Q/K/V while published checkpoints stay compact (~620MB bf16).
    peft_config = LoraConfig(
        r=int(lora_cfg["rank"]),
        lora_alpha=float(lora_cfg["alpha"]),
        target_modules=list(lora_cfg["target_modules"]),
        exclude_modules=list(lora_cfg.get("extra_exclude", [])) or None,
    )
    dit = inject_adapter_in_model(peft_config, dit)
    for param in dit.parameters():
        if param.requires_grad:
            param.data = param.data.to(torch.float32)
    hooked_lora_modules = _attach_lora_output_dtype_hooks(dit)
    trainable_params = [p for p in dit.parameters() if p.requires_grad]
    if is_main:
        n_trainable = sum(p.numel() for p in trainable_params)
        n_total = sum(p.numel() for p in dit.parameters())
        print(
            f"[lora] rank={lora_cfg['rank']} alpha={lora_cfg['alpha']} master_dtype=float32 "
            f"output_dtype_hooks={hooked_lora_modules} "
            f"trainable={n_trainable:,} ({100.0 * n_trainable / max(1, n_total):.3f}%) "
            f"tensors={len(trainable_params)}",
            flush=True,
        )

    # Optional frozen Training Adapter (de-distillation assistant LoRA) active during training,
    # losslessly disabled during Step 0 / mid-training validation, and never exported into checkpoints.
    training_adapter_ctrl: FrozenTrainingAdapterController | None = None
    training_adapter_path = spec.get("training_adapter_path")
    if training_adapter_path:
        ta_strength = float(training_cfg.get("training_adapter_strength", 1.0))
        training_adapter_ctrl = FrozenTrainingAdapterController.attach_from_safetensors(
            dit,
            Path(str(training_adapter_path)),
            strength=ta_strength,
        )
        if is_main:
            print(
                f"[training_adapter] loaded {Path(str(training_adapter_path)).name} "
                f"matched_modules={training_adapter_ctrl.matched_modules} "
                f"unmatched={getattr(training_adapter_ctrl, 'unmatched_count', 0)} "
                f"strength={ta_strength:.2f} (frozen during train, disabled during val & export)",
                flush=True,
            )

    # Optional cross-stage initialization from materialized /workspace/output/init/init_lora.safetensors
    init_lora_path = spec.get("init_lora_path")
    if dpo and spec.get("resume_mode", "none") != "exact_state":
        h3_pair_loss.load_policy(dit, init_lora_path, spec)
    elif init_lora_path and spec.get("resume_mode", "none") != "exact_state":
        init_state = load_file(str(init_lora_path))
        dit.load_state_dict(init_state, strict=False)
        for param in dit.parameters():
            if param.requires_grad and param.dtype != torch.float32:
                param.data = param.data.to(torch.float32)

    def unwrap_dit(model):
        # Export and validate the original DiT with the same parameter names for both B values.
        module = accelerator.unwrap_model(model)
        return module.dit if packed else module

    # Register LoRA-only save/load hooks so accelerate.save_state() SKIPS 62GB frozen base DiT weights
    # and preserves lossless FP32 master LoRA weights across exact-state resume.
    def _save_state_hook(models: list[Any], weights: list[dict[str, Any]], output_state_dir: str) -> None:
        if not is_main:
            weights.clear()
            return
        for idx, model_obj in enumerate(models):
            unwrapped = unwrap_dit(model_obj)
            _save_lora_safetensors(
                unwrapped,
                Path(output_state_dir) / f"lora_model_{idx}.safetensors",
                spec,
                dtype=None,
            )
        weights.clear()

    def _load_state_hook(models: list[Any], input_state_dir: str) -> None:
        for idx, model_obj in enumerate(models):
            lora_file = Path(input_state_dir) / f"lora_model_{idx}.safetensors"
            if not lora_file.is_file():
                raise FileNotFoundError(f"Expected LoRA resume weights missing: {lora_file}")
            unwrapped = unwrap_dit(model_obj)
            if dpo:
                h3_pair_loss.load_policy(unwrapped, lora_file, spec)
                continue
            unwrapped.load_state_dict(load_file(str(lora_file)), strict=False)
            for param in unwrapped.parameters():
                if param.requires_grad and param.dtype != torch.float32:
                    param.data = param.data.to(torch.float32)
        # Clear `models` so Accelerate skips loading the intentionally omitted 62GB base pytorch_model.bin
        models.clear()

    accelerator.register_save_state_pre_hook(_save_state_hook)
    accelerator.register_load_state_pre_hook(_load_state_hook)

    if training_cfg["optimizer"] == "adamw8bit":
        import bitsandbytes as bnb

        optimizer = bnb.optim.AdamW8bit(
            trainable_params,
            lr=float(training_cfg["learning_rate"]),
            weight_decay=float(training_cfg["weight_decay"]),
        )
    else:
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=float(training_cfg["learning_rate"]),
            weight_decay=float(training_cfg["weight_decay"]),
        )

    cache_dir = Path(spec["train_cache_dir"])
    empty_embed_path = cache_dir / "empty_prompt_embed.pt"
    empty_prompt_item: dict[str, Any] | None = None
    if not dpo and empty_embed_path.is_file():
        loaded_empty = torch.load(empty_embed_path, map_location="cpu", weights_only=False)
        if isinstance(loaded_empty, list) and loaded_empty:
            empty_prompt_item = loaded_empty[0]

    micro_batch_size, epochs = plan.micro_batch_size, plan.epochs
    if packed:
        from h3_packed import PackedH3, check_layout, packed_losses

        dit = PackedH3(dit)
    # BatchPlan already partitions whole samples or pairs. Do not shard the DataLoader a second time.
    dit, optimizer = accelerator.prepare(dit, optimizer)
    # CRITICAL: Keep DDP-wrapped `dit` attached to `pipe.dit` during training so gradients AllReduce across nodes!
    pipe.dit = dit
    pipe.device = accelerator.device
    if pipe.pdd_heads is not None:
        pipe.pdd_heads.to(device=accelerator.device)
    if training_adapter_ctrl is not None:
        training_adapter_ctrl.to(device=accelerator.device, dtype=torch.bfloat16)

    # Build LR scheduler AFTER prepare without wrapping in AcceleratedScheduler (which steps world_size times per step!)
    # Drop incomplete tail accumulation batches at epoch end so every optimizer_step has identical global batch size.
    usable_batches_per_epoch, steps_per_epoch = plan.batches, plan.steps
    total_steps = steps_per_epoch * epochs
    warmup_steps = int(total_steps * float(training_cfg["warmup_ratio"]))
    lr_scheduler = _build_lr_scheduler(optimizer, training_cfg["lr_scheduler"], warmup_steps, total_steps)
    accelerator.register_for_checkpointing(lr_scheduler)
    if is_main:
        print(
            f"[data] cached_samples={len(dataset)} usable_per_rank_batches={usable_batches_per_epoch} "
            f"dropped_tail={max(0, plan.samples - used)} "
            f"epochs={epochs} steps_per_epoch={steps_per_epoch} total_steps={total_steps} "
            f"warmup_steps={warmup_steps} empty_prompt_cached={empty_prompt_item is not None}",
            flush=True,
        )

    def _to_device(obj: Any) -> Any:
        if isinstance(obj, torch.Tensor):
            # Strictly preserve float64 (position_ids RoPE grid) and integer tensors!
            if obj.dtype in (torch.float32, torch.float16, torch.bfloat16):
                return obj.to(device=accelerator.device, dtype=torch.bfloat16)
            return obj.to(device=accelerator.device)
        if isinstance(obj, dict):
            return {k: _to_device(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_to_device(v) for v in obj]
        if isinstance(obj, tuple):
            return tuple(_to_device(v) for v in obj)
        return obj

    global_step = meta["step"] if meta is not None else 0
    start_epoch = meta["epoch_index"] if meta is not None else 0
    skip_batches = meta["micro_batch_in_epoch"] if meta is not None else 0
    ema_loss: float | None = meta.get("ema_loss") if meta is not None else None
    ema_beta = float(training_cfg.get("loss_ema_beta", 0.9))
    if meta is not None:
        accelerator.load_state(str(resume_dir))

    caption_dropout = float(training_cfg.get("caption_dropout", 0.0))
    save_every = int(training_cfg["save_every_steps"])
    eval_every = int(training_cfg["eval_every_steps"])
    keep_snapshots = int(training_cfg.get("keep_last_snapshots", 2))
    max_grad_norm = float(training_cfg.get("max_grad_norm", 1.0))

    dit.train()
    if dpo:
        # The reference always comes from the original parent, never from a resumed policy.
        with _collective_phase(dist if world_size > 1 else None, world_size):
            reference = h3_pair_loss.FrozenReference(unwrap_dit(dit), spec)
            preference_metrics = output_dir / "preference_metrics.jsonl"
            if is_main:
                h3_pair_loss.reset_metrics(preference_metrics, global_step)
        pair_stats = []

    val_cfg = spec.get("validation") or {}
    parallel = val_cfg.get("parallel_generation", False)
    if parallel and val_cfg.get("enabled"):
        # The Agent stages its cache reader here, including for vc_ compatibility.
        sys.path.append(str(output_dir))
        if world_size > 1 and not dist.is_initialized():
            raise RuntimeError("Distributed validation requires the training process group")
        if spec.get("resume_mode") == "exact_state" and global_step == 0:
            raise RuntimeError("Cannot validate a restored model without its optimizer step")

    def validate(checkpoint_file: str | None = None, *, resumed: bool = False) -> None:
        if not val_cfg.get("enabled"):
            return
        reason = _validation_reason(global_step, total_steps, eval_every,
                                    val_cfg.get("eval_at_step_zero", True), resumed=resumed)
        if reason is None:
            return

        def prepare_model():
            return _validation_context(pipe, unwrap_dit(dit), val_units, spec, training_adapter_ctrl)

        if parallel:
            _parallel_validation(
                root=Path("/workspace/generation"), step=global_step, total=total_steps, reason=reason,
                rank=actual_rank, world_size=world_size, dist=dist if world_size > 1 else None,
                spec=spec, prepare_model=prepare_model,
            )
        else:
            if is_main and writer is not None:
                with prepare_model() as context:
                    _legacy_samples(context, val_cfg, writer, global_step, checkpoint_file)
            if world_size > 1 and dist.is_initialized():
                dist.barrier()
        if dpo:
            h3_pair_loss.check_schedule(pipe)

    # A snapshot may have committed before its validation, even at the last step.
    if global_step == 0 or parallel:
        validate(resumed=global_step > 0)

    for epoch_idx in range(start_epoch, epochs):
        epoch_start_batch = skip_batches if epoch_idx == start_epoch else 0
        if epoch_start_batch >= usable_batches_per_epoch:
            continue
        # Keep the iterator's worker seed separate from noise/timestep RNG, including on mid-epoch resume.
        active_loader = DataLoader(
            dataset, batch_sampler=plan.rank_batches(epoch_idx, actual_rank, epoch_start_batch),
            collate_fn=_keep_samples, num_workers=2 if not dpo and accelerator.device.type == "cuda" else 0,
            pin_memory=accelerator.device.type == "cuda",
            generator=torch.Generator().manual_seed((plan.seed + epoch_idx) % (1 << 63)),
        )
        step_t0 = time.monotonic()
        accum_loss = 0.0
        accum_count = 0

        for batch_idx, batch in enumerate(active_loader, start=epoch_start_batch):
            if len(batch) != micro_batch_size:
                raise RuntimeError("Incomplete micro-batch outside the distributed training plan")
            with accelerator.accumulate(dit):
                if dpo:
                    item = batch[0]
                    stats = h3_pair_loss.pair_backward(
                        pipe, reference, accelerator, _to_device(h3_pair_loss.pair_tensors(item)),
                        pair_id=item["pair_id"], epoch=epoch_idx, cfg=training_cfg,
                        check_initial=global_step == 0 and spec.get("resume_mode", "none") == "none",
                    )
                    pair_stats.append(stats)
                    accum_loss += float(stats[h3_pair_loss.LOSS_INDEX])
                else:
                    items = [_sample_inputs(s, empty_prompt_item, caption_dropout, packed_seq_builder) for s in batch]
                    if packed:
                        for sample in items:
                            check_layout(sample)
                        loss = packed_losses(pipe, _to_device(items)).mean()
                    else:
                        loss = FlowMatchSFTLoss(pipe, **_to_device(items[0]))
                    accelerator.backward(loss)
                    accum_loss += float(loss.detach().item())
                accum_count += 1

                if accelerator.sync_gradients:
                    grad_norm = accelerator.clip_grad_norm_(trainable_params, max_grad_norm)
                    if dpo and not torch.isfinite(grad_norm):
                        raise FloatingPointError("Non-finite Flow-DPO gradient norm")
                    optimizer.step()
                    lr_scheduler.step()
                    optimizer.zero_grad()

                    # Strictly increment step ONLY on real optimizer updates
                    global_step += 1
                    dt = max(1e-6, time.monotonic() - step_t0)
                    step_t0 = time.monotonic()
                    local_mean_loss = accum_loss / max(1, accum_count)
                    step_samples = accum_count * micro_batch_size * world_size
                    accum_loss = 0.0
                    accum_count = 0

                    # Reduce step loss across all DDP ranks for unbiased global-batch telemetry
                    if world_size > 1 and dist.is_initialized():
                        loss_tensor = torch.tensor(local_mean_loss, device=accelerator.device, dtype=torch.float64)
                        dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
                        mean_loss = float((loss_tensor / float(world_size)).item())
                    else:
                        mean_loss = local_mean_loss
                    ema_loss = _update_ema(ema_loss, mean_loss, ema_beta)

                    frac_epoch = float(epoch_idx) + float(batch_idx + 1) / float(max(1, usable_batches_per_epoch))
                    cur_lr = float(lr_scheduler.get_last_lr()[0])

                    if dpo:
                        rows = accelerator.gather(torch.stack(pair_stats))
                        pair_stats.clear()
                        peaks = h3_pair_loss.cuda_peaks(accelerator)
                        if len(rows) != plan.effective_batch:
                            raise ValueError("Incomplete Flow-DPO optimizer step")
                        if is_main:
                            details = {
                                **h3_pair_loss.step_metrics(rows.cpu()), "step": global_step, "epoch": frac_epoch,
                                "grad_norm": float(grad_norm), "clipped": bool(grad_norm > max_grad_norm),
                                "pairs_per_sec": step_samples / dt, "version_id": spec["preference"]["version_id"],
                                "cuda_peak_by_rank": peaks,
                            }
                            with preference_metrics.open("a", encoding="utf-8") as stream:
                                stream.write(json.dumps(details, allow_nan=False) + "\n")
                            print(f"[flow_dpo] step={global_step} margin={details['margin']:.6g} "
                                  f"positive_fraction={details['positive_fraction']:.3f} "
                                  f"logit_p05_p50_p95={details['logit_p05_p50_p95']}", flush=True)

                    if is_main and writer is not None:
                        writer.append_metric(
                            step=global_step,
                            total_steps=total_steps,
                            epoch=frac_epoch,
                            loss=mean_loss,
                            ema_loss=ema_loss,
                            lr=cur_lr,
                            step_time_sec=dt,
                            samples_per_sec=step_samples / dt,
                        )
                        print(
                            f"[step {global_step}/{total_steps}] epoch={frac_epoch:.3f} "
                            f"loss={mean_loss:.5f} ema={ema_loss:.5f} lr={cur_lr:.2e} dt={dt:.2f}s "
                            f"sps={step_samples / dt:.2f}",
                            flush=True,
                        )

                    saved_ckpt_name: str | None = None
                    if global_step % save_every == 0 or global_step == total_steps:
                        if is_main and writer is not None:
                            ckpt_file = writer.checkpoints_dir / f"step_{global_step:06d}.safetensors"
                            _save_lora_safetensors(
                                unwrap_dit(dit),
                                ckpt_file,
                                spec,
                                dtype=torch.bfloat16,
                            )
                            writer.record_checkpoint(
                                step=global_step,
                                epoch=frac_epoch,
                                loss=ema_loss,
                                raw_loss=mean_loss,
                                file_path=ckpt_file,
                                is_final=(global_step == total_steps),
                            )
                            saved_ckpt_name = ckpt_file.name
                            print(f"[ckpt] saved {ckpt_file.name} ({ckpt_file.stat().st_size / 1e6:.1f} MB)", flush=True)

                        # Full multi-rank exact-resume snapshot with rank-1 RNG gathered onto Spark-0
                        snap_dir = output_dir / "resume_states" / f"step_{global_step:06d}"
                        snap_dir.mkdir(parents=True, exist_ok=True)
                        accelerator.save_state(str(snap_dir))
                        if is_main:
                            (snap_dir / "trainer_meta.json").write_text(
                                json.dumps(
                                    {
                                        "step": global_step,
                                        "epoch_index": epoch_idx,
                                        "micro_batch_in_epoch": batch_idx + 1,
                                        "batch_plan": plan.metadata(),
                                        "ema_loss": ema_loss,
                                    }
                                ),
                                encoding="utf-8",
                            )
                        _gather_rng_states_and_finalize(
                            accelerator=accelerator,
                            writer=writer,
                            step=global_step,
                            epoch=frac_epoch,
                            step_dir=snap_dir,
                            keep_last_snapshots=keep_snapshots,
                        )
                        if is_main:
                            print(f"[resume] committed multi-rank resume state step_{global_step:06d}", flush=True)

                    validate(saved_ckpt_name)

                    # Exclude checkpoint / validation wall time from the next step's dt and sps
                    step_t0 = time.monotonic()

        if accum_count or global_step != (epoch_idx + 1) * plan.steps:
            raise RuntimeError("Training ended an epoch outside its planned optimizer boundary")

    accelerator.end_training()
    if is_main:
        print(f"[done] training completed cleanly at step={global_step}/{total_steps}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="MiniMax H3-Image DDP LoRA trainer")
    parser.add_argument("--run_spec", required=True)
    args = parser.parse_args()
    spec = json.loads(Path(args.run_spec).read_text(encoding="utf-8"))
    try:
        return _train(spec)
    except Exception as exc:
        if exc.__class__.__name__ == "OutOfMemoryError" or "CUDA out of memory" in str(exc):
            print(f"OOM during training: {exc}", file=sys.stderr)
            return 42
        raise


if __name__ == "__main__":
    raise SystemExit(main())
