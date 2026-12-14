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
   10. Runs 6-step validation sampling exclusively on rank == 0 using /workspace/val-cache + 2.2GB VAE.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

from contract_sdk import ContractWriter, resolve_weight_paths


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


def _run_rank0_validation(
    *,
    pipe: Any,
    dit_wrapped: Any,
    dit_unwrapped: Any,
    val_units: list[Any],
    spec: dict[str, Any],
    writer: ContractWriter,
    step: int,
    checkpoint_file: str | None,
) -> None:
    """Generate 6-step validation images on Spark-0 ONLY using pre-cached text embeddings + 2.2GB VAE."""
    import torch
    from PIL import Image
    from diffsynth.pipelines.minimax_h3_image import (
        MINIMAX_H3_IMAGE_MAX_SEQUENCE_LENGTH,
        MINIMAX_H3_IMAGE_MIN_GENERATION_AREA,
        MiniMaxH3ImagePipeline,
        MiniMaxH3ImageUnit_InputImageEmbedder,
        MiniMaxH3ImageUnit_PromptEmbedder,
        ModelConfig,
    )

    val_cfg = spec.get("validation") or {}
    if not val_cfg.get("enabled"):
        return
    val_cache_dir = Path(val_cfg["val_cache_dir"])
    embed_path = val_cache_dir / "embeddings.pt"
    if not embed_path.is_file():
        raise FileNotFoundError(f"Validation embeddings not found on Spark-0: {embed_path}")

    cached_prompts: list[dict[str, Any]] = torch.load(embed_path, map_location="cpu", weights_only=False)
    step_dir = writer.samples_dir / f"step_{step:06d}"
    step_dir.mkdir(parents=True, exist_ok=True)

    # Load lightweight 2.2GB VAE on demand and unload immediately after sampling (NEVER load 63GB Qwen3-VL!)
    model_root = Path(f"/workspace/models/{spec['model_id']}/files")
    vae_path = model_root / spec["components"]["vae_subpath"]
    temp_vae_pipe = MiniMaxH3ImagePipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device="cuda",
        model_configs=[ModelConfig(path=resolve_weight_paths(vae_path))],
    )
    pipe.vae = temp_vae_pipe.vae
    pipe.dit = dit_unwrapped

    was_training = dit_unwrapped.training
    dit_unwrapped.eval()
    images_meta: list[dict[str, Any]] = []
    steps_n = int(val_cfg.get("steps", 6))
    cfg_scale = float(val_cfg.get("cfg_scale", 1.0))
    width = int(val_cfg.get("width", 1920))
    height = int(val_cfg.get("height", 1088))
    t0 = time.monotonic()
    print(f"[val] step={step}: generating {len(cached_prompts)} samples ({width}x{height}, {steps_n} steps)...", flush=True)
    try:
        pipe.scheduler.set_timesteps(steps_n, distilled=True)
        with torch.inference_mode():
            for item in cached_prompts:
                idx = int(item["index"])
                seed = int(item.get("seed", 42))
                inputs_posi = {
                    "prompt_embeds": item["prompt_embeds"].to(device="cuda", dtype=torch.bfloat16),
                    "text_token_tags": item["text_token_tags"].to(device="cpu", dtype=torch.long),
                }
                inputs_nega: dict[str, Any] = {}
                inputs_shared: dict[str, Any] = {
                    "cfg_scale": cfg_scale,
                    "edit_image": None,
                    "height": height,
                    "width": width,
                    "min_generation_area": int(val_cfg.get("min_generation_area", MINIMAX_H3_IMAGE_MIN_GENERATION_AREA)),
                    "max_sequence_length": MINIMAX_H3_IMAGE_MAX_SEQUENCE_LENGTH,
                    "seed": seed,
                    "rand_device": "cpu",
                    "latents": None,
                    "reference_noise": None,
                    "tiling": True,
                    "tile_encode_batch_size": 4,
                }
                for unit in val_units:
                    if isinstance(unit, (MiniMaxH3ImageUnit_PromptEmbedder, MiniMaxH3ImageUnit_InputImageEmbedder)):
                        continue
                    inputs_shared, inputs_posi, inputs_nega = pipe.unit_runner(
                        unit, pipe, inputs_shared, inputs_posi, inputs_nega
                    )
                models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
                for progress_id, timestep in enumerate(pipe.scheduler.timesteps):
                    timestep = timestep.to(dtype=torch.float32)
                    noise_pred = pipe.cfg_guided_model_fn(
                        pipe.model_fn,
                        cfg_scale,
                        inputs_shared,
                        inputs_posi,
                        inputs_nega,
                        **models,
                        timestep=timestep,
                    )
                    inputs_shared["latents"] = pipe.step(
                        pipe.scheduler, progress_id=progress_id, noise_pred=noise_pred, **inputs_shared
                    )
                img = pipe.decode_latents(inputs_shared["latents"], tiling=True)
                if img.size != (inputs_shared["output_width"], inputs_shared["output_height"]):
                    img = img.resize((inputs_shared["output_width"], inputs_shared["output_height"]), Image.LANCZOS)
                out_png = step_dir / f"prompt_{idx:02d}.png"
                img.save(out_png)
                images_meta.append(
                    {
                        "prompt_index": idx,
                        "prompt_text": item["text"],
                        "seed": seed,
                        "steps": steps_n,
                        "cfg_scale": cfg_scale,
                        "width": img.size[0],
                        "height": img.size[1],
                        "image_path": str(out_png),
                    }
                )
        writer.write_sample_manifest(step=step, checkpoint_file=checkpoint_file, images=images_meta)
        print(f"[val] step={step}: saved {len(images_meta)} samples in {time.monotonic() - t0:.1f}s", flush=True)
    finally:
        pipe.dit = dit_wrapped
        pipe.vae = None
        del temp_vae_pipe
        pipe.scheduler.set_timesteps(6, training=True, distilled=True)
        pipe.scheduler.linear_timesteps_weights.fill_(1.0)
        if was_training:
            dit_unwrapped.train()
        torch.cuda.empty_cache()


def _train(spec: dict[str, Any]) -> int:
    os.umask(0o022)
    import torch
    import torch.distributed as dist
    from accelerate import Accelerator
    from accelerate.utils import DistributedDataParallelKwargs, InitProcessGroupKwargs
    from peft import LoraConfig, inject_adapter_in_model
    from safetensors.torch import load_file
    from torch.utils.data import DataLoader

    pg_timeout = int(os.environ.get("TRAIN_PG_TIMEOUT_SEC", str(spec.get("pg_timeout_seconds", 600))))
    training_cfg = spec["training"]
    lora_cfg = spec["lora"]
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
    assert actual_rank == accelerator.process_index
    print(
        f"[init] rank={actual_rank}/{world_size} device={accelerator.device} "
        f"pg_timeout={pg_timeout}s grad_accum={grad_accum}",
        flush=True,
    )

    output_dir = Path(spec["output_dir"])
    writer = ContractWriter(output_dir) if is_main else None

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
    pipe.scheduler.set_timesteps(6, training=True, distilled=True)
    pipe.scheduler.linear_timesteps_weights.fill_(1.0)
    dit = pipe.dit
    dit.requires_grad_(False)
    if pipe.pdd_heads is not None:
        pipe.pdd_heads.requires_grad_(False)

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

    # Optional cross-stage initialization from materialized /workspace/output/init/init_lora.safetensors
    init_lora_path = spec.get("init_lora_path")
    if init_lora_path and spec.get("resume_mode", "none") != "exact_state":
        init_state = load_file(str(init_lora_path))
        dit.load_state_dict(init_state, strict=False)
        for param in dit.parameters():
            if param.requires_grad and param.dtype != torch.float32:
                param.data = param.data.to(torch.float32)

    # Register LoRA-only save/load hooks so accelerate.save_state() SKIPS 62GB frozen base DiT weights
    # and preserves lossless FP32 master LoRA weights across exact-state resume.
    def _save_state_hook(models: list[Any], weights: list[dict[str, Any]], output_state_dir: str) -> None:
        if not is_main:
            weights.clear()
            return
        for idx, model_obj in enumerate(models):
            unwrapped = accelerator.unwrap_model(model_obj)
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
            if lora_file.is_file():
                unwrapped = accelerator.unwrap_model(model_obj)
                unwrapped.load_state_dict(load_file(str(lora_file)), strict=False)
                for param in unwrapped.parameters():
                    if param.requires_grad and param.dtype != torch.float32:
                        param.data = param.data.to(torch.float32)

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
    dataset = CachedFeatureDataset(cache_dir)
    empty_embed_path = cache_dir / "empty_prompt_embed.pt"
    empty_prompt_item: dict[str, Any] | None = None
    if empty_embed_path.is_file():
        loaded_empty = torch.load(empty_embed_path, map_location="cpu", weights_only=False)
        if isinstance(loaded_empty, list) and loaded_empty:
            empty_prompt_item = loaded_empty[0]

    micro_batch_size = int(training_cfg["micro_batch_size"])
    use_drop_last = len(dataset) >= micro_batch_size * max(1, world_size)
    dataloader = DataLoader(
        dataset,
        batch_size=micro_batch_size,
        shuffle=True,
        drop_last=use_drop_last,
        num_workers=2,
        pin_memory=True,
        collate_fn=lambda batch: batch[0] if len(batch) == 1 else batch,
    )

    epochs = int(training_cfg["epochs"])
    dit, optimizer, dataloader = accelerator.prepare(dit, optimizer, dataloader)
    # CRITICAL: Keep DDP-wrapped `dit` attached to `pipe.dit` during training so gradients AllReduce across nodes!
    pipe.dit = dit
    pipe.device = accelerator.device
    if pipe.pdd_heads is not None:
        pipe.pdd_heads.to(device=accelerator.device)

    # Build LR scheduler AFTER prepare without wrapping in AcceleratedScheduler (which steps world_size times per step!)
    # Drop incomplete tail accumulation batches at epoch end so every optimizer_step has identical global batch size.
    per_rank_batches = len(dataloader)
    usable_batches_per_epoch, steps_per_epoch = _compute_epoch_batch_plan(per_rank_batches, grad_accum)
    total_steps = steps_per_epoch * epochs
    warmup_steps = int(total_steps * float(training_cfg["warmup_ratio"]))
    lr_scheduler = _build_lr_scheduler(optimizer, training_cfg["lr_scheduler"], warmup_steps, total_steps)
    accelerator.register_for_checkpointing(lr_scheduler)
    if is_main:
        print(
            f"[data] cached_samples={len(dataset)} drop_last={use_drop_last} "
            f"per_rank_batches={per_rank_batches} usable_per_rank_batches={usable_batches_per_epoch} "
            f"dropped_tail={per_rank_batches - usable_batches_per_epoch} "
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

    global_step = 0
    start_epoch = 0
    skip_batches = 0
    ema_loss: float | None = None
    ema_beta = float(training_cfg.get("loss_ema_beta", 0.9))
    if spec.get("resume_mode") == "exact_state" and spec.get("resume_state_dir"):
        resume_dir = Path(spec["resume_state_dir"])
        accelerator.load_state(str(resume_dir))
        meta_path = resume_dir / "trainer_meta.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            global_step = int(meta.get("step", 0))
            start_epoch = int(meta.get("epoch_index", 0))
            skip_batches = int(meta.get("micro_batch_in_epoch", 0))
            if meta.get("ema_loss") is not None:
                ema_loss = float(meta["ema_loss"])

    caption_dropout = float(training_cfg.get("caption_dropout", 0.0))
    save_every = int(training_cfg["save_every_steps"])
    eval_every = int(training_cfg["eval_every_steps"])
    keep_snapshots = int(training_cfg.get("keep_last_snapshots", 2))
    max_grad_norm = float(training_cfg.get("max_grad_norm", 1.0))

    dit.train()

    # Step 0 baseline validation (Zero-LoRA / init_lora preview) before any optimizer updates
    val_cfg = spec.get("validation") or {}
    if val_cfg.get("enabled") and val_cfg.get("eval_at_step_zero", True) and global_step == 0:
        if is_main and writer is not None:
            _run_rank0_validation(
                pipe=pipe,
                dit_wrapped=dit,
                dit_unwrapped=accelerator.unwrap_model(dit),
                val_units=val_units,
                spec=spec,
                writer=writer,
                step=0,
                checkpoint_file=None,
            )
        if world_size > 1 and dist.is_initialized():
            dist.barrier()

    for epoch_idx in range(start_epoch, epochs):
        epoch_start_batch = skip_batches if epoch_idx == start_epoch else 0
        if epoch_start_batch >= usable_batches_per_epoch:
            continue
        active_loader = (
            accelerator.skip_first_batches(dataloader, epoch_start_batch)
            if epoch_start_batch > 0
            else dataloader
        )
        step_t0 = time.monotonic()
        accum_loss = 0.0
        accum_count = 0

        for batch_idx, batch in enumerate(active_loader, start=epoch_start_batch):
            if batch_idx >= usable_batches_per_epoch:
                break
            # Cached .pth from DiffSynth sft:data_process is (inputs_shared, inputs_posi, inputs_nega)
            if isinstance(batch, (tuple, list)) and len(batch) == 3:
                inputs_shared, inputs_posi, inputs_nega = batch
                inputs_shared = dict(inputs_shared)
                inputs_posi = dict(inputs_posi)
                inputs_nega = dict(inputs_nega)
            else:
                inputs_shared = dict(batch)
                inputs_posi = {}
                inputs_nega = {}

            inputs_shared["use_gradient_checkpointing"] = True
            inputs_shared["use_gradient_checkpointing_offload"] = False

            dropped_caption = False
            if caption_dropout > 0.0 and empty_prompt_item is not None and random.random() < caption_dropout:
                inputs_posi["prompt_embeds"] = empty_prompt_item["prompt_embeds"]
                inputs_posi["text_token_tags"] = empty_prompt_item["text_token_tags"]
                dropped_caption = True

            inputs_shared, inputs_posi, inputs_nega = _to_device((inputs_shared, inputs_posi, inputs_nega))

            # If caption_dropout swapped prompt_embeds to empty prompt, rebuild packed sequence indices/RoPE grid
            if dropped_caption and "input_latents" in inputs_shared and "text_token_tags" in inputs_posi:
                lat = inputs_shared["input_latents"]
                lat_h, lat_w = int(lat.shape[-2]), int(lat.shape[-1])
                pos_ids, tok_tags, img_idx, txt_idx, _ = packed_seq_builder.build_packed_sequence(
                    inputs_posi["text_token_tags"].detach().cpu(),
                    reference_grids=[],
                    latent_height=lat_h,
                    latent_width=lat_w,
                )
                inputs_shared["position_ids"] = pos_ids.to(accelerator.device).unsqueeze(0)
                inputs_shared["token_tags"] = tok_tags.to(accelerator.device)
                inputs_shared["image_indices"] = img_idx.to(accelerator.device)
                inputs_shared["text_indices"] = txt_idx.to(accelerator.device)
                # Ensure prompt_embeds/text_token_tags don't carry stale packed metadata
                inputs_posi.pop("position_ids", None)
                inputs_posi.pop("token_tags", None)
                inputs_posi.pop("image_indices", None)
                inputs_posi.pop("text_indices", None)

            with accelerator.accumulate(dit):
                merged_inputs = {**inputs_shared, **inputs_posi}
                loss = FlowMatchSFTLoss(pipe, **merged_inputs)
                accelerator.backward(loss)
                accum_loss += float(loss.detach().item())
                accum_count += 1

                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(trainable_params, max_grad_norm)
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
                                accelerator.unwrap_model(dit),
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

                    if global_step % eval_every == 0 or global_step == total_steps:
                        if is_main and writer is not None:
                            _run_rank0_validation(
                                pipe=pipe,
                                dit_wrapped=dit,
                                dit_unwrapped=accelerator.unwrap_model(dit),
                                val_units=val_units,
                                spec=spec,
                                writer=writer,
                                step=global_step,
                                checkpoint_file=saved_ckpt_name,
                            )
                        if world_size > 1 and dist.is_initialized():
                            dist.barrier()

                    # Exclude checkpoint / validation wall time from the next step's dt and sps
                    step_t0 = time.monotonic()

            # Break BEFORE iterating into incomplete tail batches so Accelerate's DataLoaderShard
            # never marks end_of_dataloader on a dropped remainder batch.
            if batch_idx + 1 >= usable_batches_per_epoch:
                break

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
    except Exception as exc:  # noqa: BLE001
        if exc.__class__.__name__ == "OutOfMemoryError" or "CUDA out of memory" in str(exc):
            print(f"OOM during training: {exc}", file=sys.stderr)
            return 42
        raise


if __name__ == "__main__":
    raise SystemExit(main())
