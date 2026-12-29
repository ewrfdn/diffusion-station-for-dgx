#!/usr/bin/env python3
"""DiffSynth single-node and DDP training lifecycle, Container Runtime Contract v1."""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from typing import Any

from contract_sdk import ContractWriter, sha256_file, write_json_atomic
from image_generation import GenerationContext, generate_round, load_round, sample_image
from model_adapter import ModelAdapter, get_training_adapter
from training_data import verify_training_inputs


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


def _keep_samples(samples: list) -> list:
    """Cached tuples have variable image and prompt lengths. Do not stack or pad them."""
    return samples


def _update_ema(prev_ema: float | None, value: float, beta: float) -> float:
    clamped_beta = min(max(float(beta), 0.0), 0.999)
    if prev_ema is None:
        return float(value)
    return clamped_beta * float(prev_ema) + (1.0 - clamped_beta) * float(value)


def _rng_fingerprint() -> str:
    """Accelerate can silently skip an unreadable RNG state during load_state."""
    import hashlib
    import random

    import numpy as np
    import torch

    algo, keys, *rest = np.random.get_state()
    h = hashlib.sha256(repr((random.getstate(), algo, rest)).encode())
    h.update(keys.tobytes())
    h.update(torch.get_rng_state().numpy().tobytes())
    if torch.cuda.is_available():
        h.update(torch.cuda.get_rng_state().numpy().tobytes())
    return h.hexdigest()


def _strict_resume_files(directory: Path, rank: int) -> None:
    for name in ("lora_model_0.safetensors", "optimizer.bin", "custom_checkpoint_0.pkl",
                 f"random_states_{rank}.pkl"):
        path = directory / name
        if path.is_symlink() or not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Incomplete resume snapshot: {name}")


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
        params = {**context.settings, "seed": seed}
        if size := cfg.get("prompt_sizes", {}).get(str(index)):
            params["width"], params["height"] = size
        image = sample_image(context, params, prompt)
        path = step_dir / f"prompt_{index:02d}.png"
        image.save(path)
        images.append({
            "prompt_index": index, "prompt_text": prompt["text"], "seed": seed,
            "steps": params["steps"], "cfg_scale": params["cfg_scale"],
            **({"negative_prompt": params["negative_prompt"]} if params.get("negative_prompt") else {}),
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
                if spec["validation"].get("prompt_sizes"):
                    context.settings["prompt_sizes"] = spec["validation"]["prompt_sizes"]
                generate_round(context, plan, root / "cache" / spec["validation"]["val_cache_id"])
        # Empty shards still acknowledge this round and participate in both collectives.
        plan.finish()


def train(adapter: ModelAdapter) -> int:
    spec = adapter.spec
    os.umask(0o022)
    adapter.configure_runtime()
    import torch
    import torch.distributed as dist
    from accelerate import Accelerator
    from accelerate.utils import DistributedDataParallelKwargs, InitProcessGroupKwargs
    from torch.utils.data import DataLoader

    pg_timeout = int(os.environ.get("TRAIN_PG_TIMEOUT_SEC", str(spec.get("pg_timeout_seconds", 1800))))
    training_cfg = spec["training"]
    grad_accum = int(training_cfg["gradient_accumulation_steps"])

    accelerator = Accelerator(
        mixed_precision="no",
        gradient_accumulation_steps=grad_accum,
        kwargs_handlers=[
            InitProcessGroupKwargs(timeout=timedelta(seconds=pg_timeout)),
            DistributedDataParallelKwargs(find_unused_parameters=adapter.find_unused_parameters),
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
    group = dist if world_size > 1 else None
    strict = adapter.strict_training_state
    identity = {name: spec[name] for name in (
        "model_profile_id", "model_id", "model_revision_sha256", "train_cache_key", "cache_schema_version",
        "image_digest", "checkpoint_format", "model_precision", "text_encoder_precision", "lora",
    ) if name in spec}
    meta = None
    with _collective_phase(group, world_size):
        verify_training_inputs(spec)
        if strict:
            from accelerate.utils import set_seed

            set_seed((int(training_cfg.get("seed", 42)) + actual_rank) % (2**32))
            if not all(identity.get(k) for k in ("model_revision_sha256", "image_digest", "train_cache_key")):
                raise ValueError("Missing model, image or cache identity")
            path = spec.get("init_lora_path")
            if spec.get("resume_mode") != "exact_state":
                if not path and (spec.get("resume_mode") == "weights_only" or spec.get("init_checkpoint_sha256")):
                    raise ValueError("Missing hot-start checkpoint")
                if path and sha256_file(Path(path)) != spec.get("init_checkpoint_sha256"):
                    raise ValueError("Initial checkpoint SHA-256 mismatch")
        dataset, plan = adapter.training_data()
        if spec.get("resume_mode") == "exact_state":
            resume_dir = Path(spec["resume_state_dir"])
            meta = json.loads((resume_dir / "trainer_meta.json").read_text(encoding="utf-8"))
            if not meta.get("batch_plan") and adapter.require_batch_plan:
                raise ValueError("Exact resume requires a frozen batch plan")
            if meta.get("model_identity") != identity and not (
                "model_identity" not in meta and adapter.allow_legacy_resume
            ):
                raise ValueError("Resume snapshot model, cache or LoRA configuration changed")
            plan.check_resume(meta)
            if strict:
                if (meta["step"] != spec.get("resume_from_step") or meta.get("training_config") != training_cfg
                        or len(meta.get("rng_fingerprints", [])) != world_size
                        or not math.isfinite(meta["ema_loss"])):
                    raise ValueError("Snapshot step, optimizer settings or RNG manifest changed")
                _strict_resume_files(resume_dir, actual_rank)
            if not (resume_dir / f"random_states_{actual_rank}.pkl").is_file():
                raise ValueError(f"Missing RNG state for rank {actual_rank}")
    if world_size > 1:
        local_plan = (identity, plan.metadata(), meta["step"] if meta is not None else 0)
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

    with _collective_phase(group, world_size):
        pipe = adapter.build_training_model(is_main)
        dit = pipe.dit
        trainable_params = [p for p in dit.parameters() if p.requires_grad]
        if not trainable_params:
            raise ValueError("No trainable LoRA parameters")
        if spec.get("init_lora_path") and spec.get("resume_mode") != "exact_state":
            adapter.load_lora(dit, Path(spec["init_lora_path"]))

    def unwrap_dit(model):
        return adapter.unwrap_dit(accelerator.unwrap_model(model))

    # Save only FP32 LoRA parameters for exact resume. Never serialize the frozen base weights.
    def _save_state_hook(models: list[Any], weights: list[dict[str, Any]], output_state_dir: str) -> None:
        if is_main:
            for idx, model_obj in enumerate(models):
                adapter.export_lora(unwrap_dit(model_obj), Path(output_state_dir) / f"lora_model_{idx}.safetensors",
                                    step=global_step)
        weights.clear()

    def _load_state_hook(models: list[Any], input_state_dir: str) -> None:
        for idx, model_obj in enumerate(models):
            lora_file = Path(input_state_dir) / f"lora_model_{idx}.safetensors"
            if not lora_file.is_file():
                raise FileNotFoundError(f"Expected LoRA resume weights missing: {lora_file}")
            adapter.load_lora(unwrap_dit(model_obj), lora_file)
        # Accelerate must skip loading the intentionally omitted base model.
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
    with _collective_phase(group if strict else None, world_size):
        if adapter.use_empty_prompt and empty_embed_path.is_file():
            loaded_empty = torch.load(empty_embed_path, map_location="cpu", weights_only=strict)
            if isinstance(loaded_empty, list) and loaded_empty:
                empty_prompt_item = loaded_empty[0]
        if strict:
            adapter.validate_empty_prompt(empty_prompt_item)

    micro_batch_size, epochs = plan.micro_batch_size, plan.epochs
    dit = adapter.wrap_dit(dit)
    # BatchPlan already partitions whole samples or pairs. Do not shard the DataLoader a second time.
    dit, optimizer = accelerator.prepare(dit, optimizer)
    # CRITICAL: Keep DDP-wrapped `dit` attached to `pipe.dit` during training so gradients AllReduce across nodes!
    pipe.dit = dit
    pipe.device = accelerator.device
    adapter.on_device(pipe)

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
        with _collective_phase(group, world_size):
            accelerator.load_state(str(resume_dir))
            if strict and (meta["rng_fingerprints"][actual_rank] != _rng_fingerprint()
                           or lr_scheduler.last_epoch != global_step):
                raise ValueError("Cannot restore exact RNG or scheduler state on this rank")

    save_every = int(training_cfg["save_every_steps"])
    eval_every = int(training_cfg["eval_every_steps"])
    keep_snapshots = int(training_cfg.get("keep_last_snapshots", 2))
    max_grad_norm = float(training_cfg.get("max_grad_norm", 1.0))

    dit.train()
    with _collective_phase(group, world_size):
        adapter.on_train_start(accelerator, unwrap_dit(dit), global_step)

    val_cfg = spec.get("validation") or {}
    # Image-conditioned prompts need ordered inputs even on a single sampling rank.
    rounds = bool(val_cfg.get("parallel_generation") or val_cfg.get("image_conditioning"))
    if rounds and val_cfg.get("enabled"):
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
            return adapter.validation_context(pipe, unwrap_dit(dit))

        if rounds:
            _parallel_validation(
                root=Path("/workspace/generation"), step=global_step, total=total_steps, reason=reason,
                rank=actual_rank, world_size=world_size, dist=dist if world_size > 1 else None,
                spec=spec, prepare_model=prepare_model,
            )
        else:
            with _collective_phase(group, world_size):
                if is_main and writer is not None:
                    with prepare_model() as context:
                        _legacy_samples(context, val_cfg, writer, global_step, checkpoint_file)
        adapter.after_validation(pipe)

    # A snapshot may have committed before its validation, even at the last step.
    if global_step == 0 or rounds:
        validate(resumed=global_step > 0)
    elif strict and val_cfg.get("enabled"):
        # A crash after snapshot publication may have left the last round unfinished.
        exists = [is_main and (output_dir / "samples" / f"step_{global_step:06d}" / "manifest.json").is_file()]
        if group is not None:
            group.broadcast_object_list(exists, src=0)
        if not exists[0]:
            validate(f"step_{global_step:06d}.safetensors", resumed=True)

    for epoch_idx in range(start_epoch, epochs):
        epoch_start_batch = skip_batches if epoch_idx == start_epoch else 0
        if epoch_start_batch >= usable_batches_per_epoch:
            continue
        # Keep the iterator's worker seed separate from noise/timestep RNG, including on mid-epoch resume.
        active_loader = DataLoader(
            dataset, batch_sampler=plan.rank_batches(epoch_idx, actual_rank, epoch_start_batch),
            collate_fn=_keep_samples, num_workers=adapter.loader_workers if accelerator.device.type == "cuda" else 0,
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
                accum_loss += adapter.backward(
                    pipe, accelerator, batch, empty_prompt_item, _to_device, epoch=epoch_idx, step=global_step,
                )
                accum_count += 1

                if accelerator.sync_gradients:
                    grad_norm = accelerator.clip_grad_norm_(trainable_params, max_grad_norm)
                    adapter.check_grad_norm(grad_norm)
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

                    dpo = adapter.report_step(
                        accelerator, step=global_step, epoch=frac_epoch, grad_norm=grad_norm,
                        max_grad_norm=max_grad_norm, samples=step_samples, elapsed=dt,
                    )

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
                            **({"dpo": dpo} if dpo is not None else {}),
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
                            adapter.export_lora(unwrap_dit(dit), ckpt_file, dtype=torch.bfloat16, step=global_step)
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
                        extra_meta = {}
                        if strict:
                            fingerprint = _rng_fingerprint()
                            fingerprints = [fingerprint] * world_size
                            if group is not None:
                                group.all_gather_object(fingerprints, fingerprint)
                            extra_meta.update(training_config=training_cfg, rng_fingerprints=fingerprints)
                        with _collective_phase(group, world_size):
                            accelerator.save_state(str(snap_dir))
                            if strict and is_main:
                                _strict_resume_files(snap_dir, actual_rank)
                        if is_main:
                            (snap_dir / "trainer_meta.json").write_text(
                                json.dumps(
                                    {
                                        "step": global_step,
                                        "epoch_index": epoch_idx,
                                        "micro_batch_in_epoch": batch_idx + 1,
                                        "model_identity": identity,
                                        "batch_plan": plan.metadata(),
                                        "ema_loss": ema_loss,
                                        **extra_meta,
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
    parser = argparse.ArgumentParser(description="DiffSynth DDP LoRA trainer")
    parser.add_argument("--run_spec", required=True)
    args = parser.parse_args()
    spec = json.loads(Path(args.run_spec).read_text(encoding="utf-8"))
    try:
        return train(get_training_adapter(spec))
    except Exception as exc:
        if exc.__class__.__name__ == "OutOfMemoryError" or "CUDA out of memory" in str(exc):
            print(f"OOM during training: {exc}", file=sys.stderr)
            return 42
        raise


if __name__ == "__main__":
    raise SystemExit(main())
