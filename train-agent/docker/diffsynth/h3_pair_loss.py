"""Offline Flow-DPO for the six distilled H3-Image velocity heads."""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

import torch
from contract_sdk import sha256_file
from torch.nn import functional as F

_SIGMAS = (1.0, 0.967523694, 0.887548506, 0.75, 0.532773912, 0.232008874)
_CONDITIONS = ("prompt_embeds", "position_ids", "token_tags", "image_indices", "text_indices")
_LOSSES = ("policy_chosen", "policy_rejected", "reference_chosen", "reference_rejected")
LOSS_INDEX = 6


def validate_job(spec: dict, world_size: int) -> str:
    """Validate both runner modes and bind the exact-state cursor to the original experiment."""
    cfg, pref = spec["training"], spec["preference"]
    beta = float(cfg["dpo_beta"])
    if not math.isfinite(beta) or beta <= 0 or cfg["dpo_mode"] not in ("standard", "low_memory"):
        raise ValueError("Invalid Flow-DPO mode or beta")
    if cfg["micro_batch_size"] != 1 or cfg["caption_dropout"] != 0 or cfg["timestep_weighting"] != "uniform":
        raise ValueError("Flow-DPO requires one pair per microbatch, no caption dropout and uniform timesteps")
    if cfg.get("dpo_timestep_sampling", "uniform") not in ("uniform", "stratified"):
        raise ValueError("Unknown DPO timestep sampling")
    ratio = cfg.get("dpo_anchor_ratio", 0.0)
    if type(ratio) not in (float, int) or not 0 <= ratio <= 1:
        raise ValueError("DPO anchor ratio must be in [0, 1]")
    if "mask_count" in pref or "masks_sha256" in pref or "dpo_mask_ratio" in cfg:
        count, digest = pref.get("mask_count"), pref.get("masks_sha256")
        mask_ratio = cfg.get("dpo_mask_ratio")
        if (type(count) is not int or not 1 <= count <= pref["pair_count"]
                or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
                or type(mask_ratio) not in (float, int) or not 0 <= mask_ratio <= 1):
            raise ValueError("Mask DPO requires a valid mask count, archive digest and ratio in [0, 1]")
    if pref["pair_count"] < world_size * cfg["gradient_accumulation_steps"]:
        raise ValueError("Flow-DPO needs at least one complete global accumulation window")
    if spec.get("model_precision", "bf16") != "bf16":
        raise ValueError("Flow-DPO requires BF16 H3 weights")
    if sha256_file(Path(pref["reference_lora_path"])) != pref["reference_sha256"]:
        raise ValueError("Reference checkpoint digest mismatch")
    mode = spec.get("resume_mode", "none")
    if mode == "exact_state":
        if not spec.get("resume_state_dir"):
            raise ValueError("Flow-DPO exact resume needs a training snapshot")
    elif mode in ("none", "weights_only"):
        digest = sha256_file(Path(spec["init_lora_path"]))
        if digest != spec["init_checkpoint_sha256"] or (mode == "none" and digest != pref["reference_sha256"]):
            raise ValueError("Policy initialization checkpoint digest mismatch")
    else:
        raise ValueError(f"Unknown resume mode {mode!r}")
    adapter = spec.get("training_adapter_path")
    identity = {
        "model": spec["model_id"], "profile": spec["model_profile_id"], "lora": spec["lora"],
        "training": cfg, "preference": pref, "world_size": world_size,
        "adapter": sha256_file(Path(adapter)) if adapter else None,
    }
    return hashlib.sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()


def check_schedule(pipe):
    grid = torch.tensor(_SIGMAS, dtype=torch.float32)
    schedule = pipe.scheduler
    if (getattr(pipe.pdd_heads, "num_heads", None) != len(grid) or not schedule.training
            or any(p.requires_grad for p in pipe.pdd_heads.parameters())
            or schedule.sigmas.shape != grid.shape or schedule.timesteps.shape != grid.shape
            or not torch.allclose(schedule.sigmas.cpu().float(), grid, atol=1e-6, rtol=0)
            or not torch.allclose(schedule.timesteps.cpu().float(), grid * 1000, atol=1e-3, rtol=0)):
        raise ValueError("Flow-DPO requires six frozen H3 PDD heads and their distilled training schedule")


def _seed(*parts):
    digest = hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode()).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def permutation_seed(spec):
    return _seed("permutation", spec["training"]["seed"], spec["preference"]["version_id"])


def _native_ab(model, path, spec):
    """Only native A/B tensors are allowed. Never use an unchecked partial load or a published LoRA."""
    from safetensors import safe_open

    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if not params or any(not re.search(r"(?:^|\.)lora_[AB]\.default\.weight$", k) for k in params):
        raise ValueError("Expected only PEFT default LoRA A/B matrices to be trainable")
    with safe_open(str(path), framework="pt", device="cpu") as file:
        metadata = file.metadata() or {}
        if (metadata.get("format_version") != "diffsynth_h3_v1" or metadata.get("comfyui_converted") == "true"
                or metadata.get("model_profile_id") != spec["model_profile_id"]
                or int(metadata.get("lora_rank", -1)) != spec["lora"]["rank"]
                or float(metadata.get("lora_alpha", -1)) != spec["lora"]["alpha"]
                or set(file.keys()) != set(params)):
            raise ValueError("Native LoRA metadata, target modules or A/B keys mismatch")
        state = {}
        for key, param in params.items():
            tensor = file.get_tensor(key)
            if (tensor.shape != param.shape or tensor.dtype not in (torch.bfloat16, torch.float32)
                    or not torch.isfinite(tensor).all()):
                raise ValueError(f"Invalid native LoRA tensor {key}")
            state[key] = tensor.detach().to(device=param.device, dtype=param.dtype, copy=True)
    return state


@torch.no_grad()
def load_policy(model, path, spec):
    state = _native_ab(model, path, spec)
    for name, param in model.named_parameters():
        if param.requires_grad:
            param.copy_(state[name])


class FrozenReference:
    """Share the unwrapped, frozen DiT. Only detached A/B tensors are duplicated."""

    def __init__(self, model, spec):
        self.model = model
        self.weights = _native_ab(model, spec["preference"]["reference_lora_path"], spec)
        if spec.get("resume_mode", "none") == "none":
            for name, param in model.named_parameters():
                if param.requires_grad and not torch.equal(param, self.weights[name]):
                    raise ValueError(f"Initial policy differs from the reference at {name}")

    @torch.no_grad()
    def __call__(self, *args, **kwargs):
        return torch.func.functional_call(self.model, self.weights, args, kwargs, strict=False)


def pair_tensors(item):
    # PairDataset checks matching text, layout, shapes and hashes before either side is sent to CUDA.
    chosen, rejected = item["chosen"], item["rejected"]
    inputs = {**chosen[0], **chosen[1]}
    tensors = chosen[0]["input_latents"], rejected[0]["input_latents"], {k: inputs[k] for k in _CONDITIONS}
    return (*tensors, item["mask"]) if "mask" in item else tensors


def timestep_bin(cfg, pair_id, epoch, visit=None):
    rng = torch.Generator()
    if cfg.get("dpo_timestep_sampling", "uniform") == "stratified":
        # Count actual global visits, not epochs: shuffled tails can be dropped.
        cycle, slot = divmod(epoch if visit is None else visit, len(_SIGMAS))
        rng.manual_seed(_seed("rotation", cfg["seed"], pair_id, cycle))
        return torch.randperm(len(_SIGMAS), generator=rng)[slot].item()
    rng.manual_seed(_seed("bin", cfg["seed"], epoch, pair_id))
    return torch.randint(len(_SIGMAS), (1,), generator=rng).item()


def pair_backward(pipe, reference, accelerator, tensors, *, pair_id, epoch, cfg, check_initial=False,
                  visit=None, repair_code=-1):
    """Compute and backpropagate one preference. The caller owns accumulate(), clipping and stepping."""
    weights = None
    if len(tensors) == 3:
        chosen, rejected, conditions = tensors
    else:
        chosen, rejected, conditions, mask = tensors
        ratio = cfg["dpo_mask_ratio"]
        if ratio:
            # PairDataset verifies positive mass after the spatial transform. Unit-mean
            # weights mix global and local MSE, broadcasting equally across all channels.
            mask = mask.float()
            weights = (1 - ratio) + ratio * (mask / mask.mean())
    streams = (cfg["seed"], epoch, pair_id)
    noise = torch.Generator(device=chosen.device).manual_seed(_seed("noise", *streams))
    k = timestep_bin(cfg, pair_id, epoch, visit)
    t = pipe.scheduler.timesteps[k:k + 1].to(chosen.device, torch.float32)
    eps = torch.randn(chosen.shape, dtype=chosen.dtype, device=chosen.device, generator=noise)

    def prepare(z):
        return pipe.scheduler.add_noise(z, eps, t), pipe.scheduler.training_target(z, eps, t)

    def mse(model, inputs):
        x, target = inputs
        velocity = pipe.model_fn(
            dit=model, pdd_heads=pipe.pdd_heads, latents=x, timestep=t, **conditions,
            use_gradient_checkpointing=torch.is_grad_enabled(), use_gradient_checkpointing_offload=False,
        )
        if velocity.shape != target.shape:
            raise ValueError(f"Wrong velocity shape for pair {pair_id}")
        if weights is None:
            return F.mse_loss(velocity.float(), target.float())
        error = F.mse_loss(velocity.float(), target.float(), reduction="none")
        return (error * weights).mean()

    good, bad = prepare(chosen), prepare(rejected)
    low_memory = cfg["dpo_mode"] == "low_memory"
    with torch.no_grad():
        rc, rr = mse(reference, good), mse(reference, bad)
        if low_memory:
            # Match the stochastic state of the two gradient-enabled replays, without invoking the DDP reducer.
            devices = [chosen.device.index] if chosen.is_cuda else []
            with torch.random.fork_rng(devices=devices):
                base = accelerator.unwrap_model(pipe.dit)
                pc, pr = mse(base, good), mse(base, bad)
    if not low_memory:
        pc, pr = mse(pipe.dit, good), mse(pipe.dit, bad)
    scale = 0.5 * cfg["dpo_beta"]
    margin = (pr - rr) - (pc - rc)
    logit = scale * margin
    # At a tie, the DPO coefficient on MSE_chosen is beta/4. The ratio
    # specifies a fraction of that coefficient, independent of beta.
    anchor_scale = 0.5 * scale * cfg.get("dpo_anchor_ratio", 0.0)
    anchor = anchor_scale * F.relu(pc - rc)
    loss = F.softplus(-logit) + anchor
    stats = torch.stack((pc, pr, rc, rr, margin, logit, loss, loss.new_tensor(k),
                         loss.new_tensor(repair_code), anchor)).detach()
    if not torch.isfinite(stats).all():
        raise FloatingPointError(f"Non-finite Flow-DPO prediction for pair {pair_id}")
    if check_initial and not torch.allclose(stats[:2], stats[2:4], atol=1e-6, rtol=0):
        raise ValueError(f"Initial policy failed reference equivalence for pair {pair_id}")
    if low_memory:
        # Exact chain rule for softplus(-logit). Release one graph before constructing the other.
        g = (scale * torch.sigmoid(-logit)).detach()
        with accelerator.no_sync(pipe.dit):
            # Match ReLU's zero subgradient at equality, leaving the loser unchanged.
            chosen_weight = g + anchor_scale * (pc > rc).float()
            accelerator.backward(chosen_weight * mse(pipe.dit, good))
        accelerator.backward(-g * mse(pipe.dit, bad))
    else:
        accelerator.backward(loss)
    return stats


def _summary(rows):
    pc, pr, rc, rr, margin, logits, loss, _, _, anchor = rows.T
    return {
        "pairs": len(rows), "loss": loss.mean().item(), "anchor_loss": anchor.mean().item(),
        "delta_chosen": (pc - rc).mean().item(), "delta_rejected": (pr - rr).mean().item(),
        "margin": margin.mean().item(), "positive_fraction": (margin > 0).float().mean().item(),
        "saturated_fraction": (logits.abs() > 5).float().mean().item(),
    }


def step_metrics(rows):
    """Reduce gathered per-pair rows. Empty strata have no inferred performance."""
    logits, bins, kinds = rows[:, 5], rows[:, 7], rows[:, 8]

    def group(mask):
        subset = rows[mask]
        return _summary(subset) if len(subset) else {"pairs": 0}

    return {
        **dict(zip(_LOSSES, rows[:, :4].mean(0).tolist())),
        **_summary(rows),
        "logit_p05_p50_p95": torch.quantile(logits, logits.new_tensor([0.05, 0.5, 0.95])).tolist(),
        "bins": torch.bincount(bins.long(), minlength=6).tolist(),
        "by_bin": [group(bins == i) for i in range(len(_SIGMAS))],
        "by_type": {name: group(kinds == i) for i, name in
                    ((1, "repair"), (0, "original"), (-1, "unknown"))},
    }


def cuda_peaks(accelerator):
    """Cumulative PyTorch allocator peaks per rank. These do not include CPU or other UMA allocations."""
    device = accelerator.device
    if device.type != "cuda":
        return []
    sizes = torch.tensor([[torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device)]],
                         device=device, dtype=torch.int64)
    return [{"allocated_bytes": allocated, "reserved_bytes": reserved}
            for allocated, reserved in accelerator.gather(sizes).tolist()]


def reset_metrics(path: Path, resume_step: int):
    """Discard only metrics ahead of the recovered optimizer state. A partial final row may follow a crash."""
    if not path.exists():
        return
    tmp = path.with_suffix(".tmp")
    with path.open("rb") as old, tmp.open("wb") as new:
        for line in old:
            if line.endswith(b"\n") and json.loads(line)["step"] <= resume_step:
                new.write(line)
    tmp.replace(path)
