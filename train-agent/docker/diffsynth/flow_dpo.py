"""Shared offline Flow-DPO optimization, frozen LoRA reference and exact pair cursors."""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

from contract_sdk import sha256_file
from training_data import BatchPlan

# Six reporting strata across the training schedule, independent of its grid size.
STRATA = 6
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
        raise ValueError("Flow-DPO requires BF16 base weights")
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


def _seed(*parts):
    digest = hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode()).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def permutation_seed(spec):
    return _seed("permutation", spec["training"]["seed"], spec["preference"]["version_id"])


def _native_ab(model, path, spec):
    """Only native A/B tensors are allowed. Never use an unchecked partial load or a published LoRA."""
    import torch
    from safetensors import safe_open

    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if not params or any(not re.search(r"(?:^|\.)lora_[AB]\.default\.weight$", k) for k in params):
        raise ValueError("Expected only PEFT default LoRA A/B matrices to be trainable")
    with safe_open(str(path), framework="pt", device="cpu") as file:
        metadata = file.metadata() or {}
        if (metadata.get("format_version") != spec.get("checkpoint_format", "diffsynth_h3_v1")
                or (spec.get("feature_version") and metadata.get("model_revision_sha256") != spec["model_revision_sha256"])
                or metadata.get("comfyui_converted") == "true"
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


def load_policy(model, path, spec):
    import torch

    state = _native_ab(model, path, spec)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.requires_grad:
                param.copy_(state[name])


class FrozenReference:
    """Share the unwrapped, frozen DiT. Only detached A/B tensors are duplicated."""

    def __init__(self, model, spec):
        import torch

        self.model = model
        self.weights = _native_ab(model, spec["preference"]["reference_lora_path"], spec)
        if spec.get("resume_mode", "none") == "none":
            for name, param in model.named_parameters():
                if param.requires_grad and not torch.equal(param, self.weights[name]):
                    raise ValueError(f"Initial policy differs from the reference at {name}")

    def __call__(self, *args, **kwargs):
        import torch

        with torch.no_grad():
            return torch.func.functional_call(self.model, self.weights, args, kwargs, strict=False)


def timestep_bin(cfg, pair_id, epoch, visit=None):
    import torch

    rng = torch.Generator()
    if cfg.get("dpo_timestep_sampling", "uniform") == "stratified":
        # Count actual global visits, not epochs: shuffled tails can be dropped.
        cycle, slot = divmod(epoch if visit is None else visit, STRATA)
        rng.manual_seed(_seed("rotation", cfg["seed"], pair_id, cycle))
        return torch.randperm(STRATA, generator=rng)[slot].item()
    rng.manual_seed(_seed("bin", cfg["seed"], epoch, pair_id))
    return torch.randint(STRATA, (1,), generator=rng).item()


def backward_pair(pipe, reference, accelerator, tensors, *, pair_id, epoch, cfg, draw, model_inputs,
                  check_initial=False, visit=None, repair_code=-1):
    """Compute and backpropagate one preference. The caller owns accumulate(), clipping and stepping."""
    import torch
    from torch.nn import functional as F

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
    k, index = draw(cfg, pair_id, epoch, visit)
    t = pipe.scheduler.timesteps[index:index + 1].to(chosen.device, torch.float32)
    eps = torch.randn(chosen.shape, dtype=chosen.dtype, device=chosen.device, generator=noise)

    def prepare(z):
        return pipe.scheduler.add_noise(z, eps, t), pipe.scheduler.training_target(z, eps, t)

    def mse(model, inputs):
        x, target = inputs
        velocity = pipe.model_fn(
            dit=model, **model_inputs, latents=x, timestep=t, **conditions,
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
    import torch

    logits, bins, kinds = rows[:, 5], rows[:, 7], rows[:, 8]

    def group(mask):
        subset = rows[mask]
        return _summary(subset) if len(subset) else {"pairs": 0}

    return {
        **dict(zip(_LOSSES, rows[:, :4].mean(0).tolist())),
        **_summary(rows),
        "logit_p05_p50_p95": torch.quantile(logits, logits.new_tensor([0.05, 0.5, 0.95])).tolist(),
        "bins": torch.bincount(bins.long(), minlength=STRATA).tolist(),
        "by_bin": [group(bins == i) for i in range(STRATA)],
        "by_type": {name: group(kinds == i) for i, name in
                    ((1, "repair"), (0, "original"), (-1, "unknown"))},
    }


def cuda_peaks(accelerator):
    """Cumulative PyTorch allocator peaks per rank. These do not include CPU or other UMA allocations."""
    import torch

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


class FlowDPOTraining:
    """The reference is the original parent, never a resumed policy."""

    loader_workers = 0
    use_empty_prompt = False
    require_batch_plan = True

    def training_data(self):
        spec = self.spec
        world_size = spec["world_size"]
        training_cfg = spec["training"]
        grad_accum = training_cfg["gradient_accumulation_steps"]
        fingerprint = validate_job(spec, world_size)
        dataset = self.pair_dataset(Path(spec["train_cache_dir"]), spec["preference"])
        if len(dataset) != spec["preference"]["pair_count"]:
            raise ValueError("Frozen pair count differs from the submitted version")
        plan = BatchPlan(len(dataset), world_size, 1, grad_accum, self.plan_seed(spec),
                         training_cfg["epochs"], fingerprint)
        self.plan = plan
        self.dataset = dataset
        self.past_epochs = 0
        self.skipped = {}
        print(f"[flow_dpo] version={spec['preference']['version_id']} pairs={len(dataset)} "
              f"mode={training_cfg['dpo_mode']} beta={training_cfg['dpo_beta']} "
              f"masks={spec['preference'].get('mask_count', 0)} mask_ratio={training_cfg.get('dpo_mask_ratio', 0)} "
              f"reference={spec['preference']['reference_sha256']} fingerprint={fingerprint}", flush=True)
        return dataset, plan

    def build_pipeline(self, is_main):
        pipe = super().build_pipeline(is_main)
        self.after_validation(pipe)
        return pipe

    def on_train_start(self, accelerator, dit, step):
        self.reference = FrozenReference(dit, self.spec)
        self.preference_metrics = Path(self.spec["output_dir"]) / "preference_metrics.jsonl"
        if accelerator.is_main_process:
            reset_metrics(self.preference_metrics, step)
        self.pair_stats = []

    def visit_index(self, pair_id, epoch):
        # Replay just the global discarded suffix for each completed epoch on
        # both ranks. This also reconstructs counts on a mid-epoch resume.
        used = self.plan.steps * self.plan.effective_batch
        if used < self.plan.samples:
            while self.past_epochs < epoch:
                for idx in self.plan.permutation(self.past_epochs)[used:]:
                    pid = self.dataset.pairs[idx][0]
                    self.skipped[pid] = self.skipped.get(pid, 0) + 1
                self.past_epochs += 1
        return epoch - self.skipped.get(pair_id, 0)

    def backward(self, pipe, accelerator, batch, empty_prompt, to_device, *, epoch, step):
        if len(batch) != 1:
            raise ValueError("Flow-DPO expects one preference pair per microbatch")
        item = batch[0]
        tensors = self.pair_tensors(item)
        inputs = to_device(tensors[:3])
        if len(tensors) == 4:
            # Preserve FP32 coverage fractions through the BF16 input transfer.
            inputs = (*inputs, tensors[3].to(device=accelerator.device))
        stats = self.pair_backward(
            pipe, self.reference, accelerator, inputs,
            pair_id=item["pair_id"], epoch=epoch, cfg=self.spec["training"],
            visit=self.visit_index(item["pair_id"], epoch), repair_code=item.get("repair_code", -1),
            check_initial=step == 0 and self.spec.get("resume_mode", "none") == "none",
        )
        self.pair_stats.append(stats)
        return float(stats[LOSS_INDEX])

    def check_grad_norm(self, grad_norm):
        import torch

        if not torch.isfinite(grad_norm):
            raise FloatingPointError("Non-finite Flow-DPO gradient norm")

    def report_step(self, accelerator, *, step, epoch, grad_norm, max_grad_norm, samples, elapsed):
        import torch

        # Accelerate may allocate a flat receive buffer. Gloo checks per-rank
        # tensor shapes as well as element counts, so gather a vector on both backends.
        local = torch.stack(self.pair_stats)
        rows = accelerator.gather(local.flatten()).view(-1, local.shape[-1])
        self.pair_stats.clear()
        peaks = cuda_peaks(accelerator)
        if len(rows) != samples:
            raise ValueError("Incomplete Flow-DPO optimizer step")
        if accelerator.is_main_process:
            details = {
                **step_metrics(rows.cpu()), "step": step, "epoch": epoch,
                "grad_norm": float(grad_norm), "clipped": bool(grad_norm > max_grad_norm),
                "clip_factor": min(1.0, max_grad_norm / (float(grad_norm) + 1e-6)),
                "pairs_per_sec": samples / elapsed, "version_id": self.spec["preference"]["version_id"],
                "cuda_peak_by_rank": peaks,
            }
            with self.preference_metrics.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(details, allow_nan=False) + "\n")
            print(f"[flow_dpo] step={step} margin={details['margin']:.6g} "
                  f"positive_fraction={details['positive_fraction']:.3f} "
                  f"logit_p05_p50_p95={details['logit_p05_p50_p95']}", flush=True)
            return {k: details[k] for k in (
                "delta_chosen", "delta_rejected", "margin", "positive_fraction", "saturated_fraction",
                "grad_norm", "clip_factor", "clipped", "anchor_loss", "by_bin", "by_type", "pairs",
            )}
