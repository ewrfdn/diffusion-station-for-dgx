#!/usr/bin/env python3
"""MiniMax H3 image features, distilled SFT and Flow-DPO for the shared trainer."""
from __future__ import annotations

import copy
import json
import math
import random
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

from contract_sdk import resolve_weight_paths
from h3_image_generator import GenerationContext
from model_adapter import ModelAdapter
from training_data import BatchPlan, _compute_epoch_batch_plan
from training_loop import (
    _parallel_validation,
    _request_validation,
    _update_ema,
    _validation_reason,
    main,
    train,
)
from training_lora import _attach_lora_output_dtype_hooks, _extract_lora_state_dict
from training_lora import _save_lora_safetensors as save_native_lora

# Keep imports used by older H3 tooling, including direct trainer tests.
__all__ = [
    "BatchPlan", "H3Adapter", "H3PreferenceAdapter", "_attach_lora_output_dtype_hooks", "_compute_epoch_batch_plan",
    "_extract_lora_state_dict", "_parallel_validation", "_request_validation", "_save_lora_safetensors",
    "_train", "_update_ema", "_validation_reason", "make_adapter", "time",
]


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


@contextmanager
def _validation_context(pipe, dit_unwrapped, units, spec, adapter):
    """Isolate validation from training, including on VAE load or sampling failure."""
    import numpy as np
    import torch
    from diffsynth.pipelines.minimax_h3_image import MiniMaxH3ImagePipeline, ModelConfig

    cfg = spec["validation"]
    settings = {"width": 1920, "height": 1088, "steps": 6, "cfg_scale": 1.0}
    settings.update({k: cfg[k] for k in (*settings, "min_generation_area") if k in cfg})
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


class H3Adapter(ModelAdapter):
    feature_script = "/opt/DiffSynth-Studio/examples/minimax_h3_image/model_training/train.py"
    format_version = "diffsynth_h3_v1"
    allow_legacy_resume = True
    require_batch_plan = False  # Historical single-image SFT snapshots predate BatchPlan.

    def encode_prompts(self):
        spec = self.spec
        import torch
        from diffsynth.pipelines.minimax_h3_image import (
            MINIMAX_H3_IMAGE_MAX_SEQUENCE_LENGTH,
            MiniMaxH3ImagePipeline,
            MiniMaxH3ImageUnit_PromptEmbedder,
            ModelConfig,
        )

        model_root = Path(f"/workspace/models/{spec['model_id']}/files")
        comps = spec["components"]
        text_encoder_dir = model_root / comps["text_encoder_subpath"]
        processor_dir = model_root / "processor"
        precision = spec.get("text_encoder_precision", "bf16")
        torch_dtype = torch.bfloat16 if precision == "bf16" else torch.float16

        pipe = MiniMaxH3ImagePipeline.from_pretrained(
            torch_dtype=torch_dtype,
            device="cuda",
            model_configs=[ModelConfig(path=resolve_weight_paths(text_encoder_dir))],
            processor_config=ModelConfig(path=str(processor_dir)),
        )
        embedder = MiniMaxH3ImageUnit_PromptEmbedder()

        encoded: list[dict[str, Any]] = []
        with torch.inference_mode():
            for item in spec["prompts"]:
                out = embedder.process(
                    pipe,
                    prompt=item["text"],
                    vision_images=None,
                    max_sequence_length=MINIMAX_H3_IMAGE_MAX_SEQUENCE_LENGTH,
                )
                encoded.append(
                    {
                        "index": int(item["index"]),
                        "label": item.get("label", ""),
                        "text": item["text"],
                        "seed": int(item.get("seed", 42)),
                        "prompt_embeds": out["prompt_embeds"].detach().to("cpu", dtype=torch.bfloat16),
                        "text_token_tags": out["text_token_tags"].detach().to("cpu"),
                    }
                )
        return encoded

    @property
    def batch_size(self):
        return self.spec["training"].get("micro_batch_size", 1)

    @property
    def packed(self):
        return self.batch_size > 1

    def training_data(self):
        if self.packed and self.spec.get("model_precision", "bf16") != "bf16":
            raise ValueError("Multi-image H3 training requires a BF16 base model")
        dataset, plan = super().training_data()
        expected = self.spec.get("train_cache_item_count")
        if expected is not None and len(dataset) != expected:
            raise ValueError("H3 cache item count differs from the submitted job")
        return dataset, plan

    def build_pipeline(self, is_main):
        import torch
        from diffsynth.pipelines.minimax_h3_image import (
            MiniMaxH3ImagePipeline,
            MiniMaxH3ImageUnit_PackedSequenceBuilder,
            ModelConfig,
        )

        spec = self.spec
        training_cfg = spec["training"]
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
        self.val_units = list(pipe.units)
        self.packed_seq_builder = MiniMaxH3ImageUnit_PackedSequenceBuilder()
        timestep_weighting = str(training_cfg.get("timestep_weighting", "uniform"))
        pipe.scheduler.set_timesteps(6, training=True, distilled=True)
        applied_ts_weights = _apply_timestep_weighting(pipe.scheduler, timestep_weighting)
        if is_main:
            print(f"[loss] timestep_weighting={timestep_weighting} weights={applied_ts_weights}", flush=True)
        if pipe.pdd_heads is not None:
            pipe.pdd_heads.requires_grad_(False)
        return pipe

    def build_training_model(self, is_main):
        pipe = super().build_training_model(is_main)
        self.frozen_adapter = None
        path = self.spec.get("training_adapter_path")
        if path:
            strength = float(self.spec["training"].get("training_adapter_strength", 1.0))
            self.frozen_adapter = FrozenTrainingAdapterController.attach_from_safetensors(
                pipe.dit, Path(path), strength=strength,
            )
            if is_main:
                print(
                    f"[training_adapter] loaded {Path(path).name} matched_modules={self.frozen_adapter.matched_modules} "
                    f"unmatched={getattr(self.frozen_adapter, 'unmatched_count', 0)} "
                    f"strength={strength:.2f} (frozen during train, disabled during val & export)",
                    flush=True,
                )
        return pipe

    def wrap_dit(self, dit):
        if self.packed:
            from h3_packed import PackedH3

            return PackedH3(dit)
        return dit

    def unwrap_dit(self, module):
        return module.dit if self.packed else module

    def on_device(self, pipe):
        import torch

        if pipe.pdd_heads is not None:
            pipe.pdd_heads.to(device=pipe.device)
        if self.frozen_adapter is not None:
            self.frozen_adapter.to(device=pipe.device, dtype=torch.bfloat16)

    def prepare_inputs(self, sample, empty_prompt):
        dropout = float(self.spec["training"].get("caption_dropout", 0.0))
        inputs = _sample_inputs(sample, empty_prompt, dropout, self.packed_seq_builder)
        if self.packed:
            from h3_packed import check_layout

            check_layout(inputs)
        return inputs

    def compute_loss(self, pipe, inputs):
        if len(inputs) != self.batch_size:
            raise ValueError("H3 input count differs from the configured micro-batch size")
        if self.packed:
            from h3_packed import packed_losses

            return packed_losses(pipe, inputs).mean()
        return super().compute_loss(pipe, inputs)

    def validation_context(self, pipe, dit):
        return _validation_context(pipe, dit, self.val_units, self.spec, self.frozen_adapter)


class H3PreferenceAdapter(H3Adapter):
    """The reference is the original parent, never a resumed policy."""

    loader_workers = 0
    use_empty_prompt = False
    require_batch_plan = True

    def training_data(self):
        import h3_pair_loss
        from pair_data import PairDataset

        spec = self.spec
        world_size = spec["world_size"]
        training_cfg = spec["training"]
        grad_accum = training_cfg["gradient_accumulation_steps"]
        fingerprint = h3_pair_loss.validate_job(spec, world_size)
        dataset = PairDataset(Path(spec["train_cache_dir"]), spec["preference"])
        if len(dataset) != spec["preference"]["pair_count"]:
            raise ValueError("Frozen pair count differs from the submitted version")
        plan = BatchPlan(len(dataset), world_size, 1, grad_accum, h3_pair_loss.permutation_seed(spec),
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

    def after_validation(self, pipe):
        import h3_pair_loss

        h3_pair_loss.check_schedule(pipe)

    def load_lora(self, dit, path):
        import h3_pair_loss

        h3_pair_loss.load_policy(dit, path, self.spec)

    def on_train_start(self, accelerator, dit, step):
        import h3_pair_loss

        self.reference = h3_pair_loss.FrozenReference(dit, self.spec)
        self.preference_metrics = Path(self.spec["output_dir"]) / "preference_metrics.jsonl"
        if accelerator.is_main_process:
            h3_pair_loss.reset_metrics(self.preference_metrics, step)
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
        import h3_pair_loss

        # pair_backward owns the backward passes for both standard and streaming DPO.
        item = batch[0]
        tensors = h3_pair_loss.pair_tensors(item)
        inputs = to_device(tensors[:3])
        if len(tensors) == 4:
            # Preserve FP32 coverage fractions through the BF16 input transfer.
            inputs = (*inputs, tensors[3].to(device=accelerator.device))
        stats = h3_pair_loss.pair_backward(
            pipe, self.reference, accelerator, inputs,
            pair_id=item["pair_id"], epoch=epoch, cfg=self.spec["training"],
            visit=self.visit_index(item["pair_id"], epoch), repair_code=item.get("repair_code", -1),
            check_initial=step == 0 and self.spec.get("resume_mode", "none") == "none",
        )
        self.pair_stats.append(stats)
        return float(stats[h3_pair_loss.LOSS_INDEX])

    def check_grad_norm(self, grad_norm):
        import torch

        if not torch.isfinite(grad_norm):
            raise FloatingPointError("Non-finite Flow-DPO gradient norm")

    def report_step(self, accelerator, *, step, epoch, grad_norm, max_grad_norm, samples, elapsed):
        import h3_pair_loss
        import torch

        # Accelerate may allocate a flat receive buffer. Gloo checks per-rank
        # tensor shapes as well as element counts, so gather a vector on both backends.
        local = torch.stack(self.pair_stats)
        rows = accelerator.gather(local.flatten()).view(-1, local.shape[-1])
        self.pair_stats.clear()
        peaks = h3_pair_loss.cuda_peaks(accelerator)
        if len(rows) != samples:
            raise ValueError("Incomplete Flow-DPO optimizer step")
        if accelerator.is_main_process:
            details = {
                **h3_pair_loss.step_metrics(rows.cpu()), "step": step, "epoch": epoch,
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


def make_adapter(spec: dict) -> H3Adapter:
    objective = spec.get("training", {}).get("objective", "sft")
    if objective not in ("sft", "flow_dpo") or (objective == "flow_dpo") != bool(spec.get("preference")):
        raise ValueError("Training objective and preference binding are inconsistent")
    return H3PreferenceAdapter(spec) if objective == "flow_dpo" else H3Adapter(spec)


# Keep the original Python API for callers that explicitly select the H3 runner.
def _save_lora_safetensors(model, path, spec, *, dtype=None):
    save_native_lora(model, path, spec, dtype=dtype, format_version=H3Adapter.format_version)


def _train(spec: dict) -> int:
    return train(make_adapter(spec))


if __name__ == "__main__":
    raise SystemExit(main())
