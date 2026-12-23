"""Shared PEFT injection and LoRA-only snapshots for DiffSynth models."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any


def inject_lora(dit, lora_cfg, *, is_main):
    import torch
    from peft import LoraConfig, inject_adapter_in_model

    dit.requires_grad_(False)
    # Inject PEFT LoRA honoring explicit lora_alpha (never silently defaulting alpha=rank).
    # Keep trainable LoRA weights in FP32 master precision so AdamW/AdamW8bit updates never
    # suffer bfloat16 ULP underflow at low LRs (1e-5..4e-5), and attach output-dtype hooks so
    # attention receives BF16 Q/K/V while published checkpoints stay compact.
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
    return dit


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
    format_version: str,
    dtype: Any | None = None,
    extra_metadata: dict[str, str] | None = None,
) -> None:
    from safetensors.torch import save_file

    state = _extract_lora_state_dict(model, dtype=dtype)
    metadata = {
        **(extra_metadata or {}),
        "lora_rank": str(spec["lora"]["rank"]),
        "lora_alpha": str(spec["lora"]["alpha"]),
        "model_profile_id": str(spec["model_profile_id"]),
        "format_version": format_version,
        "master_weight_dtype": "float32",
    }
    if spec.get("model_revision_sha256"):
        metadata["model_revision_sha256"] = spec["model_revision_sha256"]
    tmp_path = path.with_suffix(".safetensors.tmp")
    save_file(state, str(tmp_path), metadata=metadata)
    os.chmod(tmp_path, 0o644)
    tmp_path.replace(path)


def load_lora(dit, path: Path, spec: dict, *, format_version: str, allow_legacy: bool = False) -> None:
    """Allow missing frozen weights, never a missing, extra or incompatible LoRA."""
    import torch
    from safetensors import safe_open

    expected = {name: p for name, p in dit.named_parameters() if p.requires_grad}
    with safe_open(str(path), framework="pt", device="cpu") as weights:
        metadata = weights.metadata() or {}
        if not allow_legacy and not {"model_profile_id", "format_version", "lora_rank", "lora_alpha"} <= metadata.keys():
            raise ValueError("Checkpoint is missing model or LoRA metadata")
        if spec.get("model_revision_sha256") and (
            metadata.get("model_revision_sha256", spec["model_revision_sha256"] if allow_legacy else None)
            != spec["model_revision_sha256"]
        ):
            raise ValueError("Checkpoint model revision mismatch")
        if (metadata.get("model_profile_id", spec["model_profile_id"]) != spec["model_profile_id"]
                or metadata.get("format_version", format_version) != format_version
                or metadata.get("comfyui_converted") == "true"):
            raise ValueError("Checkpoint model or LoRA format mismatch")
        if (int(metadata.get("lora_rank", spec["lora"]["rank"])) != spec["lora"]["rank"]
                or float(metadata.get("lora_alpha", spec["lora"]["alpha"])) != spec["lora"]["alpha"]):
            raise ValueError("Checkpoint LoRA rank or alpha mismatch")
        keys = set(weights.keys())
        if not expected or keys != expected.keys():
            raise ValueError(f"Checkpoint LoRA keys differ: missing={sorted(expected.keys() - keys)}, "
                             f"unexpected={sorted(keys - expected.keys())}")
        state = {name: weights.get_tensor(name) for name in expected}
    for name, param in expected.items():
        if state[name].shape != param.shape or not state[name].is_floating_point():
            raise ValueError(f"Checkpoint LoRA tensor incompatible: {name}")
    dit.load_state_dict(state, strict=False)
    for param in expected.values():
        if param.dtype != torch.float32:
            param.data = param.data.to(torch.float32)
