"""The H3-specific distilled schedule and packed inputs for offline Flow-DPO."""
from __future__ import annotations

import torch
from flow_dpo import (
    LOSS_INDEX,
    FrozenReference,
    backward_pair,
    cuda_peaks,
    load_policy,
    permutation_seed,
    reset_metrics,
    step_metrics,
    timestep_bin,
    validate_job,
)

# Preserve the H3 trainer API used by existing tooling.
__all__ = [
    "LOSS_INDEX",
    "FrozenReference",
    "check_schedule",
    "cuda_peaks",
    "load_policy",
    "pair_backward",
    "pair_tensors",
    "permutation_seed",
    "reset_metrics",
    "step_metrics",
    "timestep_bin",
    "validate_job",
]

_SIGMAS = (1.0, 0.967523694, 0.887548506, 0.75, 0.532773912, 0.232008874)
_CONDITIONS = ("prompt_embeds", "position_ids", "token_tags", "image_indices", "text_indices")


def check_schedule(pipe):
    grid = torch.tensor(_SIGMAS, dtype=torch.float32)
    schedule = pipe.scheduler
    if (getattr(pipe.pdd_heads, "num_heads", None) != len(grid) or not schedule.training
            or any(p.requires_grad for p in pipe.pdd_heads.parameters())
            or schedule.sigmas.shape != grid.shape or schedule.timesteps.shape != grid.shape
            or not torch.allclose(schedule.sigmas.cpu().float(), grid, atol=1e-6, rtol=0)
            or not torch.allclose(schedule.timesteps.cpu().float(), grid * 1000, atol=1e-3, rtol=0)):
        raise ValueError("Flow-DPO requires six frozen H3 PDD heads and their distilled training schedule")


def pair_tensors(item):
    # PairDataset checks matching text, layout, shapes and hashes before either side is sent to CUDA.
    chosen, rejected = item["chosen"], item["rejected"]
    inputs = {**chosen[0], **chosen[1]}
    tensors = chosen[0]["input_latents"], rejected[0]["input_latents"], {k: inputs[k] for k in _CONDITIONS}
    return (*tensors, item["mask"]) if "mask" in item else tensors


def _draw(cfg, pair_id, epoch, visit):
    k = timestep_bin(cfg, pair_id, epoch, visit)
    return k, k


def pair_backward(pipe, reference, accelerator, tensors, **kwargs):
    return backward_pair(pipe, reference, accelerator, tensors, draw=_draw,
                         model_inputs={"pdd_heads": pipe.pdd_heads}, **kwargs)
