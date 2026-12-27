"""Variable-length text-to-image SFT for the pinned MiniMax H3-Image DiT.

The stock pipeline builds one segment and chooses one PDD head. Here we use the
same projections, refiner, DiT blocks, checkpointing and heads inside a single
DDP forward, with independent segment boundaries for both attention stacks.
"""

from __future__ import annotations

from itertools import accumulate

import torch
from diffsynth.core.gradient import gradient_checkpoint_forward
from diffsynth.models.minimax_h3_dit import (
    MINIMAX_H3_ADALN_MODALITY_NUM,
    patchify_video,
)
from diffsynth.models.minimax_h3_image_dit import _parameter_dtype
from diffsynth.pipelines.minimax_h3_image import MINIMAX_H3_IMAGE_SAMPLE_SIGMAS
from torch import nn
from torch.nn import functional as F


def check_layout(item: dict) -> None:
    """Check on CPU before offsetting cached indices into a shared sequence."""
    if item.get("num_reference_rows", 0) or item.get("reference_latents") or "first_frame_latents" in item:
        raise ValueError("Packed H3 training requires text-to-image features without reference frames")
    latent, text = item["input_latents"], item["prompt_embeds"]
    if (
        latent.ndim != 5
        or latent.shape[0] != 1
        or latent.shape[2] != 1
        or any(d % 2 for d in latent.shape[-2:])
        or text.ndim != 2
        or not len(text)
    ):
        raise ValueError("Expected one H3 image latent and nonempty prompt embeddings per cached sample")
    image_len = latent.shape[-2] * latent.shape[-1] // 4
    size = len(text) + image_len
    if (
        item["position_ids"].shape != (1, size, 3)
        or item["token_tags"].shape != (size,)
        or not torch.equal(item["text_indices"].flatten(), torch.arange(len(text)))
        or not torch.equal(item["image_indices"].flatten(), torch.arange(len(text), size))
    ):
        raise ValueError("Cached H3 text/image indices or RoPE grid do not match this sample")


class PackedH3(nn.Module):
    def __init__(self, dit):
        super().__init__()
        self.dit = dit

    def forward(self, items, noisy_rows, times, head_indices, heads):
        model = self.dit
        lengths = [len(x["token_tags"]) for x in items]
        text_lengths = [len(x["prompt_embeds"]) for x in items]
        # The pinned attention backend reads bounds with .tolist(). Keep these
        # tiny arrays on CPU to avoid a device synchronization in every block.
        bounds = list(accumulate(lengths, initial=0))
        segments = torch.tensor(bounds, dtype=torch.int32)
        text_segments = torch.tensor(list(accumulate(text_lengths, initial=0)), dtype=torch.int32)

        def positions(key):
            return torch.cat([x[key].flatten().long() + offset for x, offset in zip(items, bounds)])

        image_pos = positions("image_indices")
        text_pos = positions("text_indices")
        tags = torch.cat([x["token_tags"] for x in items]).long()
        time_ids = torch.cat([tags.new_full((size,), i) for i, size in enumerate(lengths)])
        modality = time_ids * MINIMAX_H3_ADALN_MODALITY_NUM + tags.clamp_min(0)
        # Each segment keeps its own spatial scale and starts its text clock at zero.
        freqs = model.rope(torch.cat([x["position_ids"] for x in items], dim=1))
        temb = model.time_embedder(times, dtype=_parameter_dtype(model.time_embedder.proj_in))

        images = model.video_patch_proj(torch.cat(noisy_rows).to(_parameter_dtype(model.video_patch_proj)))
        prompts = torch.cat([x["prompt_embeds"] for x in items])
        text = model.condition_proj(prompts.to(_parameter_dtype(model.condition_proj)))
        text = model.token_refiner(text, cu_seqlens=text_segments, max_seqlen=max(text_lengths))
        hidden = text.new_zeros((sum(lengths), model.hidden_size))
        hidden.index_copy_(0, text_pos, text)
        hidden.index_copy_(0, image_pos, images.to(text.dtype))
        for block in model.blocks:
            hidden = gradient_checkpoint_forward(
                block,
                True,
                False,
                hidden,
                t_emb=temb,
                combined_indices=modality,
                rope_freqs=freqs,
                cu_seqlens=segments,
                max_seqlen=max(lengths),
            )
        hidden = model.final_layer(hidden, t_emb=temb, timestep_indices=time_ids)
        image_rows = hidden.index_select(0, image_pos).to(heads.dtype)
        parts = image_rows.split([len(row) for row in noisy_rows])
        # H3 heads predict the data-ward velocity. Flow matching uses noise - clean.
        return [-heads(part, head) for part, head in zip(parts, head_indices, strict=True)]


def packed_losses(pipe, items):
    """Return a weighted mean over real patch elements for each image, before averaging images."""
    scheduler = pipe.scheduler
    noisy_rows, targets, weights, times = [], [], [], []
    for item in items:
        n = len(scheduler.timesteps)
        low = int(item.get("min_timestep_boundary", 0) * n)
        high = int(item.get("max_timestep_boundary", 1) * n)
        index = torch.randint(low, high, (1,))
        timestep = scheduler.timesteps[index].to(dtype=pipe.torch_dtype, device=pipe.device)
        clean = item["input_latents"]
        noise = torch.randn_like(clean) * item.get("noise_scale", 1.0)
        noisy_rows.append(patchify_video(scheduler.add_noise(clean, noise, timestep)))
        targets.append(patchify_video(scheduler.training_target(clean, noise, timestep)))
        weights.append(scheduler.training_weight(timestep))
        times.append(1 - timestep.float() / 1000)
    times = torch.cat(times)
    grid = times.new_tensor(MINIMAX_H3_IMAGE_SAMPLE_SIGMAS)
    heads = (grid - (1 - times[:, None])).abs().argmin(dim=1).tolist()
    predictions = pipe.dit(items, noisy_rows, times, heads, pipe.pdd_heads)
    return torch.stack(
        [
            F.mse_loss(pred.float(), target.float()) * weight
            for pred, target, weight in zip(predictions, targets, weights, strict=True)
        ]
    )
