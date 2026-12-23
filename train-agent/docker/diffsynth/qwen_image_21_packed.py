"""Packed Qwen-Image-2.1 text-to-image SFT for the pinned DiffSynth DiT.

The upstream forward uses the first sample's image grid, text prefix and target
mask for the whole batch. Keep the original per-image RoPE and attention domains
while applying projections and MLPs to all tokens in one checkpointed DDP graph.
"""

from __future__ import annotations

import torch
from diffsynth.core.gradient import gradient_checkpoint_forward
from diffsynth.models.qwen_image_21_dit import _attention, apply_rotary_emb_qwen
from diffsynth.pipelines.qwen_image_21 import patchify
from torch import nn
from torch.nn import functional as F


def _packed_attention(attn, hidden, rotary, lengths, masks):
    def project(layer):
        return layer(hidden).unflatten(-1, (attn.heads, -1))

    value = project(attn.to_v)
    query = attn.norm_q(project(attn.to_q)).to(value.dtype)
    key = attn.norm_k(project(attn.to_k)).to(value.dtype)
    query = apply_rotary_emb_qwen(query, rotary, use_real=False)
    key = apply_rotary_emb_qwen(key, rotary, use_real=False)
    # Each prompt is causal. Its image attends to the entire *same* sample.
    # Slicing K/V avoids a quadratic cross-image mask at 1080p.
    segments = [tensor.split(lengths, dim=1) for tensor in (query, key, value)]
    outputs = []
    for q, k, v, (prefix, valid) in zip(*segments, masks, strict=True):
        n = prefix.shape[-1]
        outputs.append(_attention(q[:, :n], k[:, :n], v[:, :n], attn_mask=prefix))
        outputs.append(_attention(q[:, n:], k, v, attn_mask=valid))
    combined = torch.cat(outputs, dim=1).flatten(2, 3).to(query.dtype)
    return attn.to_out[1](attn.to_out[0](combined))


def _packed_block(hidden, block, modulation, rotary, lengths, masks):
    scale1, gate1, scale2, gate2 = modulation
    inputs = block.img_norm1(hidden) * scale1
    hidden = hidden + gate1 * _packed_attention(block.attn, inputs, rotary, lengths, masks)
    return hidden + gate2 * block.img_mlp(block.img_norm2(hidden) * scale2)


class PackedQwen(nn.Module):
    def __init__(self, dit):
        super().__init__()
        self.dit = dit
        if not dit.causal_condition:
            raise ValueError("Qwen packed training requires the standard causal text prefix")

    def forward(self, items, noisy, times):
        dit = self.dit
        text_lengths = [item["prompt_embeds"].shape[1] for item in items]
        image_lengths = [x.shape[-2] * x.shape[-1] for x in noisy]
        lengths = [t + n for t, n in zip(text_lengths, image_lengths, strict=True)]
        texts = dit.txt_in(torch.cat([item["prompt_embeds"] for item in items], dim=1))
        images = dit.img_in(torch.cat([patchify(x) for x in noisy], dim=1))
        device = images.device
        parts, freqs, owners, masks = [], [], [], []
        for i, (text, image) in enumerate(zip(texts.split(text_lengths, 1), images.split(image_lengths, 1), strict=True)):
            parts.extend((text, image))
            t, n = text_lengths[i], image_lengths[i]
            h, w = noisy[i].shape[-2:]
            positions = torch.arange(t + n, device=device) >= t
            freqs.append(dit.pos_embed([(1, h, w)], positions, device=device))
            owners.append(torch.where(positions, i, len(items)))
            causal = torch.ones(t, t, device=device, dtype=torch.bool).tril()[None, None]
            valid = items[i]["prompt_embeds_mask"]
            if valid is not None:
                valid = valid.bool()[:, None, None, :]
                causal = causal & valid
                valid = F.pad(valid, (0, n), value=True)
            masks.append((causal, valid))

        hidden = torch.cat(parts, dim=1)
        rotary = torch.cat(freqs)
        # The last timestep is shared by prompt tokens only. Each image keeps
        # its own timestep. These frozen modulations are reused by all blocks.
        times = (times / 1000).to(images.dtype)
        temb = dit.time_text_embed(torch.cat((times, times.new_zeros(1))), images)
        owner = torch.cat(owners)
        s1, g1, s2, g2 = dit.modulation(temb).chunk(4, dim=-1)
        modulation = tuple(x.index_select(0, owner) for x in (1 + s1, g1.tanh(), 1 + s2, g2.tanh()))
        for block in dit.transformer_blocks:
            hidden = gradient_checkpoint_forward(
                _packed_block, True, False, hidden, block, modulation, rotary, lengths, masks
            )
        # Only target image tokens contribute to the denoising loss.
        outputs = [
            dit.norm_out(part[:, text_lengths[i]:], temb[i:i + 1])
            for i, part in enumerate(hidden.split(lengths, 1))
        ]
        return dit.proj_out(torch.cat(outputs, dim=1)).split(image_lengths, dim=1)


def packed_loss(pipe, items):
    """Match FlowMatchSFTLoss per sample, with equal weight per image regardless of area."""
    scheduler = pipe.scheduler
    noisy, times, targets, weights = [], [], [], []
    for item in items:
        clean = item["input_latents"]
        index = torch.randint(0, len(scheduler.timesteps), (1,))
        t = scheduler.timesteps[index].to(device=clean.device, dtype=pipe.torch_dtype)
        noise = torch.randn_like(clean)
        times.append(t)
        noisy.append(scheduler.add_noise(clean, noise, t))
        targets.append(patchify(scheduler.training_target(clean, noise, t)))
        weights.append(scheduler.training_weight(t))
    predictions = pipe.dit(items, noisy, torch.cat(times))
    losses = [
        F.mse_loss(pred.float(), target.float()) * weight
        for pred, target, weight in zip(predictions, targets, weights, strict=True)
    ]
    return torch.stack(losses).mean()
