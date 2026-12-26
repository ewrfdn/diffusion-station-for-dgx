"""Standalone image conditioning staged alongside val_cache.py for validation only."""

from __future__ import annotations

from pathlib import Path


def _h3(root, components):
    import torch
    from contract_sdk import resolve_weight_paths
    from diffsynth.pipelines.minimax_h3_image import (
        MINIMAX_H3_IMAGE_IMAGE_TAG,
        MINIMAX_H3_IMAGE_MAX_SEQUENCE_LENGTH,
        MiniMaxH3ImagePipeline,
        MiniMaxH3ImageUnit_EditImageResize,
        MiniMaxH3ImageUnit_PromptEmbedder,
        ModelConfig,
    )

    pipe = MiniMaxH3ImagePipeline.from_pretrained(
        torch_dtype=torch.bfloat16, device="cuda",
        model_configs=[ModelConfig(path=resolve_weight_paths(root / components["text_encoder_subpath"]))],
        processor_config=ModelConfig(path=str(root / (components.get("processor_subpath") or "processor"))),
    )
    pipe.text_encoder.eval()
    resize = MiniMaxH3ImageUnit_EditImageResize()
    embedder = MiniMaxH3ImageUnit_PromptEmbedder()

    def encode(text, images):
        vision = resize.process(pipe, edit_image=images)["vision_images"]
        result = embedder.process(pipe, prompt=text, vision_images=vision,
                                  max_sequence_length=MINIMAX_H3_IMAGE_MAX_SEQUENCE_LENGTH)
        tags = result["text_token_tags"].detach().cpu()
        if not (tags == MINIMAX_H3_IMAGE_IMAGE_TAG).any():
            raise ValueError("H3 encoder discarded the reference images")
        return {"prompt_embeds": result["prompt_embeds"].detach().to("cpu", dtype=torch.bfloat16),
                "text_token_tags": tags}

    return encode


def _qwen(root, spec, config):
    from diffsynth.pipelines.qwen_image_21 import QwenImage21Unit_EditImageEmbedder
    from qwen_image_21 import PROMPT_FIELDS, QwenImage21Cache

    encoder = QwenImage21Cache(spec)
    encoder._load(root, with_vae=True)
    resize = QwenImage21Unit_EditImageEmbedder()

    def encode(text, images):
        edits = resize.process(encoder.pipe, edit_image=images, height=config["height"], width=config["width"],
                               tiled=False, tile_size=256, tile_stride=192)

        def condition(prompt):
            result = encoder.embedder.process(encoder.pipe, prompt=prompt, edit_image=edits["edit_image"],
                                              edit_latents=edits["edit_latents"])
            if not result["edit_image_pad_mask"].any():
                raise ValueError("Qwen encoder discarded the reference images")
            return {k: None if result[k] is None else result[k].detach().cpu().contiguous() for k in PROMPT_FIELDS}

        positive = condition(text)
        if config["negative_prompt"] is not None:
            positive["negative_condition"] = condition(config["negative_prompt"])
        return positive

    return encode


def encode_images(spec, read_images):
    """Stream one CPU condition at a time. Keep seed-dependent VAE noise out of the shared cache."""
    import torch

    root = Path("/workspace/models") / spec["model_id"] / "files"
    config = spec["encoder_config"]["image_conditioning"]
    with torch.inference_mode():
        if spec["model_profile_id"] == "minimax_h3_image":
            encode = _h3(root, spec["components"])
        elif spec["model_profile_id"] == "qwen_image_21":
            encode = _qwen(root, spec, config)
        else:
            raise ValueError("Unsupported image validation model")
        for prompt in spec["prompts"]:
            images = read_images(Path(spec["val_cache_dir"]), prompt)
            yield {"index": prompt["index"], "text": prompt["text"], **encode(prompt["text"], images)}
