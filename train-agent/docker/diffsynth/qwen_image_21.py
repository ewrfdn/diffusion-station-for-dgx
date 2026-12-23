"""Offline text-to-image feature encoding for the standard Qwen-Image-2.1 model."""
from __future__ import annotations

import csv
import os
from pathlib import Path

from model_adapter import CacheAdapter

FEATURE_VERSION = "qwen_image_21_sft_v1"
PROMPT_VERSION = "qwen_image_21_prompt_v1"
PROMPT_FIELDS = ("prompt_embeds", "prompt_embeds_mask", "edit_image_pad_mask")


def validate_prompt(item: dict) -> None:
    import torch

    if not isinstance(item, dict) or not all(k in item for k in PROMPT_FIELDS):
        raise ValueError("Incomplete Qwen-Image-2.1 text condition")
    embeds, mask, image_mask = (item[k] for k in PROMPT_FIELDS)
    if (not torch.is_tensor(embeds) or embeds.ndim != 3 or embeds.shape[0] != 1 or embeds.shape[2] != 4096
            or not embeds.shape[1] or embeds.dtype != torch.bfloat16 or not torch.isfinite(embeds).all()):
        raise ValueError("Invalid Qwen-Image-2.1 prompt embeddings")
    if mask is not None and (
        not torch.is_tensor(mask) or mask.shape != embeds.shape[:2] or mask.dtype not in (torch.int32, torch.int64)
        or not mask.any() or not ((mask == 0) | (mask == 1)).all()
    ):
        raise ValueError("Invalid Qwen-Image-2.1 prompt mask")
    if (not torch.is_tensor(image_mask) or image_mask.dtype != torch.bool
            or image_mask.shape != embeds.shape[:2] or image_mask.any()):
        raise ValueError("Invalid Qwen-Image-2.1 text-to-image padding mask")


def validate_features(sample) -> None:
    import torch

    if not isinstance(sample, tuple) or len(sample) != 3:
        raise ValueError("Invalid Qwen-Image-2.1 feature layout")
    shared, positive, negative = sample
    if (not isinstance(shared, dict) or set(shared) != {"input_latents", "feature_version"}
            or shared["feature_version"] != FEATURE_VERSION or negative != {}):
        raise ValueError("Invalid Qwen-Image-2.1 feature version or fields")
    latent = shared["input_latents"]
    if (not torch.is_tensor(latent) or latent.ndim != 4 or latent.shape[:2] != (1, 64)
            or any(size <= 0 or size % 2 for size in latent.shape[-2:])
            or latent.dtype != torch.bfloat16 or not torch.isfinite(latent).all()):
        raise ValueError("Invalid Qwen-Image-2.1 image latents")
    validate_prompt(positive)
    if set(positive) != set(PROMPT_FIELDS):
        raise ValueError("Unexpected Qwen-Image-2.1 text fields")


def _weights(folder: Path, pattern: str) -> str | list[str]:
    files = sorted(str(p) for p in folder.glob(pattern) if p.is_file())
    if not files:
        raise FileNotFoundError(f"No Qwen-Image-2.1 weights at {folder / pattern}")
    return files[0] if len(files) == 1 else files


def _save(path: Path, data) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def _image_reader(base: Path, res: dict):
    from diffsynth.core import UnifiedDataset

    if res.get("align_multiple", 32) != 32:
        raise ValueError("Qwen-Image-2.1 requires 32-pixel alignment")
    if res["mode"] == "max_pixels":
        size = {"max_pixels": int(res["max_pixels"]), "min_pixels": 65536}
    elif res["mode"] == "fixed" and all(res[k] > 0 and res[k] % 32 == 0 for k in ("height", "width")):
        size = {"height": res["height"], "width": res["width"]}
    else:
        raise ValueError("Invalid Qwen-Image-2.1 resolution")
    return UnifiedDataset.default_image_operator(
        base_path=str(base), height_division_factor=32, width_division_factor=32,
        convert_RGB=False, convert_RGBA=True, **size,
    )


class QwenImage21Cache(CacheAdapter):
    format_version = "diffsynth_qwen_image_21_v1"

    def __init__(self, spec):
        super().__init__(spec)
        if spec.get("text_encoder_precision", "bf16") != "bf16":
            raise ValueError("Qwen-Image-2.1 caching requires BF16")
        if spec.get("feature_version", FEATURE_VERSION) != FEATURE_VERSION:
            raise ValueError("Unsupported Qwen-Image-2.1 feature version")
        config = spec.get("encoder_config") or {}
        if config.get("encoding_version", PROMPT_VERSION) != PROMPT_VERSION:
            raise ValueError("Unsupported Qwen-Image-2.1 prompt encoding")

    def _load(self, root: Path, *, with_vae: bool):
        # Use the local processor, including the model's own chat template.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        import torch
        from diffsynth.pipelines.qwen_image_21 import (
            ModelConfig,
            QwenImage21Pipeline,
            QwenImage21Unit_PromptEmbedder,
        )

        comps = self.spec["components"]
        processor = root / comps.get("processor_subpath", "processor")
        if not processor.is_dir():
            raise FileNotFoundError(f"Missing Qwen-Image-2.1 processor at {processor}")
        configs = [ModelConfig(path=_weights(root / comps["text_encoder_subpath"], "model*.safetensors"))]
        if with_vae:
            configs.append(ModelConfig(path=_weights(root / comps["vae_subpath"], "diffusion_pytorch_model*.safetensors")))
        pipe = QwenImage21Pipeline.from_pretrained(
            torch_dtype=torch.bfloat16, device="cuda", model_configs=configs,
            processor_config=ModelConfig(path=str(processor)),
        )
        if pipe.processor is None or pipe.text_encoder is None or (with_vae and pipe.vae is None):
            raise ValueError("Qwen-Image-2.1 encoder components did not load")
        pipe.text_encoder.eval()
        if with_vae:
            pipe.vae.eval()
            pipe.scheduler.set_timesteps(1000, training=True)
        self.pipe = pipe
        self.embedder = QwenImage21Unit_PromptEmbedder()

    def _condition(self, text: str) -> dict:
        # The upstream embedder handles empty prompts and trims the system tokens.
        out = self.embedder.process(self.pipe, prompt=text, edit_image=None)
        return {k: None if out[k] is None else out[k].detach().cpu().contiguous() for k in PROMPT_FIELDS}

    def _prompt(self, item: dict) -> dict:
        condition = self._condition(item["text"])
        validate_prompt(condition)
        return {"index": int(item["index"]), "label": item.get("label", ""),
                "seed": int(item.get("seed", 42)), "text": item["text"], **condition}

    def encode_prompts(self) -> list[dict]:
        import torch

        self._load(Path("/workspace/models") / self.spec["model_id"] / "files", with_vae=False)
        with torch.inference_mode():
            return [self._prompt(item) for item in self.spec["prompts"]]

    def encode_features(self, root: Path) -> None:
        import torch
        from diffsynth.pipelines.qwen_image_21 import QwenImage21Unit_InputImageEmbedder

        spec = self.spec
        if spec.get("feature_version") != FEATURE_VERSION:
            raise ValueError("Qwen-Image-2.1 training cache needs a versioned shard")
        reader = _image_reader(Path(spec["dataset_base_path"]), spec["resolution_profile"])
        self._load(root, with_vae=True)
        encoder = QwenImage21Unit_InputImageEmbedder()
        output = Path(spec["output_shard_dir"]) / "0"
        with torch.inference_mode(), Path(spec["dataset_metadata_path"]).open(encoding="utf-8", newline="") as stream:
            for index, row in enumerate(csv.DictReader(stream)):
                image = reader(row["image"])
                # Run just the deterministic upstream units. No DiT, PIL, noise or KV state is serialized.
                latent = encoder.process(self.pipe, noise=None, input_image=image)["input_latents"]
                if image.mode != "RGBA" or latent.shape != (1, 64, image.height // 16, image.width // 16):
                    raise ValueError(f"Unexpected Qwen-Image-2.1 image shape at row {index}")
                shared = {"input_latents": latent.detach().cpu().contiguous(), "feature_version": FEATURE_VERSION}
                sample = shared, self._condition(row["prompt"]), {}
                validate_features(sample)
                _save(output / f"{index}.pth", sample)
            if spec.get("encode_empty_prompt"):
                empty = self._prompt({"index": 0, "label": "__empty__", "text": "", "seed": 0})
                _save(Path(spec["cache_root_dir"]) / "empty_prompt_embed.pt", [empty])
        print(f"[precache] Qwen-Image-2.1 peak CUDA reserved: {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB")
