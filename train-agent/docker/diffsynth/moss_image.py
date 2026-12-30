"""MOSS-Image-Base offline, text-only prompt and Flux2 VAE feature encoding."""
from __future__ import annotations

import csv
import os
from pathlib import Path

from contract_sdk import resolve_weight_paths
from model_adapter import CacheAdapter

FEATURE_VERSION = "moss_image_sft_v1"
PROMPT_VERSION = "moss_image_prompt_v1"
PROMPT_FIELDS = ("prompt_embeds", "prompt_embeds_mask")
MAX_SEQUENCE_LENGTH = 4096


def validate_prompt(item: dict) -> None:
    import torch

    if not isinstance(item, dict) or not all(k in item for k in PROMPT_FIELDS):
        raise ValueError("Missing MOSS prompt tensors")
    embeds, mask = (item[k] for k in PROMPT_FIELDS)
    if (not torch.is_tensor(embeds) or embeds.ndim != 3 or embeds.shape[0] != 1 or embeds.shape[2] != 4096
            or not 1 <= embeds.shape[1] <= MAX_SEQUENCE_LENGTH or embeds.dtype != torch.bfloat16
            or not torch.isfinite(embeds).all()):
        raise ValueError("Invalid MOSS prompt embeddings")
    if (not torch.is_tensor(mask) or mask.dtype != torch.bool or mask.shape != embeds.shape[:2]
            or not mask.any()):
        raise ValueError("Invalid MOSS prompt mask")


def validate_features(sample) -> None:
    import torch

    if not isinstance(sample, tuple) or len(sample) != 3:
        raise ValueError("Invalid MOSS cached feature layout")
    shared, condition, negative = sample
    if (not isinstance(shared, dict) or set(shared) != {"input_latents", "feature_version"}
            or shared["feature_version"] != FEATURE_VERSION or negative != {}):
        raise ValueError("Invalid MOSS feature version or fields")
    latent = shared["input_latents"]
    if (not torch.is_tensor(latent) or latent.ndim != 4 or latent.shape[:2] != (1, 128)
            or min(latent.shape[-2:]) < 1 or latent.dtype != torch.bfloat16 or not torch.isfinite(latent).all()):
        raise ValueError("Invalid MOSS image latents")
    validate_prompt(condition)
    if set(condition) != set(PROMPT_FIELDS):
        raise ValueError("Unexpected MOSS prompt fields")


def load_components(root: Path, components: dict, *names: str, device="cuda"):
    """Never invoke the upstream default tokenizer download, even for DiT-only training."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import torch
    from diffsynth.pipelines.moss_image import ModelConfig, MOSSImagePipeline

    tokenizer = None
    if "text_encoder" in names:
        folder = root / components.get("tokenizer_subpath", "tokenizer")
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing local MOSS tokenizer at {folder}")
        tokenizer = ModelConfig(path=str(folder))
    configs = [ModelConfig(path=resolve_weight_paths(root / components[name + "_subpath"])) for name in names]
    pipe = MOSSImagePipeline.from_pretrained(
        torch_dtype=torch.bfloat16, device=device, model_configs=configs, tokenizer_config=tokenizer,
    )
    if any(getattr(pipe, name) is None for name in names) or (tokenizer is not None and pipe.tokenizer is None):
        raise ValueError(f"Could not load MOSS components: {names}")
    if "dit" in names and (len(pipe.dit.layers) != 42 or pipe.dit.latent_channels != 128):
        raise ValueError("Expected the 42-layer MOSS-Image-Base DiT")
    return pipe


def _image_reader(base: Path, res: dict):
    from diffsynth.core import UnifiedDataset

    if res["align_multiple"] != 16:
        raise ValueError("MOSS requires 16-pixel alignment")
    if res["mode"] == "max_pixels":
        size = {"max_pixels": int(res["max_pixels"]), "min_pixels": 65536}
    elif res["mode"] == "fixed" and all(res[k] > 0 and res[k] % 16 == 0 for k in ("height", "width")):
        size = {"height": res["height"], "width": res["width"]}
    else:
        raise ValueError("Invalid MOSS resolution profile")
    return UnifiedDataset.default_image_operator(
        base_path=str(base), height_division_factor=16, width_division_factor=16, convert_RGB=True, **size,
    )


def _save(path: Path, data) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


class MossImageCache(CacheAdapter):
    format_version = "diffsynth_moss_image_v1"

    def __init__(self, spec):
        super().__init__(spec)
        if spec.get("text_encoder_precision", "bf16") != "bf16":
            raise ValueError("MOSS prompt encoding requires BF16")
        if spec.get("feature_version", FEATURE_VERSION) != FEATURE_VERSION:
            raise ValueError("Unsupported MOSS feature version")
        cfg = spec.get("encoder_config") or {}
        if cfg.get("encoding_version", PROMPT_VERSION) != PROMPT_VERSION or "image_conditioning" in cfg:
            raise ValueError("Unsupported MOSS prompt encoding")

    def _load(self, root: Path, *, with_vae: bool):
        from diffsynth.pipelines.moss_image import MOSSImageUnit_PromptEmbedder

        names = ("text_encoder", "vae") if with_vae else ("text_encoder",)
        self.pipe = load_components(root, self.spec["components"], *names)
        self.pipe.text_encoder.eval()
        if with_vae:
            self.pipe.vae.eval()
            self.pipe.scheduler.set_timesteps(1000, training=True)
        self.embedder = MOSSImageUnit_PromptEmbedder()

    def _condition(self, text: str) -> dict:
        # Use the exact same chat template, tokenizer and mask for SFT, DPO and CFG.
        result = self.embedder.process(self.pipe, prompt=text, max_sequence_length=MAX_SEQUENCE_LENGTH)
        return {name: result[name].detach().cpu().contiguous() for name in PROMPT_FIELDS}

    def _prompt(self, item: dict) -> dict:
        condition = self._condition(item["text"])
        validate_prompt(condition)
        return {"index": int(item["index"]), "text": item["text"], "label": item.get("label", ""),
                "seed": int(item.get("seed", 42)), **condition}

    def encode_prompts(self) -> list[dict]:
        import torch

        self._load(Path("/workspace/models") / self.spec["model_id"] / "files", with_vae=False)
        with torch.inference_mode():
            return [self._prompt(item) for item in self.spec["prompts"]]

    def encode_features(self, root: Path) -> None:
        import torch
        from diffsynth.pipelines.moss_image import MOSSImageUnit_InputImageEmbedder

        spec = self.spec
        if spec.get("feature_version") != FEATURE_VERSION:
            raise ValueError("MOSS training requires a versioned feature cache")
        reader = _image_reader(Path(spec["dataset_base_path"]), spec["resolution_profile"])
        self._load(root, with_vae=True)
        encoder = MOSSImageUnit_InputImageEmbedder()
        output = Path(spec["output_shard_dir"]) / "0"
        with torch.inference_mode(), Path(spec["dataset_metadata_path"]).open(encoding="utf-8", newline="") as stream:
            for index, row in enumerate(csv.DictReader(stream)):
                image = reader(row["image"])
                latent = encoder.process(self.pipe, input_image=image, noise=None)["input_latents"]
                if image.mode != "RGB" or latent.shape != (1, 128, image.height // 16, image.width // 16):
                    raise ValueError(f"Unexpected MOSS image shape at row {index}")
                sample = ({"input_latents": latent.detach().cpu().contiguous(), "feature_version": FEATURE_VERSION},
                          self._condition(row["prompt"]), {})
                validate_features(sample)
                _save(output / f"{index}.pth", sample)
            if spec.get("encode_empty_prompt"):
                empty = self._prompt({"index": 0, "text": "", "label": "__empty__", "seed": 0})
                _save(Path(spec["cache_root_dir"]) / "empty_prompt_embed.pt", [empty])
