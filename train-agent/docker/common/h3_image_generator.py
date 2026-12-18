"""Shared H3 sampler and per-image file protocol. The caller owns the loaded model."""
from __future__ import annotations

import json
import math
import os
import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from contract_sdk import sha256_file, write_json_atomic


@dataclass
class GenerationContext:
    pipe: Any
    units: list[Any]
    device: Any
    dtype: Any
    settings: dict[str, Any]
    allow_seed_override: bool = False


def sample_image(context: GenerationContext, params: dict, tensors: dict) -> Any:
    """The in-memory path is also used by legacy runs without per-image IDs."""
    import torch
    from diffsynth.pipelines.minimax_h3_image import (
        MINIMAX_H3_IMAGE_MAX_SEQUENCE_LENGTH,
        MINIMAX_H3_IMAGE_MIN_GENERATION_AREA,
        MiniMaxH3ImageUnit_InputImageEmbedder,
        MiniMaxH3ImageUnit_PromptEmbedder,
    )
    from PIL import Image

    pipe = context.pipe
    cfg = params.get("cfg_scale", 1.0)
    steps = params.get("steps", 6)
    width, height = params["width"], params["height"]
    if (type(steps) is not int or not 1 <= steps <= 100
            or type(cfg) not in (int, float) or not math.isfinite(cfg) or not 0 <= cfg <= 20
            or any(type(d) is not int or d <= 0 for d in (width, height))
            or params.get("negative_prompt") or params.get("sampler") or params.get("scheduler")):
        raise ValueError("Unsupported H3 generation parameters")
    with torch.inference_mode():
        pipe.scheduler.set_timesteps(steps, distilled=True)
        positive = {
            "prompt_embeds": tensors["prompt_embeds"].to(device=context.device, dtype=context.dtype),
            "text_token_tags": tensors["text_token_tags"].to(device="cpu", dtype=torch.long),
        }
        negative = {}
        shared = {
            "cfg_scale": cfg, "edit_image": None, "height": height, "width": width,
            "min_generation_area": context.settings.get("min_generation_area", MINIMAX_H3_IMAGE_MIN_GENERATION_AREA),
            "max_sequence_length": MINIMAX_H3_IMAGE_MAX_SEQUENCE_LENGTH,
            "seed": int(params["seed"]), "rand_device": "cpu", "latents": None, "reference_noise": None,
            "tiling": True, "tile_encode_batch_size": 4,
        }
        for unit in context.units:
            if isinstance(unit, (MiniMaxH3ImageUnit_PromptEmbedder, MiniMaxH3ImageUnit_InputImageEmbedder)):
                continue
            shared, positive, negative = pipe.unit_runner(unit, pipe, shared, positive, negative)
        models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
        for step, timestep in enumerate(pipe.scheduler.timesteps):
            noise = pipe.cfg_guided_model_fn(
                pipe.model_fn, cfg, shared, positive, negative, **models, timestep=timestep.to(dtype=torch.float32),
            )
            shared["latents"] = pipe.step(pipe.scheduler, progress_id=step, noise_pred=noise, **shared)
        image = pipe.decode_latents(shared["latents"], tiling=True)
        size = (width, height)
        return image if image.size == size else image.resize(size, Image.LANCZOS)


@dataclass
class GenerationRound:
    directory: Path
    images: list[dict]

    def finish(self) -> None:
        write_json_atomic(self.directory / "round.done.json", {"round_id": self.directory.name})


def _local(path: Path) -> Path:
    if path.resolve() != path.absolute():
        raise ValueError(f"Invalid generation path: {path.name}")
    return path


def load_round(root: Path, round_id: str) -> GenerationRound:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", round_id):
        raise ValueError("Invalid generation round ID")
    directory = _local(root / "rounds" / round_id)
    plan = json.loads(_local(directory / "plan.json").read_text(encoding="utf-8"))
    if plan["round_id"] != round_id or not isinstance(plan["images"], list):
        raise ValueError("Generation plan does not match the round")
    ids = set()
    for item in plan["images"]:
        gid = item["generated_image_id"]
        if (not re.fullmatch(r"gi_[a-f0-9]{32}(?:[a-f0-9]{32})?", gid) or gid in ids
                or not re.fullmatch(r"[a-f0-9]{64}", item["params_sha256"])
                or any(type(item[k]) is not int or item[k] < 0 for k in ("prompt_index", "retry_count"))):
            raise ValueError("Invalid or duplicated generation item")
        ids.add(gid)
    return GenerationRound(directory, plan["images"])


def _read_prompt_cache(directory: Path) -> dict[int, dict]:
    """Read only metadata for v2. Legacy caches are a single list of CPU tensors."""
    from val_cache import load_cached_prompts, verify_manifest

    _local(directory)
    if directory.name.startswith("vc2_"):
        manifest = verify_manifest(directory, check_files=False)
        hashes = {entry["encoding_key"]: entry["file_sha256"] for entry in manifest["embeddings"]}
        return {p["index"]: {**p, "sha256": hashes[p["encoding_key"]]} for p in manifest["prompts"]}
    _local(directory / "embeddings.pt")
    rows = load_cached_prompts(directory)
    result = {row["index"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate legacy prompt cache index")
    return result


def _prompt_tensors(path: Path, ref: dict, prompt: dict, params: dict) -> dict:
    import torch
    from val_cache import digest

    if ref["file"] != "prompt.pth" or prompt["text"] != params["positive_prompt"]:
        raise ValueError("Prompt does not match its cache")
    if str(prompt["seed"]) != params.get("cache_seed", params["seed"]):
        raise ValueError("Validation prompt snapshot mismatch")
    _local(path)
    if "encoding_key" in prompt:
        key, checksum = prompt["encoding_key"], prompt["sha256"]
        if ref["encoding_key"] != key or ref["sha256"] != checksum:
            raise ValueError("Unexpected prompt embedding reference")
    else:
        if ref.get("encoding_key") or ref.get("sha256"):
            raise ValueError("Legacy validation snapshot mismatch")
        key = digest({"index": prompt["index"], "text": prompt["text"]})
        pair = {name: prompt[name] for name in ("prompt_embeds", "text_token_tags")}
        # Never mutate a hard link to a shared embedding. Write a new inode.
        with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
            tmp = Path(scratch) / "prompt.pth"
            torch.save({"encoding_key": key, **pair}, tmp)
            checksum = sha256_file(tmp)
            tmp.replace(path)
    if not path.is_file() or sha256_file(path) != checksum:
        raise ValueError("Prompt embedding SHA-256 mismatch")
    data = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(data, dict) or set(data) != {"encoding_key", "prompt_embeds", "text_token_tags"}:
        raise ValueError("Unexpected prompt tensor payload")
    embeds, tags = data["prompt_embeds"], data["text_token_tags"]
    if (data["encoding_key"] != key or not torch.is_tensor(embeds) or not torch.is_tensor(tags)
            or embeds.ndim not in (2, 3) or not embeds.is_floating_point() or not embeds.numel()
            or tags.ndim not in (1, 2, 3) or not tags.numel() or tags.is_floating_point() or tags.is_complex()):
        raise ValueError("Invalid H3 prompt tensor structure")
    return data


@dataclass
class ImageContext:
    model: GenerationContext
    identity: dict
    prompts: dict[int, dict]


def generate_one(context: ImageContext, input_dir: Path, output_dir: Path) -> dict:
    """Publish a complete image before its receipt. Model/device failures stop the node."""
    import torch
    from val_cache import digest

    identity = context.identity
    if input_dir.name != identity["generated_image_id"] or output_dir.name != input_dir.name:
        raise ValueError("Image directory does not match its ID")
    _local(output_dir).mkdir(parents=True, exist_ok=True)
    receipt = _local(output_dir / "result.json")
    if receipt.exists():
        raise FileExistsError("Generation receipt already published")
    start = time.monotonic()
    try:
        payload = json.loads(_local(input_dir / "params.json").read_text(encoding="utf-8"))
        params = payload["params"]
        if (payload["version"] != 1 or any(payload[k] != v for k, v in identity.items())
                or digest(params) != identity["params_sha256"]):
            raise ValueError("Generation parameters do not match the assigned plan")
        if (not re.fullmatch(r"0|[1-9][0-9]{0,18}", params["seed"]) or int(params["seed"]) >= 2**63):
            raise ValueError("Invalid seed")
        if "cache_seed" in params and not context.model.allow_seed_override:
            raise ValueError("This renderer cannot override the cached seed")
        for key in ("width", "height", "steps", "cfg_scale", "lora_weight"):
            if key in context.model.settings and params.get(key) != context.model.settings[key]:
                raise ValueError(f"Unexpected value for {key} in generation parameters")
        # The receipt retains the dispatch slot. A batch reuses one cached row
        # for all of its candidates, even when this node only got a sparse retry.
        count = context.model.settings.get("images_per_prompt", 1)
        index, ordinal = divmod(identity["prompt_index"], count)
        if count > 1:
            source = params["source"]
            if (source["run_id"] != context.model.settings["job_id"]
                    or source["prompt_index"] != index or source["ordinal"] != ordinal):
                raise ValueError("Candidate does not match the assigned batch position")
        prompt = context.prompts[index]
        tensors = _prompt_tensors(input_dir / "prompt.pth", payload["prompt_cache"], prompt, params)
        image = sample_image(context.model, params, tensors)
        png = output_dir / "image.png"
        with tempfile.TemporaryDirectory(dir=output_dir) as scratch:
            tmp = Path(scratch) / png.name
            image.save(tmp, format="PNG")
            with tmp.open("r+b") as handle:
                os.fsync(handle.fileno())
            tmp.replace(png)
        result = {
            "status": "succeeded", "file_sha256": sha256_file(png), "file_size_bytes": png.stat().st_size,
            "width": image.size[0], "height": image.size[1],
        }
    except (MemoryError, torch.OutOfMemoryError, ImportError):
        raise
    except Exception as exc:  # Isolate per-image input and inference failures.
        if isinstance(exc, RuntimeError) and any(k in str(exc).lower() for k in ("cuda", "nccl", "out of memory")):
            raise
        result = {"status": "failed", "error_detail": f"{type(exc).__name__}: {exc}"[:1000]}
    result.update(identity, elapsed_ms=round((time.monotonic() - start) * 1000))
    write_json_atomic(receipt, result)
    return result


def generate_round(context: GenerationContext, plan: GenerationRound, cache_dir: Path) -> None:
    """Only consume this node's assignments. Empty shards must never expand to all prompts."""
    if not plan.images:
        return
    prompts = _read_prompt_cache(cache_dir)
    for item in plan.images:
        gid = item["generated_image_id"]
        identity = {k: item[k] for k in ("generated_image_id", "retry_count", "prompt_index", "params_sha256")}
        identity["round_id"] = plan.directory.name
        generate_one(ImageContext(context, identity, prompts),
                     plan.directory / "input" / gid, plan.directory / "output" / gid)
