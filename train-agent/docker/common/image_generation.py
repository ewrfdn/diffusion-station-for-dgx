"""Per-image generation protocol shared by training and staged evaluation."""
from __future__ import annotations

import json
import os
import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from contract_sdk import sha256_file, write_json_atomic


@dataclass
class GenerationContext:
    """A loaded model and its model-specific sampling and condition checks."""

    model_profile_id: ClassVar[str]
    pipe: Any
    units: list[Any]
    device: Any
    dtype: Any
    settings: dict[str, Any]
    allow_seed_override: bool = False

    def validate_prompt(self, data: dict) -> None:
        raise NotImplementedError

    def sample_image(self, params: dict, tensors: dict) -> Any:
        raise NotImplementedError


def sample_image(context: GenerationContext, params: dict, tensors: dict) -> Any:
    return context.sample_image(params, tensors)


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


def _read_prompt_cache(directory: Path, profile_id: str) -> dict[int, dict]:
    """Read only metadata for v2. Legacy caches are a single list of CPU tensors."""
    from val_cache import load_cached_prompts, prompt_fields, verify_manifest

    _local(directory)
    if directory.name.startswith("vc2_"):
        manifest = verify_manifest(directory, check_files=False)
        prompt_fields(profile_id, manifest["encoder_config"])
        hashes = {entry["encoding_key"]: entry["file_sha256"] for entry in manifest["embeddings"]}
        visual = {}
        if "image_conditioning" in manifest["encoder_config"]:
            visual = {"image_directory": directory, "encoder": manifest["encoder_config"]}
        return {p["index"]: {**p, **visual, "sha256": hashes[p["encoding_key"]]} for p in manifest["prompts"]}
    _local(directory / "embeddings.pt")
    rows = load_cached_prompts(directory, profile_id)
    result = {row["index"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate legacy prompt cache index")
    return result


def _prompt_tensors(context: GenerationContext, path: Path, ref: dict, prompt: dict, params: dict) -> dict:
    import torch
    from val_cache import digest, prompt_fields

    fields = prompt_fields(context.model_profile_id, prompt.get("encoder"))
    if (prompt.get("mode") != params.get("mode") or prompt.get("image_sha256s") != params.get("image_sha256s")
            or params.get("image_conditioning_version") != (1 if prompt.get("mode") else None)):
        raise ValueError("Validation image inputs changed after dispatch")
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
        pair = {name: prompt[name] for name in fields}
        # Never mutate a hard link to a shared embedding. Write a new inode.
        with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
            tmp = Path(scratch) / "prompt.pth"
            torch.save({"encoding_key": key, **pair}, tmp)
            checksum = sha256_file(tmp)
            tmp.replace(path)
    if not path.is_file() or sha256_file(path) != checksum:
        raise ValueError("Prompt embedding SHA-256 mismatch")
    data = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(data, dict) or set(data) != {"encoding_key", *fields} or data["encoding_key"] != key:
        raise ValueError("Unexpected prompt tensor payload")
    if prompt.get("mode"):
        from val_cache import check_sampling, read_images

        check_sampling(prompt["encoder"]["image_conditioning"], params["width"], params["height"],
                       params["cfg_scale"], params.get("negative_prompt"))
        data["edit_image"] = read_images(prompt["image_directory"], prompt)
    context.validate_prompt(data)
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
        if (params.get("negative_prompt") or "") != (context.model.settings.get("negative_prompt") or ""):
            raise ValueError("Negative prompt differs from the frozen generation settings")
        # The receipt retains the dispatch slot. A batch reuses one cached row
        # for all of its candidates, even when this node only got a sparse retry.
        index = identity["prompt_index"]
        if "images_per_prompt" in context.model.settings:
            index, ordinal = divmod(index, context.model.settings["images_per_prompt"])
            source = params["source"]
            if (source["run_id"] != context.model.settings["job_id"]
                    or type(source["prompt_index"]) is not int or source["prompt_index"] != index
                    or type(source["ordinal"]) is not int or source["ordinal"] != ordinal):
                raise ValueError("Candidate does not match the assigned batch position")
        settings = context.model.settings
        size = settings.get("prompt_sizes", {}).get(str(index))
        if size:
            settings = {**settings, "width": size[0], "height": size[1]}
        for key in ("width", "height", "steps", "cfg_scale", "lora_weight"):
            if key in settings and params.get(key) != settings[key]:
                raise ValueError(f"Unexpected value for {key} in generation parameters")
        prompt = context.prompts[index]
        tensors = _prompt_tensors(context.model, input_dir / "prompt.pth", payload["prompt_cache"], prompt, params)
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
    prompts = _read_prompt_cache(cache_dir, context.model_profile_id)
    for item in plan.images:
        gid = item["generated_image_id"]
        identity = {k: item[k] for k in ("generated_image_id", "retry_count", "prompt_index", "params_sha256")}
        identity["round_id"] = plan.directory.name
        generate_one(ImageContext(context, identity, prompts),
                     plan.directory / "input" / gid, plan.directory / "output" / gid)
