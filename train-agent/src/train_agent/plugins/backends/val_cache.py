"""Shared validation-cache contract. Also staged as a standalone script in pinned v1 images."""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

HEX = re.compile("[0-9a-f]{64}")
MANIFEST_ID = re.compile("vc2_[0-9a-f]{24}")

# This module must also run in older images containing only the v1 encoder.
# Only explicitly registered model fields may cross the shared embedding boundary.
LEGACY_PROFILE = "minimax_h3_image"
PROMPT_FORMATS = {
    LEGACY_PROFILE: ("minimax_h3_prompt_v2", ("prompt_embeds", "text_token_tags")),
    "moss_image_base": ("moss_image_prompt_v1", ("prompt_embeds", "prompt_embeds_mask")),
    "qwen_image_21": ("qwen_image_21_prompt_v1", ("prompt_embeds", "prompt_embeds_mask", "edit_image_pad_mask")),
}


def prompt_fields(profile_id: str, encoder: dict | None = None) -> tuple[str, ...]:
    if profile_id not in PROMPT_FORMATS:
        raise ValueError(f"No validation prompt format for {profile_id}")
    version, fields = PROMPT_FORMATS[profile_id]
    # Early H3 manifests may have neither field. Never infer a newer model this way.
    if encoder is not None and (
        encoder.get("model_profile_id", LEGACY_PROFILE) != profile_id
        or encoder.get("encoding_version", version if profile_id == LEGACY_PROFILE else None) != version
    ):
        raise ValueError(f"Validation prompt encoding does not match {profile_id}")
    if encoder is not None and "image_conditioning" in encoder:
        if profile_id == "moss_image_base":
            raise ValueError("MOSS-Image-Base only supports text prompts")
        config = encoder["image_conditioning"]
        if (not isinstance(config, dict) or set(config) != {"version", "width", "height", "negative_prompt"}
                or config["version"] != 1 or encoder.get("text_encoder_precision") != "bf16"
                or any(type(config[k]) is not int or not 256 <= config[k] <= 4096 or config[k] % 32
                       for k in ("width", "height"))):
            raise ValueError("Unsupported image prompt conditioning configuration")
        negative = config["negative_prompt"]
        if negative is not None:
            if profile_id != "qwen_image_21" or not isinstance(negative, str) or len(negative) > 4000:
                raise ValueError("Invalid image prompt negative condition")
            return (*fields, "negative_condition")
    return fields


def check_sampling(config: dict, width: int, height: int, scale: float, negative: str | None) -> None:
    if config != {"version": 1, "width": width, "height": height,
                  "negative_prompt": (negative or "") if scale > 1 else None}:
        raise ValueError("Image validation dimensions or negative condition changed")


def image_fields(prompt: dict) -> dict:
    if "image_sha256s" not in prompt and "mode" not in prompt:
        return {}
    images = prompt.get("image_sha256s")
    mode = prompt.get("mode")
    if (mode not in ("edit", "reference") or not isinstance(images, list) or not 1 <= len(images) <= 256
            or (mode == "edit" and len(images) != 1)
            or any(not isinstance(d, str) or not HEX.fullmatch(d) for d in images)):
        raise ValueError("Invalid ordered image validation inputs")
    return {"mode": mode, "image_sha256s": images}


def input_digests(manifest: dict) -> set[str]:
    return {d for p in manifest["prompts"] for d in image_fields(p).get("image_sha256s", [])}


def input_file(directory: Path, digest: str) -> Path:
    path = directory / "inputs" / digest
    if (not HEX.fullmatch(digest) or path.is_symlink() or path.parent.is_symlink() or path.resolve() != path
            or not path.is_file() or not 0 < path.stat().st_size <= 64 * 1024**2):
        raise ValueError("Invalid or missing validation image")
    return path


def read_images(directory: Path, prompt: dict):
    from io import BytesIO

    from PIL import Image, ImageOps

    images = []
    for sha in image_fields(prompt)["image_sha256s"]:
        data = input_file(directory, sha).read_bytes()
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError("Validation image digest mismatch")
        with Image.open(BytesIO(data), formats=("PNG", "JPEG", "WEBP")) as image:
            if image.width * image.height > 40_000_000 or getattr(image, "is_animated", False):
                raise ValueError("Invalid validation image dimensions or animation")
            images.append(ImageOps.exif_transpose(image))
    return images


def digest(value: Any) -> str:
    canonical = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def manifest_key(set_id: str, model_id: str, prompts: list[dict], encoder: dict) -> str:
    """Check every input before using a supplied hash as either an identity or a path."""
    items = []
    for p in prompts:
        extra = image_fields(p)
        if bool(extra) != ("image_conditioning" in encoder):
            raise ValueError("Image inputs and encoder configuration disagree")
        if extra:
            prompt_fields(encoder["model_profile_id"], encoder)
        kind = "val_image_embedding_v1" if extra else "val_embedding_v2"
        key = digest({"kind": kind, "text": p["text"], "encoder": encoder, **extra})
        if key != p["encoding_key"]:
            raise ValueError(f"Validation prompt {p['index']} disagrees with its encoding key")
        if p["index"] < 0 or (items and p["index"] <= items[-1]["index"]):
            raise ValueError("Validation prompt indices must be unique and increasing")
        items.append({k: p[k] for k in ("index", "label", "seed", "encoding_key")})
    if not items:
        raise ValueError("Empty validation prompt manifest")
    return "vpm2_" + digest({"set_id": set_id, "model_id": model_id, "items": items})


def entry_dir(root: Path, key: str) -> Path:
    if not HEX.fullmatch(key):
        raise ValueError("Invalid embedding key")
    path = root.resolve()
    for component in ("_entries", key[:2], key):
        path /= component
        if path.is_symlink():
            raise ValueError(f"Unexpected symlink in shared embedding path: {path}")
    return path


def file_digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify_entry(root: Path, entry: dict) -> Path:
    sha = entry["file_sha256"]
    if not HEX.fullmatch(sha) or entry["file_bytes"] <= 0:
        raise ValueError("Invalid embedding metadata")
    directory = entry_dir(root, entry["encoding_key"])
    marker = directory / ".verified"
    if (marker.is_symlink() or not marker.is_file()
            or json.loads(marker.read_text(encoding="utf-8")) != entry):
        raise ValueError("Missing or mismatched embedding receipt")
    path = directory / (sha + ".pt")
    if (path.is_symlink() or not path.is_file() or path.stat().st_size != entry["file_bytes"]
            or file_digest(path) != sha):
        raise ValueError(f"Missing or corrupt validation embedding: {path.name}")
    return path


def verify_manifest(val_dir: Path, *, check_files: bool = True) -> dict:
    if val_dir.is_symlink() or not MANIFEST_ID.fullmatch(val_dir.name):
        raise ValueError("Invalid v2 validation cache directory")
    if (val_dir / "manifest.json").is_symlink() or (val_dir / ".verified").is_symlink():
        raise ValueError("Linked validation manifest or marker")
    payload = (val_dir / "manifest.json").read_bytes()
    if (val_dir / ".verified").read_text().strip() != hashlib.sha256(payload).hexdigest():
        raise ValueError("Validation manifest checksum mismatch")
    manifest = json.loads(payload)
    key = manifest_key(manifest["val_prompt_set_id"], manifest["model_id"],
                       manifest["prompts"], manifest["encoder_config"])
    if (manifest["version"] != 2 or manifest["feature_cache_id"] != val_dir.name
            or manifest["cache_key"] != key or val_dir.name != "vc2_" + key[5:29]):
        raise ValueError("Validation manifest identity mismatch")
    expected = {p["encoding_key"] for p in manifest["prompts"]}
    entries = manifest["embeddings"]
    if len(expected) != len(entries) or expected != {e["encoding_key"] for e in entries}:
        raise ValueError("Inconsistent validation manifest entries")
    if check_files:
        for sha in input_digests(manifest):
            if file_digest(input_file(val_dir, sha)) != sha:
                raise ValueError("Validation input digest mismatch")
        for entry in entries:
            verify_entry(val_dir.parent, entry)
    return manifest


def load_cached_prompts(val_dir: Path, profile_id: str = LEGACY_PROFILE) -> list[dict]:
    """Use this manifest's seed/index/label even when many rows share a tensor."""
    import torch

    if not val_dir.name.startswith("vc2_"):
        if profile_id != LEGACY_PROFILE:
            raise ValueError("Legacy validation cache is incompatible with this model")
        return torch.load(val_dir / "embeddings.pt", map_location="cpu", weights_only=True)
    manifest = verify_manifest(val_dir, check_files=False)
    if "image_conditioning" in manifest["encoder_config"]:
        raise ValueError("Image validation requires an assigned image generation round")
    fields = prompt_fields(profile_id, manifest["encoder_config"])
    tensors = {}
    for entry in manifest["embeddings"]:
        path = verify_entry(val_dir.parent, entry)
        pair = torch.load(path, map_location="cpu", weights_only=True)
        key = entry["encoding_key"]
        if not isinstance(pair, dict) or set(pair) != {"encoding_key", *fields} or pair["encoding_key"] != key:
            raise ValueError("Wrong validation embedding")
        tensors[key] = {k: pair[k] for k in fields}
        if profile_id == "qwen_image_21":
            from qwen_image_21 import validate_prompt

            validate_prompt(tensors[key])
        elif profile_id == "moss_image_base":
            from moss_image import validate_prompt

            validate_prompt(tensors[key])
    return [{**p, **tensors[p["encoding_key"]]} for p in manifest["prompts"]]


def encode_missing(spec: dict) -> None:
    """Only invoked for the unique misses. Reuse the image's pinned encoder."""
    import torch

    fields = prompt_fields(spec["model_profile_id"], spec.get("encoder_config"))
    root = Path(spec["val_cache_dir"]).parent
    if "image_conditioning" in spec["encoder_config"]:
        from image_prompt_encoder import encode_images

        encoded = encode_images(spec, read_images)
    else:
        from val_precache import _encode_prompts_with_diffsynth

        encoded = _encode_prompts_with_diffsynth(spec)
    for prompt, item in zip(spec["prompts"], encoded, strict=True):
        if item["text"] != prompt["text"] or item["index"] != prompt["index"]:
            raise ValueError("Validation encoder changed prompt order")
        key = prompt["encoding_key"]
        # Precreated on the host so future GC can unlink even root-written files.
        directory = entry_dir(root, key)
        with tempfile.TemporaryDirectory(dir=directory) as scratch:
            path = Path(scratch) / "entry.pt"
            with path.open("wb") as out:
                torch.save({"encoding_key": key, **{field: item[field] for field in fields}}, out)
                out.flush()
                os.fsync(out.fileno())
            sha = file_digest(path)
            receipt = {"encoding_key": key, "file_sha256": sha, "file_bytes": path.stat().st_size}
            path.chmod(0o644)
            path.replace(directory / (sha + ".pt"))
            marker = Path(scratch) / "receipt"
            marker.write_text(json.dumps(receipt), encoding="utf-8")
            marker.chmod(0o644)
            marker.replace(directory / ".verified")


def prepare_training(spec: dict, spec_path: Path) -> Path:
    """Give the pinned rank-zero trainer its v1 input, private to this container.

    No shared embeddings.pt is produced or mutated. The container's /tmp vanishes
    after training. The original job spec remains available for resume.
    """
    import torch

    validation = spec["validation"]
    rows = load_cached_prompts(Path(validation["val_cache_dir"]), spec["model_profile_id"])
    scratch = Path(tempfile.mkdtemp(prefix="val-prompts-", dir="/tmp"))
    torch.save(rows, scratch / "embeddings.pt")
    validation["val_cache_dir"] = str(scratch)
    # Keep the spec in /workspace/output: the v1 entrypoint derives output_dir from its parent.
    prepared = spec_path.with_name("prepared_val_rank0.json")
    prepared.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
    return prepared


if __name__ == "__main__":
    # Staged scripts execute from /workspace/output, outside the pinned runner.
    sys.path.insert(0, "/opt/h3_runner")
    path = Path(sys.argv[1])
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if cfg["task_type"] == "precache_val":
        encode_missing(cfg)
    elif cfg["task_type"] == "train_dit":
        prepared_path = prepare_training(cfg, path)
        os.execv(sys.executable, [sys.executable, "/opt/h3_runner/entrypoint.py", "--run_spec", str(prepared_path)])
    else:
        raise ValueError("Unsupported validation cache operation")
