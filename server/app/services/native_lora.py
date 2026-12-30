"""Validate Qwen and MOSS LoRA checkpoints without importing torch."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

from ..utils.errors import ServiceError
from ..utils.hashing import file_hash
from . import moss_image_base
from .image_profiles import MOSS_PROFILE, QWEN_PROFILE
from .lora_checkpoints import checkpoint_file

QWEN_FORMAT = "diffsynth_qwen_image_21_v1"
FORMATS = {QWEN_PROFILE: QWEN_FORMAT, MOSS_PROFILE: moss_image_base.CHECKPOINT_FORMAT}
QWEN_TARGETS = {"attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "img_mlp.proj", "img_mlp.out", "img_mlp.gate_layer"}


def _unique(items):
    data = dict(items)
    if len(data) != len(items):
        raise ValueError("Duplicate safetensors header key")
    return data


def _layout(rank: int, targets: set[str], published: bool, profile_id: str) -> dict:
    expected = {}
    moss = profile_id == MOSS_PROFILE
    for layer in range(42 if moss else 32):
        for name in targets:
            if moss:
                inputs = 8192 if name == "proj.ffn_down" else 3072
                outputs = 16384 if name == "proj.ffn_up_gate" else 3072
                prefix = f"layers.{layer}.{name}"
            else:
                inputs = 12288 if name == "img_mlp.out" else 4096
                outputs = 12288 if name in {"img_mlp.proj", "img_mlp.gate_layer"} else 4096
                prefix = f"transformer_blocks.{layer}.{name}"
            if published:
                expected[f"transformer.{prefix}.lora_down.weight"] = [rank, inputs]
                expected[f"transformer.{prefix}.lora_up.weight"] = [outputs, rank]
                expected[f"transformer.{prefix}.alpha"] = []
            else:
                expected[f"{prefix}.lora_A.default.weight"] = [rank, inputs]
                expected[f"{prefix}.lora_B.default.weight"] = [outputs, rank]
    return expected


def validate(path: Path, rank: int, alpha: float, *, published=False, expected=None, profile_id=QWEN_PROFILE) -> dict:
    """Read every header entry and scalar. P3 did not write optional source fields."""
    try:
        with path.open("rb") as stream:
            length = int.from_bytes(stream.read(8), "little")
            if not 0 < length <= 8 * 1024 * 1024:
                raise ValueError
            header = json.loads(stream.read(length), object_pairs_hook=_unique)
            meta = header.pop("__metadata__")
            moss = profile_id == MOSS_PROFILE
            if moss and (published or "target_modules" not in meta or meta.get("tensor_dtype") != "bf16"):
                raise ValueError
            if (meta["format_version"] != FORMATS[profile_id] or meta["model_profile_id"] != profile_id
                    or not meta["model_revision_sha256"] or (meta.get("comfyui_converted") == "true") != published
                    or meta.get("tensor_dtype", "bf16") != "bf16"
                    or not math.isfinite(alpha) or alpha <= 0 or not 4 <= rank <= 256
                    or int(meta["lora_rank"]) != rank or float(meta["lora_alpha"]) != alpha):
                raise ValueError
            prefix = "transformer." if published else ""
            block = "layers" if moss else "transformer_blocks"
            allowed = moss_image_base.TARGETS if moss else QWEN_TARGETS
            targets = {t for t in allowed if any(k.startswith(f"{prefix}{block}.0.{t}.") for k in header)}
            if not targets:
                raise ValueError
            if "target_modules" in meta:
                declared = json.loads(meta["target_modules"])
                if not isinstance(declared, list) or set(declared) != targets or len(declared) != len(targets):
                    raise ValueError
            if expected:
                if targets != set(expected["target_modules"]):
                    raise ValueError
                for field, value in expected.items():
                    if field == "target_modules":
                        continue
                    # A checkpoint cannot contain its own digest or the database-assigned ID.
                    required = published or (moss and field in {"source_job_id", "source_step", "model_revision_sha256"})
                    if (required or field in meta) and meta.get(field) != value:
                        raise ValueError
            layout = _layout(rank, targets, published, profile_id)
            if header.keys() != layout.keys():
                raise ValueError
            end = 0
            for key, info in sorted(header.items(), key=lambda pair: pair[1]["data_offsets"]):
                shape = layout[key]
                start, stop = info["data_offsets"]
                if (info["shape"] != shape or info["dtype"] != ("BF16" if shape else "F32")
                        or start != end or stop != start + (2 * math.prod(shape) if shape else 4)):
                    raise ValueError
                if not shape:
                    stream.seek(8 + length + start)
                    if stream.read(4) != struct.pack("<f", alpha):
                        raise ValueError
                end = stop
            if end + length + 8 != path.stat().st_size:
                raise ValueError
            return {**meta, "target_modules": json.dumps(sorted(targets)), "tensor_dtype": "bf16"}
    except (OSError, ValueError, TypeError, AttributeError, KeyError, OverflowError) as exc:
        raise ServiceError(409, f"{profile_id} 权重的格式、来源、模型版本、Rank、Alpha 或目标层不匹配") from exc


def provenance(job, checkpoint) -> dict:
    spec = job["spec"]
    if (job["model_profile_id"] not in FORMATS or spec.get("checkpoint_format") != FORMATS[job["model_profile_id"]]
            or not spec.get("model_revision_sha256")):
        raise ServiceError(409, "缺少原生权重格式或模型版本")
    return {
        "source_job_id": job["id"], "source_step": str(checkpoint["step"]),
        "source_checkpoint_id": checkpoint["id"], "source_sha256": checkpoint["sha256"],
        "model_revision_sha256": spec["model_revision_sha256"], "target_modules": spec["lora"]["target_modules"],
    }


def check_checkpoint(work_root: Path, checkpoint, source, revision, checkpoint_format, lora) -> None:
    """Bind a native file to the stored job for evaluation, publishing and initialization."""
    path = checkpoint_file(work_root, checkpoint)
    old = source["spec"]
    try:
        rank, alpha, targets = lora["rank"], lora["alpha"], set(lora["target_modules"])
        if (old["checkpoint_format"] != checkpoint_format or old["model_revision_sha256"] != revision
                or old["lora"]["rank"] != rank or old["lora"]["alpha"] != alpha
                or set(old["lora"]["target_modules"]) != targets
                or not path.is_file() or checkpoint["file_size_bytes"] != path.stat().st_size
                or not checkpoint["sha256"] or file_hash(path) != checkpoint["sha256"]):
            raise ValueError
        validate(path, rank, alpha, expected=provenance(source, checkpoint), profile_id=source["model_profile_id"])
    except (OSError, ValueError, TypeError, AttributeError, KeyError, OverflowError) as exc:
        raise ServiceError(409, "原生权重的摘要、模型版本、Rank、Alpha 或目标层不匹配") from exc
