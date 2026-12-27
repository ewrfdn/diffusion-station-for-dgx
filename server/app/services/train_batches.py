"""Verify every requested host for versioned Qwen training and H3 B=2."""

from __future__ import annotations

import json
import re
from pathlib import Path

from ..schemas.training import SFT_BATCH_SIZES, TrainBatchQuery, TrainBatchSizes
from ..schemas.training_profiles import TrainingProfile
from ..utils.errors import ServiceError
from ..utils.paths import is_link
from .feature_caches import h3_cache_resolution
from .qwen_image_21 import PROFILE_ID as QWEN_PROFILE
from .qwen_image_21 import encoder_digest
from .train_agent_client import TrainAgentClient
from .training_profiles import LEGACY

SINGLE_ONLY = "当前模型、后端或镜像仅支持每机 1 张。"
UNAVAILABLE = "训练端版本过旧或暂时不可用，仅支持每机 1 张。"
DIGEST_MISMATCH = "训练节点的镜像摘要与登记值不一致，仅支持每机 1 张。"
H3_TWO_IMAGE_MAX_PIXELS = 1920 * 1080


def _single(digest: str, reason: str) -> TrainBatchSizes:
    return TrainBatchSizes(micro_batch_sizes=[1], image_digest=digest, reason=reason)


def _probe(
    agent: TrainAgentClient,
    backend_id: str,
    model_profile_id: str,
    target_nodes: list[str],
    image_ref: str,
    digest: str,
) -> TrainBatchSizes:
    qwen = model_profile_id == QWEN_PROFILE
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        return _single(digest, "需要登记完整的 SHA-256 镜像摘要。")
    try:
        reply = agent.get_batch_sizes(
            {
                "backend_id": backend_id,
                "model_profile_id": model_profile_id,
                "target_nodes": target_nodes,
                "image_ref": image_ref,
                "expected_digest": digest,
            }
        )
        # An unsuccessful Qwen probe may omit the image digest entirely.
        if qwen and isinstance(reply, dict) and isinstance(reply.get("reason"), str) and reply["reason"]:
            return _single(digest, reply["reason"])
        result = TrainBatchSizes.model_validate(reply)
    except (ServiceError, ValueError):
        if qwen:
            return _single(digest, "无法核验 Qwen 训练镜像，请检查 Agent 版本和节点连接。")
        # Older agents have no probe endpoint. An unknown response cannot enable B=2.
        return _single(digest, UNAVAILABLE)
    if qwen:
        # A legacy Qwen image can still train one sample at a time. Never infer
        # multi-image support from the plugin alone or from an H3 probe.
        if (result.image_digest != digest or tuple(result.micro_batch_sizes) not in ((1,), SFT_BATCH_SIZES)
                or result.reason is not None
                or not result.encoder_image_digest):
            return _single(digest, result.reason or "节点镜像摘要不一致，或所选镜像不支持 Qwen 训练。")
        result.encoder_image_digest = encoder_digest(digest, result.encoder_image_digest)
        return result
    if not result.image_digest:
        return _single(digest, UNAVAILABLE)
    if result.image_digest != digest:
        return _single(digest, DIGEST_MISMATCH)
    if result.micro_batch_sizes != [1, 2]:
        return _single(digest, SINGLE_ONLY)
    return result


def new_job_batch_sizes(
    training, agent: TrainAgentClient, request: TrainBatchQuery, cache: dict, model: dict,
    profile: TrainingProfile, image: dict,
) -> TrainBatchSizes:
    """Apply the same cache limits to the form and to direct job submissions."""
    if profile.id != QWEN_PROFILE and 2 not in profile.capabilities.micro_batch_sizes:
        return _single(image["image_digest"], SINGLE_ONLY)
    if profile.id == LEGACY.id:
        resolution = h3_cache_resolution(training, cache, model, profile)
        if resolution is None:
            return _single(image["image_digest"], "无法核对 H3 训练缓存的分辨率，仅支持每机 1 张。")
        if resolution.get("mode") == "max_pixels" and (resolution.get("max_pixels") or 0) > H3_TWO_IMAGE_MAX_PIXELS:
            return _single(image["image_digest"], "H3 训练缓存的像素上限超过 1080p，仅支持每机 1 张。")
    return batch_sizes(agent, request, cache, profile, image)


def batch_sizes(
    agent: TrainAgentClient, request: TrainBatchQuery, cache: dict, profile: TrainingProfile, image: dict,
    *, resume: bool = False,
) -> TrainBatchSizes:
    qwen = profile.id == QWEN_PROFILE
    if (
        request.model_precision != "bf16"
        or (image["status"] != "active" and not (resume and image["status"] == "deprecated"))
        or image["backend_id"] != request.backend_id
        or cache["backend_id"] != request.backend_id
        or cache["cache_schema_version"] != image["cache_schema_version"]
    ):
        return _single(image["image_digest"], "Qwen 训练需要 BF16 和兼容的缓存、镜像。" if qwen else SINGLE_ONLY)
    if qwen:
        if cache["item_count"] < len(request.target_nodes):
            return _single(image["image_digest"], "Qwen 训练每个节点至少需要 1 张图，请减少节点。")
        sizes = _probe(agent, request.backend_id, QWEN_PROFILE, request.target_nodes,
                       image["image_ref"], image["image_digest"])
        # One full distributed forward is required. Short epochs may reduce the
        # accumulation window, but must never silently shrink the per-node batch.
        sizes.micro_batch_sizes = [
            size for size in sizes.micro_batch_sizes
            if size in profile.capabilities.micro_batch_sizes and size * len(request.target_nodes) <= cache["item_count"]
        ]
        sizes.cache_schema_version = image["cache_schema_version"]
        return sizes
    # Zero is also the default for legacy caches with no recorded count.
    if 0 < cache["item_count"] < 2 * len(request.target_nodes):
        return _single(image["image_digest"], "训练缓存样本不足以让每台机器同时处理 2 张图。")
    return _probe(
        agent,
        request.backend_id,
        profile.id,
        request.target_nodes,
        image["image_ref"],
        image["image_digest"],
    )


def check_resume_batch(agent: TrainAgentClient, spec: dict) -> None:
    training = spec.get("training") or {}
    batch = training.get("micro_batch_size", 1)
    if batch == 1:
        return
    if training.get("objective", "sft") != "sft" or spec.get("model_weights", {}).get("precision") != "bf16":
        raise ServiceError(409, "每机 2 张仅支持 BF16 基模的普通 LoRA 训练。")
    # An in-place resume uses the original image, even if the backend default changed.
    image = spec["runtime"]["trainer_image"]
    sizes = _probe(
        agent,
        spec["backend_id"],
        spec["model_profile_id"],
        spec["target_nodes"],
        image["image_ref"],
        image["expected_digest"],
    )
    if batch not in sizes.micro_batch_sizes:
        raise ServiceError(409, sizes.reason or SINGLE_ONLY)


def effective_batch_plan(work_root: Path, job: dict) -> dict[str, int] | None:
    """Read rank zero's current plan only on the detail page. Never return the raw container config."""
    job_id = job["id"]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", job_id):
        return None
    try:
        path = work_root.resolve() / "jobs" / job_id / "effective_config_rank0.json"
        if not path.is_file() or path.resolve() != path or is_link(path) or path.stat().st_size > 128 * 1024:
            return None
        config = json.loads(path.read_text(encoding="utf-8"))
        if (
            config["job_id"] != job_id
            or config["run_token"] != f"{job_id}:r{job['retry_count']}"
            or config["task_type"] != "train_dit"
            or config["node_rank"] != 0
        ):
            return None
        fields = (
            "samples",
            "world_size",
            "micro_batch_size",
            "gradient_accumulation_steps",
            "actual_accumulation_steps",
            "steps_per_epoch",
            "effective_batch_size",
        )
        plan = {key: config["batch_plan"][key] for key in fields}
        if any(type(value) is not int or not 1 <= value < 2**53 for value in plan.values()):
            return None
        training = job["spec"].get("training", {})
        if (
            plan["world_size"] != config["world_size"]
            or plan["world_size"] != len(job["target_nodes"])
            or plan["micro_batch_size"] != training.get("micro_batch_size", 1)
            or plan["gradient_accumulation_steps"] != training.get("gradient_accumulation_steps", 8)
            or plan["actual_accumulation_steps"] > plan["gradient_accumulation_steps"]
            or plan["effective_batch_size"]
            != plan["world_size"] * plan["micro_batch_size"] * plan["actual_accumulation_steps"]
        ):
            return None
        return plan
    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
        # Legacy, unavailable and incomplete outputs must not prevent monitoring.
        return None
