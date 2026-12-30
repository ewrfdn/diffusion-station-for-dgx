"""Bind requests to the discovered implementation of the selected local model."""

from __future__ import annotations

import re
from typing import Any

from pydantic import ValidationError

from ..schemas.evaluations import EvaluationRequest
from ..schemas.training import CreateTrainJobRequest
from ..schemas.training_profiles import TrainingProfile
from ..utils.errors import ServiceError
from . import moss_image_base
from .generation_sizes import task_size
from .image_profiles import (
    MOSS_PROFILE,
    QWEN_PROFILE,
    VERSIONED_PROFILES,
    encoder_digest,
)
from .train_agent_client import FALLBACK_PLUGINS, TrainAgentClient


def require(profile: TrainingProfile, field: str, value: Any, choices: list) -> None:
    if value not in choices:
        raise ServiceError(422, f"{profile.id} 不支持 {field}={value!r}，可选值为 {choices}")


def check_precache_image(
    agent: TrainAgentClient, profile: TrainingProfile, image: dict, task: str, nodes: list[str],
) -> dict:
    """Require the selected nodes to support versioned features before claiming a cache hit."""
    if not profile.capabilities.feature_version:
        return image
    observed = agent.check_precache_image({
        "task": task, "backend_id": image["backend_id"], "model_profile_id": profile.id,
        "image_ref": image["image_ref"], "expected_digest": image["image_digest"], "target_nodes": nodes,
    })
    if (not isinstance(observed, dict) or observed.get("image_digest") != image["image_digest"]
            or observed.get("model_profile_id") != profile.id or observed.get("task") != task):
        raise ServiceError(409, "节点返回的预缓存镜像与模型或任务不匹配，请核对镜像版本")
    if profile.id in VERSIONED_PROFILES and task == "precache_val":
        digest = encoder_digest(profile.id, image["image_digest"], observed.get("encoder_image_digest"))
        return {**image, "encoder_image_digest": digest}
    return image


def check_sampling(
    profile: TrainingProfile, width: int, height: int, steps: int, cfg_scale: float, *,
    parallel: bool = False, negative_prompt: str = "",
) -> None:
    caps = profile.capabilities
    if any(type(n) is not int or not 256 <= n <= 8192 or n % caps.resolution_multiple for n in (width, height)):
        raise ServiceError(422, f"{profile.id} 验证宽高必须为 256 至 8192 之间的 {caps.resolution_multiple} 倍数")
    if type(steps) is not int or not 1 <= steps <= 100:
        raise ServiceError(422, "验证步数必须为 1 至 100 的整数")
    if type(cfg_scale) not in (float, int):
        raise ServiceError(422, "cfg_scale 必须为数值")
    if caps.cfg_scale_range:
        low, high = caps.cfg_scale_range
        if not low <= cfg_scale <= high:
            raise ServiceError(422, f"{profile.id} 的 CFG 范围为 {low:g} 至 {high:g}")
    else:
        require(profile, "cfg_scale", cfg_scale, caps.cfg_scale)
    if not isinstance(negative_prompt, str) or len(negative_prompt) > 4000:
        raise ServiceError(422, "负向提示词必须为不超过 4000 个字符的文本")
    if negative_prompt and (cfg_scale <= 1 or not caps.negative_prompt):
        raise ServiceError(422, "负向提示词需要支持该能力的模型和大于 1 的 CFG")
    if parallel:
        if not caps.parallel_generation:
            raise ServiceError(422, f"{profile.id} 不支持并行验证")
        if caps.parallel_steps:
            require(profile, "validation.steps", steps, caps.parallel_steps)


def configure_training(profile: TrainingProfile, body: CreateTrainJobRequest) -> None:
    defaults, caps = profile.defaults, profile.capabilities
    cfg = body.training
    objective = cfg.get("objective", "sft")
    require(profile, "objective", objective, caps.objectives)
    require(profile, "model_precision", body.model_precision, caps.model_precisions)
    require(profile, "micro_batch_size", cfg["micro_batch_size"], caps.micro_batch_sizes)
    if profile.id == MOSS_PROFILE and ("training" not in body.model_fields_set or "optimizer" not in cfg):
        # bitsandbytes is optional in the ARM64 image. Preserve explicit optimizer choices.
        cfg["optimizer"] = "adamw"
    if (body.training_adapter or "").strip() and not caps.training_adapter:
        raise ServiceError(422, f"{profile.id} 不支持 Training Adapter")
    if objective == "sft":
        # Old agents accept sparse H3 requests and apply their established defaults.
        if profile is not LEGACY or "training" not in body.model_fields_set:
            cfg.setdefault("learning_rate", defaults.learning_rate)
            cfg.setdefault("timestep_weighting", defaults.timestep_weighting)
        lora = body.lora
        lora.setdefault("rank", defaults.lora_rank)
        lora.setdefault("alpha", defaults.lora_alpha)
        lora.setdefault("target_modules", defaults.target_modules)
        lora.setdefault("extra_exclude", defaults.forbidden_modules)
        targets = lora["target_modules"]
        if not isinstance(targets, list) or not targets or not all(isinstance(t, str) and t for t in targets):
            raise ServiceError(422, "target_modules 必须为非空层名列表")
        if profile.id in VERSIONED_PROFILES:
            if (len(set(targets)) != len(targets) or lora.get("layer_range") is not None
                    or lora["extra_exclude"] != [] or set(lora) - {
                        "rank", "alpha", "target_modules", "layer_range", "extra_exclude",
                    }):
                raise ServiceError(422, "请选择不重复的目标层，不支持额外排除项或指定层范围")
            if (type(lora["rank"]) is not int or not 4 <= lora["rank"] <= 256
                    or type(lora["alpha"]) not in (int, float) or not 0 < lora["alpha"] < float("inf")):
                raise ServiceError(422, "LoRA Rank 必须为 4 至 256 的整数，Alpha 必须为正有限数")
            if any(type(body.validation[k]) is not bool for k in ("enabled", "eval_at_step_zero") if k in body.validation):
                raise ServiceError(422, "验证开关必须为布尔值")
            cfg.setdefault("objective", "sft")
        for name in targets:
            if name in defaults.forbidden_modules:
                raise ServiceError(422, f"{profile.id} 禁止训练 {name}")
            if not caps.custom_target_modules:
                require(profile, "target_modules", name, defaults.target_modules)
    if profile.id == MOSS_PROFILE and objective == "flow_dpo":
        require(profile, "timestep_weighting", cfg.get("timestep_weighting"), ["uniform"])
    else:
        require(
            profile, "timestep_weighting", cfg.get("timestep_weighting", defaults.timestep_weighting),
            caps.timestep_weightings,
        )
    val = body.validation
    if "resolution_tier" in val:
        val["width"], val["height"] = task_size(val["resolution_tier"], profile)
    check_sampling(
        profile,
        val.setdefault("width", defaults.validation_width),
        val.setdefault("height", defaults.validation_height),
        val.setdefault("steps", defaults.validation_steps),
        val.setdefault("cfg_scale", defaults.validation_cfg),
        parallel=val.get("parallel_generation", False),
        negative_prompt=val.get("negative_prompt", ""),
    )


def configure_evaluation(profile: TrainingProfile, body: EvaluationRequest) -> None:
    defaults = profile.defaults
    for key, value in (("width", defaults.validation_width), ("height", defaults.validation_height),
                       ("inference_steps", defaults.validation_steps), ("cfg_scale", defaults.validation_cfg)):
        if key not in body.model_fields_set:
            setattr(body, key, value)
    if body.resolution_tier:
        body.width, body.height = task_size(body.resolution_tier, profile)
    check_sampling(profile, body.width, body.height, body.inference_steps, body.cfg_scale,
                   negative_prompt=body.negative_prompt)


def generation_image(agent, profile: TrainingProfile, image: dict, task: str, mode: str) -> dict:
    """Check the generation runtime separately from the BF16 encoder and trainer."""
    if profile.id not in VERSIONED_PROFILES:
        return image
    if task == "train_dit":
        require(profile, "task", "evaluation", profile.capabilities.tasks)
    if mode == "dual" and not profile.capabilities.parallel_generation:
        raise ServiceError(422, "所选模型不支持双机生图")
    nodes = ["spark-0", "spark-1"] if mode == "dual" else ["spark-0"]
    result = agent.check_generation_image({
        "task": task, "backend_id": image["backend_id"], "model_profile_id": profile.id,
        "image_ref": image["image_ref"], "expected_digest": image["image_digest"], "target_nodes": nodes,
    })
    if (not isinstance(result, dict) or result.get("model_profile_id") != profile.id or result.get("task") != task
            or result.get("image_digest") != image["image_digest"] or not result.get("encoder_image_digest")):
        raise ServiceError(409, "生图镜像与模型、任务或编码器不匹配")
    digest = encoder_digest(profile.id, image["image_digest"], result["encoder_image_digest"])
    if image.get("encoder_image_digest", digest) != digest:
        raise ServiceError(409, "训练镜像和生图镜像使用的文本编码器不一致")
    return {**image, "encoder_image_digest": digest}


# The only pre-discovery contract. Never infer another model's defaults from it.
LEGACY = TrainingProfile.model_validate(FALLBACK_PLUGINS["models"][0])


def resolve_profile(
    agent: TrainAgentClient, profile_id: str, backend_id: str | None = None, task: str | None = None,
    *, precision: str | None = None, image: dict | None = None,
) -> TrainingProfile:
    data = agent.get_plugins()
    models = data.get("models", []) if isinstance(data, dict) and data.get("source") != "fallback" else []
    if not isinstance(models, list) or not all(isinstance(m, dict) for m in models):
        raise ServiceError(409, "训练端返回的模型列表无效，请检查 Agent 版本")
    matching = [m for m in models if m.get("id") == profile_id]
    if not matching or (len(matching) == 1 and "capabilities" not in matching[0]):
        if profile_id != LEGACY.id or (not matching and any("capabilities" in m for m in models)):
            raise ServiceError(409, f"训练端未提供模型 {profile_id} 的可用能力，请检查插件和 Agent 版本")
        profile = LEGACY
    else:
        if len(matching) != 1:
            raise ServiceError(409, f"训练端模型 ID 重复：{profile_id}")
        try:
            profile = TrainingProfile.model_validate(matching[0])
        except ValidationError as exc:
            raise ServiceError(409, f"训练端模型 {profile_id} 的能力声明不完整，请检查 Agent 版本") from exc
    if backend_id is not None:
        require(profile, "backend_id", backend_id, profile.compatible_backends)
    if profile_id == MOSS_PROFILE:
        caps = profile.capabilities
        if (caps.feature_version != moss_image_base.FEATURE_VERSION
                or caps.encoding_version != moss_image_base.ENCODING_VERSION
                or caps.checkpoint_format != moss_image_base.CHECKPOINT_FORMAT
                or caps.resolution_multiple != 16 or caps.model_precisions != ["bf16"]
                or caps.text_encoder_precisions != ["bf16"] or caps.micro_batch_sizes != [1]
                or caps.training_adapter or caps.custom_target_modules
                or not set(profile.defaults.target_modules) <= moss_image_base.TARGETS):
            raise ServiceError(409, "MOSS-Image-Base 的训练、编码或检查点格式不匹配，请更新 Agent")
    if profile.id == QWEN_PROFILE and not profile.capabilities.feature_version:
        raise ServiceError(409, "Qwen-Image-2.1 缺少预缓存格式版本，请更新 Agent")
    if task is not None:
        require(profile, "task", task, profile.capabilities.tasks)
    if precision is not None:
        require(profile, "text_encoder_precision", precision, profile.capabilities.text_encoder_precisions)
    if image and profile.id != LEGACY.id and not re.fullmatch(r"sha256:[0-9a-f]{64}", image["image_digest"]):
        raise ServiceError(409, f"{profile.id} 需要登记完整的 SHA-256 镜像摘要")
    return profile
