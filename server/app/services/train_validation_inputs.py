"""Bind training validation to a verified cache, independently of later collection edits."""

from __future__ import annotations

from types import SimpleNamespace

from ..utils.errors import ServiceError
from . import image_conditioning
from .generated_images import snapshot_digest
from .prompt_cache import selected_manifest_config
from .training_profiles import LEGACY, generation_image, resolve_profile


def uses_rounds(cfg: dict) -> bool:
    return bool(cfg.get("parallel_generation") or cfg.get("image_conditioning"))


def has_images(cache: dict) -> bool:
    return any(p.get("image_sha256s") for p in cache.get("prompts_snapshot") or ())


def apply_defaults(cache, cfg):
    """An explicit sampling option must still match the immutable manifest."""
    condition = cache.get("image_conditioning")
    if not has_images(cache):
        if condition:
            raise ServiceError(409, "图像验证缓存缺少输入图片")
        return
    if not isinstance(condition, dict) or condition.get("version") != 1:
        raise ServiceError(409, "图像验证缓存缺少编码配置")
    cfg.setdefault("enabled", True)
    cfg.setdefault("width", condition.get("width"))
    cfg.setdefault("height", condition.get("height"))
    negative = condition.get("negative_prompt")
    cfg.setdefault("cfg_scale", 1 if negative is None else 2)
    if negative is not None:
        cfg.setdefault("negative_prompt", negative)


def verify_cache(training, settings, agent, model, image, profile, cache, cfg, *, resume_spec=None):
    """Only the Server may derive the image conditioning passed to the Agent."""
    visual = has_images(cache)
    frozen = cfg.get("image_conditioning") if resume_spec is not None else None
    if resume_spec is not None and bool(frozen) != visual:
        raise ServiceError(409, "续训的图像验证配置与原缓存不匹配")
    if not visual and profile.id == LEGACY.id:
        return None
    if not cache["id"].startswith("vc2_"):
        raise ServiceError(409, "该模型或图像集合需要匹配的单条验证词清单")
    if visual:
        if not cfg.get("enabled"):
            raise ServiceError(422, "选择图像缓存时请开启中途验证")
        if not isinstance(cfg.get("enabled"), bool) or type(cfg.get("eval_at_step_zero", True)) is not bool:
            raise ServiceError(422, "验证开关必须为布尔值")
        status = agent.get_cluster_status()
        if not isinstance(status, dict) or status.get("supports_training_image_validation") is not True:
            raise ServiceError(409, "训练端尚不支持图像集合中途验证，请升级 Master 和 Worker")
        # Guided and parallel Qwen jobs have already checked the render image.
        if not cfg.get("parallel_generation") and cfg.get("cfg_scale", 1) <= 1:
            image = generation_image(agent, profile, image, "train_dit", "single")
        with training._connect() as db:
            image_conditioning.check_pins(db, cache)
    config = selected_manifest_config(
        settings, cache, model, image, profile,
        sampling=SimpleNamespace(width=cfg.get("width"), height=cfg.get("height"),
                                 cfg_scale=cfg.get("cfg_scale"), negative_prompt=cfg.get("negative_prompt")),
    )
    condition = config.get("image_conditioning")
    if visual and condition != cache.get("image_conditioning"):
        raise ServiceError(409, "图像验证缓存的编码配置与清单不一致")
    if visual and resume_spec is not None and (
        condition != frozen or resume_spec.get("validation_prompts_sha256") != snapshot_digest(cache["prompts_snapshot"])
    ):
        raise ServiceError(409, "图像条件或验证词快照已变化，请从兼容权重创建新任务")
    return condition


def check_h3_resume(training, settings, agent, job):
    spec = job["spec"]
    cfg = spec.get("validation", {})
    if not cfg.get("image_conditioning"):
        return
    model = training.local_models.get(job["model_id"])
    image = training.trainer_images.get(job["trainer_image_id"])
    cache = training.feature_caches.get(job["val_cache_id"])
    if (not model or model["model_profile_id"] != job["model_profile_id"]
            or spec.get("model_revision_sha256") != model["revision_sha256"]
            or not image or image.get("deleted_at") or job["image_digest"] != image["image_digest"]
            or not cache or cache["status"] != "ready" or cache["cache_type"] != "val_prompt"
            or cache["model_id"] != model["id"] or cache["backend_id"] != job["backend_id"]
            or cache["cache_schema_version"] != image["cache_schema_version"] or cfg.get("val_cache_id") != cache["id"]):
        raise ServiceError(409, "续训所需的图像验证缓存、基模或镜像已变化")
    profile = resolve_profile(agent, model["model_profile_id"], job["backend_id"], "train_dit", image=image)
    verify_cache(training, settings, agent, model, image, profile, cache, cfg, resume_spec=spec)
