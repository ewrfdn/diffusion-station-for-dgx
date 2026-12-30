"""Resolve immutable Flow-DPO inputs without turning the preference pool into SFT examples."""

from __future__ import annotations

import json
import re

from ..utils.errors import ServiceError
from ..utils.hashing import file_hash
from . import native_lora, preference_versions
from .dataset_export import DatasetExportService
from .image_profiles import DPO_PROFILES, MOSS_PROFILE
from .lora_checkpoints import checkpoint_file, checkpoint_parameters


def verified_checkpoint(training, settings, checkpoint_id, job_id):
    checkpoint = training.lora_checkpoints.get(checkpoint_id)
    if not checkpoint or checkpoint["is_pruned"] or checkpoint["job_id"] != job_id:
        raise ServiceError(409, "DPO 所需的原生 Checkpoint 不可用或来源不匹配")
    try:
        path = checkpoint_file(settings.train_work_root, checkpoint)
        if (not path.is_file() or not checkpoint["file_size_bytes"]
                or path.stat().st_size != checkpoint["file_size_bytes"] or file_hash(path) != checkpoint["sha256"]):
            raise ServiceError(409, "DPO 所需的原生 Checkpoint 文件缺失或摘要不匹配")
    except (OSError, RuntimeError) as exc:
        raise ServiceError(409, "无法读取 DPO 所需的原生 Checkpoint") from exc
    return checkpoint


def _check_source(training, run, parent, checkpoint):
    """Keep the original snapshot checks when using the checkpoint that produced the images."""
    source = run["asset_snapshot"]
    if (parent["id"] != source.get("source_job_id")
            or checkpoint_parameters(parent) != (source["rank"], source["alpha"])):
        raise ServiceError(409, "生图检查点的父任务或 LoRA 参数已变化")
    if source.get("source_type") == "checkpoint":
        if (source["step"] != checkpoint["step"] or source["source_sha256"] != checkpoint["sha256"]
                or run["lora_sha256"] != checkpoint["sha256"]):
            raise ServiceError(409, "原生父 Checkpoint 与生图时的权重不一致")
    else:
        # A published asset was converted to ComfyUI format. Its digest is not the native checkpoint's.
        asset = training.lora_assets.get(run["lora_asset_id"])
        if (not checkpoint["published_once"] or run["lora_asset_id"] != source["id"]
                or (asset and (asset["source_checkpoint_id"] != checkpoint["id"]
                               or asset["source_job_id"] != parent["id"] or asset["sha256"] != run["lora_sha256"]))):
            raise ServiceError(409, "发布资产与生图时的来源记录不一致")


def resolve(training, settings, version_id, dataset, cache, model, image, *, checkpoint_id=None):
    """Resolve preference data independently of the policy and frozen reference."""
    if not dataset or dataset["purpose"] != "preference":
        raise ServiceError(409, "Flow-DPO 必须使用 RL 数据集的训练特征缓存")
    version = next((v for v in dataset["preference_versions"] if v["id"] == version_id), None)
    if not version:
        raise ServiceError(409, "所选偏好版本不属于该训练特征缓存的数据集")
    if (not cache or cache["cache_type"] != "train_feature" or cache["status"] != "ready"
            or cache["dataset_id"] != dataset["id"] or not re.fullmatch(r"[0-9a-f]{16}", cache["cache_key"])
            or cache["item_count"] != dataset["sample_count"]
            or cache["item_count"] != 2 * version["pair_count"]
            or not model or cache["model_id"] != model["id"] or model["model_profile_id"] not in DPO_PROFILES
            or not image or cache["backend_id"] != "diffsynth_studio" or image["backend_id"] != cache["backend_id"]
            or image["cache_schema_version"] != cache["cache_schema_version"]):
        raise ServiceError(409, "偏好版本、图像数量、基模或训练镜像与缓存不匹配")

    exporter = DatasetExportService(settings, training)
    preference_versions.verify_training_version(exporter, dataset, version)
    mask_binding = {}
    if dataset.get("rl_export_type"):
        if version["model_id"] != model["id"] or version["model_revision_sha256"] != model["revision_sha256"]:
            raise ServiceError(409, "离线 RL 数据集与基模版本不一致")
        runs = []
        if version.get("mask_count"):
            mask_binding = {key: version[key] for key in ("mask_count", "masks_sha256")}
    else:
        with training._connect() as db:
            groups = db.execute(
                """SELECT json_extract(params_json,'$.run') FROM preference_groups
                   WHERE id IN (SELECT value FROM json_each(?)) AND group_type='DPO'""",
                (json.dumps(version["group_ids"]),),
            ).fetchall()
        if len(groups) != len(version["group_ids"]):
            raise ServiceError.not_found("DPO 素材组")
        runs = [json.loads(row[0]) for row in groups]
    for run in runs:
        source, runtime = run["asset_snapshot"], run["runtime"]
        if (runtime["backend_id"] != cache["backend_id"]
                or source["base_model_id"] != model["id"] or source["model_profile_id"] != model["model_profile_id"]
                or runtime["model_id"] != model["id"] or runtime["model_revision_sha256"] != model["revision_sha256"]):
            raise ServiceError(409, "偏好素材与 RL 缓存的基模版本或后端不一致")
    # Single-source requests from earlier clients still use the original native SFT checkpoint.
    explicit = checkpoint_id is not None
    if not explicit:
        checkpoint_id = version["source_checkpoint_id"]
    if not checkpoint_id:
        raise ServiceError(409, "请选择用于 DPO 训练的原生 LoRA 检查点")
    selected = training.lora_checkpoints.get(checkpoint_id)
    parent = training.train_jobs.get(selected["job_id"]) if selected else None
    # Starting another round from an earlier policy is always an explicit choice.
    objectives = ("sft", "flow_dpo") if explicit else ("sft",)
    if (not parent or parent["spec"].get("training", {}).get("objective", "sft") not in objectives
            or parent["backend_id"] != cache["backend_id"]
            or parent["model_id"] != model["id"] or parent["model_profile_id"] != model["model_profile_id"]
            or parent["spec"].get("model_revision_sha256", model["revision_sha256"]) != model["revision_sha256"]):
        raise ServiceError(409, "请选择与 RL 缓存的基模版本和后端匹配的 LoRA 检查点")
    checkpoint_parameters(parent)
    checkpoint = verified_checkpoint(training, settings, checkpoint_id, parent["id"])
    for run in runs:
        if run["lora_weight"] and run["asset_snapshot"].get("source_checkpoint_id") == checkpoint_id:
            _check_source(training, run, parent, checkpoint)

    return {
        "version_id": version_id, "group_id": version["group_id"], "pair_count": version["pair_count"],
        "pairs_sha256": version["pairs_sha256"], "archive_sha256": version["archive_sha256"],
        "dataset_manifest_sha256": dataset["manifest_sha256"], "cache_key": cache["cache_key"],
        "reference_checkpoint_id": checkpoint["id"], "reference_sha256": checkpoint["sha256"],
        "reference_source_path": checkpoint["file_path"],
        **mask_binding,
    }, parent


def configure(body, binding, parent):
    """Use the native parent's adapter layout and training weights on both branches."""
    if "mask_count" in binding:
        body.training.setdefault("dpo_mask_ratio", 0.8)
    elif "dpo_mask_ratio" in body.training:
        raise ServiceError(422, "只有 Mask DPO 集合可以设置局部权重")
    if body.init_checkpoint_id is not None and body.init_checkpoint_id != binding["reference_checkpoint_id"]:
        raise ServiceError(409, "DPO 起步检查点与冻结参考不一致")
    if body.parent_job_id is not None and body.parent_job_id != parent["id"]:
        raise ServiceError(409, "DPO 父任务与所选 LoRA 检查点不一致")
    spec = parent["spec"]
    lora = spec.get("lora") or {}
    if lora.get("layer_range") is not None:
        raise ServiceError(409, "Flow-DPO 暂不支持限定层范围的父任务")
    if "lora" in body.model_fields_set and body.lora != lora:
        raise ServiceError(409, "DPO 的 LoRA 配置由所选检查点的父任务确定")
    # Match the UI's eight-pair global batch even if the caller omits the accumulation setting.
    nodes = len(body.target_nodes)
    available = binding["pair_count"] // nodes
    accum = body.training.setdefault("gradient_accumulation_steps", max(1, min(8 // nodes, available)))
    if available < accum:
        raise ServiceError(409, "有效偏好对不足一次完整更新，请减少训练节点或梯度累积次数")
    body.init_checkpoint_id = binding["reference_checkpoint_id"]
    body.parent_job_id = parent["id"]
    body.lora = lora
    adapter = spec.get("model_weights", {}).get("training_adapter")
    if (body.training_adapter or "").strip() and body.training_adapter != adapter:
        raise ServiceError(409, "DPO 训练适配器由所选检查点的父任务确定")
    if adapter:
        body.training_adapter = adapter
        body.training["training_adapter_strength"] = spec.get("training", {}).get("training_adapter_strength", 1.0)
    else:
        body.training.pop("training_adapter_strength", None)


def validate_resume(training, settings, job):
    spec = job["spec"]
    dataset = training.exported_datasets.get(job["dataset_id"])
    objective = spec.get("training", {}).get("objective", "sft")
    if objective == "sft":
        if spec.get("preference") or (dataset and dataset["purpose"] == "preference"):
            raise ServiceError(409, "RL 数据集不能用于普通 LoRA 续训")
        return False
    saved = spec.get("preference")
    if objective != "flow_dpo" or not isinstance(saved, dict):
        raise ServiceError(409, "训练目标或偏好版本记录不完整，无法续训")
    binding, parent = resolve(
        training, settings, saved.get("version_id"), dataset, training.feature_caches.get(job["train_cache_id"]),
        training.local_models.get(job["model_id"]), training.trainer_images.get(job["trainer_image_id"]),
        checkpoint_id=saved.get("reference_checkpoint_id"),
    )
    if job["model_profile_id"] == MOSS_PROFILE:
        reference = training.lora_checkpoints.get(binding["reference_checkpoint_id"])
        native_lora.check_checkpoint(
            settings.train_work_root, reference, parent, spec["model_revision_sha256"],
            spec["checkpoint_format"], spec["lora"],
        )
    if (binding != saved or job["parent_job_id"] != parent["id"]
            or spec["dataset_id"] != job["dataset_id"] or spec["train_cache_id"] != job["train_cache_id"]
            or spec["lora"] != (parent["spec"].get("lora") or {})):
        raise ServiceError(409, "偏好版本、训练缓存或冻结参考已变化，无法续训")
    return True
