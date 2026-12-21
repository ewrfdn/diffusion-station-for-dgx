"""Resolve immutable Flow-DPO inputs without turning the preference pool into SFT examples."""

from __future__ import annotations

import json
import re

from ..utils.errors import ServiceError
from ..utils.hashing import file_hash
from . import preference_versions
from .dataset_export import DatasetExportService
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


def resolve(training, settings, version_id, dataset, cache, model, image):
    """Return the Agent binding and the original SFT job, also when resuming a policy."""
    if not dataset or dataset["purpose"] != "preference":
        raise ServiceError(409, "Flow-DPO 必须使用 RL 数据集的训练特征缓存")
    version = next((v for v in dataset["preference_versions"] if v["id"] == version_id), None)
    if not version:
        raise ServiceError(409, "所选偏好版本不属于该训练特征缓存的数据集")
    if (not cache or cache["cache_type"] != "train_feature" or cache["status"] != "ready"
            or cache["dataset_id"] != dataset["id"] or not re.fullmatch(r"[0-9a-f]{16}", cache["cache_key"])
            or cache["item_count"] != dataset["sample_count"]
            or cache["item_count"] != 2 * version["pair_count"]
            or not model or cache["model_id"] != model["id"] or model["model_profile_id"] != "minimax_h3_image"
            or not image or cache["backend_id"] != "diffsynth_studio" or image["backend_id"] != cache["backend_id"]
            or image["cache_schema_version"] != cache["cache_schema_version"]):
        raise ServiceError(409, "偏好版本、图像数量、H3 基模或训练镜像与缓存不匹配")

    exporter = DatasetExportService(settings, training)
    preference_versions.verify_training_version(exporter, dataset, version)
    with training._connect() as db:
        group = db.execute(
            "SELECT params_json FROM preference_groups WHERE id=? AND group_type='DPO'", (version["group_id"],)
        ).fetchone()
    if not group:
        raise ServiceError.not_found("DPO 素材组")
    run = json.loads(group["params_json"])["run"]
    source, runtime = run["asset_snapshot"], run["runtime"]
    if not run["lora_weight"] or not source.get("source_checkpoint_id") or not source.get("source_job_id"):
        raise ServiceError(409, "该组未使用 LoRA 或无法追溯原生父 Checkpoint，请使用 SFT 检查点生成偏好素材")
    parent = training.train_jobs.get(source["source_job_id"])
    if (not parent or parent["spec"].get("training", {}).get("objective", "sft") != "sft"
            or parent["backend_id"] != cache["backend_id"] or runtime["backend_id"] != cache["backend_id"]
            or parent["model_id"] != model["id"] or parent["model_profile_id"] != model["model_profile_id"]
            or source["base_model_id"] != model["id"] or source["model_profile_id"] != model["model_profile_id"]
            or runtime["model_id"] != model["id"] or runtime["model_revision_sha256"] != model["revision_sha256"]
            or checkpoint_parameters(parent) != (source["rank"], source["alpha"])):
        raise ServiceError(409, "偏好素材与父 SFT 任务的基模版本、后端或 LoRA 参数不一致")
    checkpoint = verified_checkpoint(training, settings, source["source_checkpoint_id"], parent["id"])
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

    return {
        "version_id": version_id, "group_id": version["group_id"], "pair_count": version["pair_count"],
        "pairs_sha256": version["pairs_sha256"], "archive_sha256": version["archive_sha256"],
        "dataset_manifest_sha256": dataset["manifest_sha256"], "cache_key": cache["cache_key"],
        "reference_checkpoint_id": checkpoint["id"], "reference_sha256": checkpoint["sha256"],
        "reference_source_path": checkpoint["file_path"],
    }, parent


def configure(body, binding, parent):
    """Use the native parent's adapter layout and training weights on both branches."""
    if body.init_checkpoint_id is not None and body.init_checkpoint_id != binding["reference_checkpoint_id"]:
        raise ServiceError(409, "DPO 起步 Checkpoint 必须与生图时的父 SFT Checkpoint 一致")
    if body.parent_job_id is not None and body.parent_job_id != parent["id"]:
        raise ServiceError(409, "DPO 父任务必须与生图来源一致")
    spec = parent["spec"]
    lora = spec.get("lora") or {}
    if lora.get("layer_range") is not None:
        raise ServiceError(409, "Flow-DPO 暂不支持限定层范围的父 SFT 任务")
    if "lora" in body.model_fields_set and body.lora != lora:
        raise ServiceError(409, "DPO 的 LoRA 配置由父 SFT 任务确定，请勿手动更改")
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
    if adapter and not (body.training_adapter or "").strip():
        body.training_adapter = adapter
        body.training["training_adapter_strength"] = spec.get("training", {}).get("training_adapter_strength", 1.0)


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
    )
    if (binding != saved or spec["dataset_id"] != job["dataset_id"] or spec["train_cache_id"] != job["train_cache_id"]
            or spec["lora"] != (parent["spec"].get("lora") or {})):
        raise ServiceError(409, "偏好版本、训练缓存或冻结参考已变化，无法续训")
    return True
