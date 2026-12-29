from __future__ import annotations

import sys
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .dataset_export import DEFAULT_REFUSAL_PHRASES, ExportFilterRules


class RegisterModelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    display_name: Annotated[str, Field(min_length=1, max_length=120)]
    model_profile_id: Annotated[str, Field(min_length=1, max_length=80)] = "minimax_h3_image"
    bind_mode: Literal["bundle_dir", "component_assembly"] = "bundle_dir"
    source_paths: dict[str, str]
    compute_file_hashes: bool = True


class RenameModelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    display_name: Annotated[str, Field(min_length=1, max_length=120)]


class RegisterImageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    backend_id: Annotated[str, Field(min_length=1, max_length=80)] = "diffsynth_studio"
    image_ref: Annotated[str, Field(min_length=1, max_length=256)]
    image_digest: Annotated[str, Field(min_length=1, max_length=128)]
    upstream_commit: str = ""
    contract_version: str = "v1"
    cache_schema_version: str = "v1"
    synced_nodes: list[str] = Field(default_factory=lambda: ["spark-0"])
    is_default: bool = False
    notes: str = ""


class UpdateImageStatusRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["active", "deprecated"]


class DatasetFilterInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trigger_word: str = ""
    min_caption_chars: int = Field(default=8, ge=1, le=500)
    max_caption_chars: int = Field(default=4000, ge=32, le=20000)
    blacklist_words: list[str] = Field(default_factory=list)
    refusal_phrases: list[str] = Field(default_factory=lambda: list(DEFAULT_REFUSAL_PHRASES))
    min_width: int = Field(default=256, ge=64)
    min_height: int = Field(default=256, ge=64)

    def to_rules(self) -> ExportFilterRules:
        return ExportFilterRules(
            trigger_word=self.trigger_word,
            min_caption_chars=self.min_caption_chars,
            max_caption_chars=self.max_caption_chars,
            blacklist_words=tuple(w for w in self.blacklist_words if w.strip()),
            refusal_phrases=tuple(p for p in self.refusal_phrases if p.strip()),
            min_width=self.min_width,
            min_height=self.min_height,
        )


class DatasetPreviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    collection_ids: list[str] = Field(default_factory=list)
    source_task_ids: list[str] = Field(default_factory=list)
    source_dirs: list[str] = Field(default_factory=list)
    filter_rules: DatasetFilterInput = Field(default_factory=DatasetFilterInput)


class DatasetExportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    display_name: Annotated[str, Field(min_length=1, max_length=120)]
    preview_snapshot_id: str | None = None
    collection_ids: list[str] = Field(default_factory=list)
    source_task_ids: list[str] = Field(default_factory=list)
    source_dirs: list[str] = Field(default_factory=list)
    filter_rules: DatasetFilterInput = Field(default_factory=DatasetFilterInput)
    target_shard_mb: int = Field(default=768, ge=1, le=4096)


PreferenceGroupId = Annotated[str, Field(min_length=1, max_length=255, pattern=r"^[A-Za-z0-9_-]+$")]


class RlPart(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RlCommit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    part_ids: list[Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]] = Field(min_length=1, max_length=4096)


class RlCollectionName(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    display_name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=2000)


class RlAppend(BaseModel):
    model_config = ConfigDict(extra="forbid")
    collection_id: str = Field(pattern=r"^rl_[0-9]{8}_[0-9a-f]{8}$")


class RlExport(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    display_name: str = Field(min_length=1, max_length=120)
    model_id: str = Field(min_length=1, max_length=128)
    revision: int = Field(ge=1, strict=True)


class RlPairEdit(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    prompt: str = Field(min_length=1, max_length=65536)
    swap: bool = False
    revision: int = Field(ge=1, strict=True)


class PreferencePreviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    group_id: PreferenceGroupId | None = None
    group_ids: list[PreferenceGroupId] | None = Field(default=None, min_length=1, max_length=32)

    @model_validator(mode="after")
    def validate_groups(self):
        if (self.group_id is None) == (self.group_ids is None):
            raise ValueError("请提供一个素材组或一组素材组 ID")
        if self.group_ids and len(set(self.group_ids)) != len(self.group_ids):
            raise ValueError("不能重复选择同一素材组")
        return self

    @property
    def selected_groups(self) -> list[str]:
        return [self.group_id] if self.group_id else self.group_ids or []


class PreferenceExportRequest(PreferencePreviewRequest):
    display_name: str = Field(min_length=1, max_length=120)
    selection_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    target_shard_mb: int = Field(default=768, ge=1, le=4096)


class ResolutionProfileInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=64)
    mode: Literal["max_pixels", "fixed"] = "max_pixels"
    max_pixels: int | None = 921600
    width: int | None = None
    height: int | None = None
    align_multiple: int = 32


class CreateTrainFeatureCacheRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    model_id: str
    backend_id: str = "diffsynth_studio"
    trainer_image_id: str | None = None
    target_nodes: list[str] = Field(default_factory=lambda: ["spark-0", "spark-1"])
    text_encoder_precision: Literal["bf16", "fp8", "int8"] = "bf16"
    resolution_profile: ResolutionProfileInput


class CreateValPromptCacheRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    val_prompt_set_id: str
    trigger_word: str = Field(default="", max_length=4000, strict=True)
    width: int | None = Field(default=None, ge=256, le=4096)
    height: int | None = Field(default=None, ge=256, le=4096)
    cfg_scale: float | None = Field(default=None, ge=0, le=20)
    negative_prompt: str = Field(default="", max_length=4000)
    reuse_only: bool = False
    model_id: str
    backend_id: str = "diffsynth_studio"
    trainer_image_id: str | None = None
    text_encoder_precision: Literal["bf16", "fp8", "int8"] = "bf16"


SFT_BATCH_SIZES = (1, 2, 4, 8)


class TrainBatchQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    train_cache_id: str
    backend_id: str = "diffsynth_studio"
    trainer_image_id: str | None = None
    model_precision: Literal["bf16", "fp8"] = "bf16"
    target_nodes: list[str] = Field(default_factory=lambda: ["spark-0", "spark-1"])

    @field_validator("target_nodes")
    @classmethod
    def validate_nodes(cls, nodes: list[str]) -> list[str]:
        if not 1 <= len(nodes) <= 2 or len(set(nodes)) != len(nodes) or any(not n or n != n.strip() for n in nodes):
            raise ValueError("请选择 1 到 2 个不同的训练节点。")
        return nodes


class TrainBatchSizes(BaseModel):
    model_config = ConfigDict(strict=True)

    micro_batch_sizes: list[int]
    image_digest: str
    reason: str | None = None
    encoder_image_digest: str | None = None
    cache_schema_version: str | None = None


class CreateTrainJobRequest(TrainBatchQuery):
    display_name: Annotated[str, Field(min_length=1, max_length=160)]
    val_cache_id: str | None = None
    parent_job_id: str | None = None
    init_checkpoint_id: str | None = None
    preference_version_id: str | None = Field(default=None, min_length=1, max_length=255)
    training_adapter: str | None = None
    # Resolve model-specific fields only after the training cache identifies the base model.
    lora: dict[str, Any] = Field(default_factory=dict)
    training: dict[str, Any] = Field(
        default_factory=lambda: {
            "epochs": 2,
            "micro_batch_size": 1,
            "gradient_accumulation_steps": 8,
            "lr_scheduler": "cosine",
            "training_adapter_strength": 1.0,
            "warmup_ratio": 0.05,
            "optimizer": "adamw8bit",
            "weight_decay": 0.01,
            "caption_dropout": 0.08,
            "save_every_steps": 250,
            "eval_every_steps": 250,
            "keep_last_snapshots": 2,
        }
    )
    validation: dict[str, Any] = Field(
        default_factory=lambda: {
            "enabled": True,
            "eval_at_step_zero": True,
            "parallel_generation": False,
        }
    )
    pg_timeout_seconds: int = Field(default=1800, ge=60, le=7200)
    # Rank 0 publishes validation progress only after the whole batch is rendered.
    progress_stall_timeout_seconds: int = Field(default=2400, ge=120, le=14400)

    @model_validator(mode="after")
    def validate_objective(self) -> CreateTrainJobRequest:
        cfg = self.training
        objective = cfg.get("objective", "sft")
        if cfg["micro_batch_size"] > 1 and (objective != "sft" or self.model_precision != "bf16"):
            raise ValueError("每机多图仅支持 BF16 基模的普通 LoRA 训练。")
        if objective == "sft":
            dpo_keys = {"dpo_beta", "dpo_mode", "dpo_timestep_sampling", "dpo_anchor_ratio", "dpo_mask_ratio", "preference"}
            if self.preference_version_id is not None or dpo_keys & cfg.keys():
                raise ValueError("普通 LoRA 训练不能指定偏好版本或 DPO 参数")
            return self  # Keep the original SFT payload compatible with older Agents.
        if objective != "flow_dpo" or not self.preference_version_id:
            raise ValueError("训练目标必须为 sft 或 flow_dpo，且 DPO 训练必须指定偏好版本")
        if self.model_precision != "bf16" or self.backend_id != "diffsynth_studio":
            raise ValueError("Flow-DPO 需要使用 DiffSynth-Studio 和 BF16 基模")
        if cfg.get("dpo_timestep_sampling", "uniform") not in ("uniform", "stratified"):
            raise ValueError("DPO 时间步采样必须为 uniform 或 stratified")
        ratio = cfg.get("dpo_anchor_ratio", 0.0)
        if type(ratio) not in (int, float) or not 0 <= ratio <= 1:
            raise ValueError("DPO 正例锚定比例必须在 0 到 1 之间")
        mask_ratio = cfg.get("dpo_mask_ratio", 0.8)
        if type(mask_ratio) not in (int, float) or not 0 <= mask_ratio <= 1:
            raise ValueError("Mask DPO 局部权重必须在 0 到 1 之间")
        beta = cfg.setdefault("dpo_beta", 1000.0)
        if type(beta) not in (float, int) or not (0 < beta <= sys.float_info.max):
            raise ValueError("dpo_beta 必须是正有限数")
        if cfg.setdefault("dpo_mode", "low_memory") not in ("standard", "low_memory"):
            raise ValueError("dpo_mode 必须为 standard 或 low_memory")
        batch = cfg.setdefault("micro_batch_size", 1)
        dropout = cfg.setdefault("caption_dropout", 0.0)
        if (type(batch) is not int or batch != 1 or type(dropout) not in (float, int) or dropout != 0
                or cfg.setdefault("timestep_weighting", "uniform") != "uniform"):
            raise ValueError("Flow-DPO 每卡微批必须为 1 对，关闭提示词丢弃并均匀采样时间步")
        cfg.setdefault("epochs", 1)
        cfg.setdefault("learning_rate", 1e-6)
        return self

    @field_validator("training")
    @classmethod
    def validate_batches(cls, training: dict[str, Any]) -> dict[str, Any]:
        # A partial training dict must persist the same defaults used by Train Agent.
        batch = training.setdefault("micro_batch_size", 1)
        # Model and image limits are checked once the training cache is resolved.
        if type(batch) is not int or batch not in SFT_BATCH_SIZES:
            raise ValueError("每机 Batch Size 必须为 1、2、4 或 8。")
        if training.get("objective") == "flow_dpo" and "gradient_accumulation_steps" not in training:
            return training  # Derive the DPO default from the frozen number of pairs.
        accumulation = training.setdefault("gradient_accumulation_steps", 8)
        if type(accumulation) is not int or not 1 <= accumulation <= 256:
            raise ValueError("梯度累积步数必须为 1 到 256 的整数。")
        return training

    @model_validator(mode="after")
    def keep_single_node_timeouts(self) -> CreateTrainJobRequest:
        parallel = self.validation.get("parallel_generation", False)
        if type(parallel) is not bool:
            raise ValueError("parallel_generation 必须是布尔值")
        if parallel and (
            type(self.training.get("eval_every_steps", 250)) is not int
            or self.training.get("eval_every_steps", 250) < 1
        ):
            raise ValueError("并行验证需要有效的验证间隔")
        if len(self.target_nodes) == 1:
            if "pg_timeout_seconds" not in self.model_fields_set:
                self.pg_timeout_seconds = 600
            if "progress_stall_timeout_seconds" not in self.model_fields_set:
                self.progress_stall_timeout_seconds = 1200
        return self


class ResumeTrainJobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    resume_mode: Literal["exact_state", "weights_only"] = "exact_state"
    weights_fallback_checkpoint_id: str | None = None


class InternalCallbackEnvelope(BaseModel):
    model_config = ConfigDict(extra="allow")

    event_id: str
    seq: int
    job_id: str
    run_token: str
    timestamp: str
    type: str
    payload: dict[str, Any]


def sample_file_info(image: dict[str, Any]) -> tuple[str | None, int | None]:
    """Older Agents omit these fields. Incomplete metadata is recomputed on first access."""
    digest = image.get("file_sha256")
    size = image.get("file_size_bytes")
    if (
        isinstance(digest, str)
        and len(digest) == 64
        and all(c in "0123456789abcdef" for c in digest)
        and type(size) is int
        and 0 < size < 2**63
    ):
        return digest, size
    return None, None
