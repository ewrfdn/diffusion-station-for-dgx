from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .mcp import Revision, StringId


class EvaluationCheckpoint(BaseModel):
    id: str
    job_id: str
    job_name: str
    step: int
    base_model_id: str
    model_profile_id: str
    trigger_word: str
    sha256: str
    is_final: bool
    created_at: str


class EvaluationCheckpoints(BaseModel):
    items: list[EvaluationCheckpoint]


class EvaluationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    base_model_id: str | None = Field(default=None, min_length=1)
    lora_asset_id: str | None = Field(default=None, min_length=1)
    checkpoint_id: str | None = Field(default=None, min_length=1)
    type: Literal["evaluation", "batch"] = "evaluation"
    group_type: Literal["DPO"] | None = None
    images_per_prompt: int = Field(default=1, strict=True, ge=1, le=32)
    node_mode: Literal["auto", "single", "dual"] = "single"
    val_prompt_set_id: str
    val_cache_id: str | None = Field(default=None, min_length=1)
    # Only for automatic cache preparation. None inherits the weights' trigger, "" disables it.
    trigger_word: str | None = Field(default=None, max_length=4000, strict=True)
    seed_mode: Literal["cached", "fixed", "random"] = "cached"
    # A JSON number would silently lose precision in browsers above 2**53 - 1.
    seed: str | None = Field(default=None, pattern=r"^[0-9]{1,19}$")
    weights: list[Annotated[float, Field(ge=0, le=1)]] = Field(default_factory=lambda: [0.0], min_length=1, max_length=8)
    # Selected model defaults and resolution alignment are resolved by the evaluation service.
    resolution_tier: Literal["720p", "1080p", "4k"] | None = None
    width: int = Field(default=1920, ge=256, le=4096)
    height: int = Field(default=1088, ge=256, le=4096)
    inference_steps: int = Field(default=6, ge=1, le=100, strict=True)
    cfg_scale: float = Field(default=1.0, ge=1, le=20)
    negative_prompt: str = Field(default="", max_length=4000, strict=True)
    trainer_image_id: str | None = None
    text_encoder_precision: Literal["bf16", "fp8", "int8"] = "bf16"

    @property
    def base_only(self) -> bool:
        return self.lora_asset_id is None and self.checkpoint_id is None

    @model_validator(mode="after")
    def check_options(self):
        if self.lora_asset_id is not None and self.checkpoint_id is not None:
            raise ValueError("LoRA 资产和训练 Checkpoint 只能选择一项")
        if self.base_only:
            if not self.base_model_id or not self.base_model_id.strip():
                raise ValueError("请选择基座模型")
            if self.type != "evaluation" or self.weights != [0]:
                raise ValueError("仅基模评测只支持普通评测且不使用 LoRA 权重")
        elif "weights" not in self.model_fields_set:
            raise ValueError("请选择 LoRA 权重")
        if self.type == "batch":
            single_fixed = self.images_per_prompt == 1 and self.seed_mode == "fixed"
            if self.group_type != "DPO" or not (self.seed_mode == "random" or single_fixed):
                raise ValueError("DPO 批量任务只支持随机种子，或在每词 1 张时使用固定种子")
            if not (self.val_cache_id or "").startswith("vc2_"):
                raise ValueError("批量任务需要选择已就绪的 v2 验证词缓存")
        elif self.group_type is not None or self.images_per_prompt != 1:
            raise ValueError("仅批量任务支持素材组和每词多图")
        if self.seed_mode == "fixed":
            if self.seed is None or int(self.seed) >= 2**63:
                raise ValueError("固定 Seed 必须是 0 到 9223372036854775807 之间的整数")
            self.seed = str(int(self.seed))
        elif self.seed is not None:
            raise ValueError("仅固定 Seed 模式可以指定 Seed")
        return self

    @field_validator("weights")
    @classmethod
    def unique_weights(cls, values):
        if len(set(values)) != len(values):
            raise ValueError("评测权重不能重复")
        return values


QualityScore = Annotated[int, Field(strict=True, ge=0, le=100)]


class ReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    verdict: Literal["pass", "fail", "unsure"] | None = None
    review_note: str = Field(default="", max_length=2000)
    quality_score: QualityScore | None = None
    revision: Revision | None = None

    @model_validator(mode="after")
    def check_changes(self):
        if not self.model_fields_set.intersection({"verdict", "review_note", "quality_score"}):
            raise ValueError("请至少修改一项评价内容")
        return self


class ReviewItem(ReviewRequest):
    sample_id: StringId
    revision: Revision = Field(...)


ReviewItems = Annotated[list[ReviewItem], Field(min_length=1, max_length=100)]
