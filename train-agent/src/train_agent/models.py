from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Annotated, Any, Literal
from uuid import uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    model_serializer,
    model_validator,
)

from .plugins.model_schema import ModelProfile


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


class TrainerImageRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    image_ref: str = Field(min_length=1)
    expected_digest: str = Field(min_length=1)

    @model_validator(mode="after")
    def reject_latest_tag(self) -> TrainerImageRef:
        if self.image_ref.endswith(":latest"):
            raise ValueError("Production trainer_image.image_ref must not use :latest tag")
        return self


class ImageInspectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    image_ref: str = Field(min_length=1)


class TrainingImageInfo(BaseModel):
    """One local Docker image inspection, with no environment or unrelated labels."""

    model_config = ConfigDict(extra="forbid")

    image_id: str = Field(pattern=r"^sha256:[a-f0-9]{64}$")
    image_digest: str = Field(pattern=r"^sha256:[a-f0-9]{64}$")
    h3_micro_batch_sizes: str | None = None
    qwen_image_21_micro_batch_sizes: str | None = None
    h3_flow_dpo: str | None = None
    model_profiles: str | None = None
    profile_tasks: dict[str, str] = Field(default_factory=dict)


class ProfileImageRequest(ImageInspectRequest):
    backend_id: str = Field(min_length=1)
    model_profile_id: str = Field(min_length=1)
    expected_digest: str
    target_nodes: list[str] = Field(min_length=1, max_length=2)


class BatchSizeRequest(ProfileImageRequest):
    objective: Literal["sft", "flow_dpo"] = "sft"


class PrecacheImageRequest(ProfileImageRequest):
    task: Literal["precache_train", "precache_val"]


class GenerationImageRequest(ProfileImageRequest):
    task: Literal["train_dit", "evaluation", "batch"]


class BatchSizeResponse(BaseModel):
    micro_batch_sizes: list[int] = Field(default_factory=lambda: [1])
    image_digest: str = ""
    reason: str | None = None
    # Keep a verified local image ID for launch, without exposing it over Link A.
    image: TrainingImageInfo | None = Field(default=None, exclude=True)
    encoder_image_digest: str | None = None


class ResolutionProfileSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=64)
    mode: Literal["max_pixels", "fixed"] = "max_pixels"
    max_pixels: int | None = Field(default=None, ge=65536)
    width: int | None = Field(default=None, ge=256)
    height: int | None = Field(default=None, ge=256)
    align_multiple: int = Field(default=32, ge=8)

    @model_validator(mode="after")
    def check_mode_fields(self) -> ResolutionProfileSpec:
        if self.mode == "max_pixels":
            if self.max_pixels is None:
                raise ValueError("max_pixels is required when mode='max_pixels'")
            if self.width is not None or self.height is not None:
                raise ValueError("width/height must be null when mode='max_pixels' to prevent fixed cropping")
        else:
            if self.width is None or self.height is None:
                raise ValueError("width and height are required when mode='fixed'")
        return self


class ValidationPromptItemSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=0)
    label: str = Field(default="", max_length=120)
    text: str = Field(min_length=1, max_length=4000)
    seed: int = Field(default=42, ge=0)
    encoding_key: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    mode: Literal["edit", "reference"] | None = None
    image_sha256s: list[str] | None = Field(default=None, min_length=1, max_length=256)

    @model_validator(mode="after")
    def image_inputs(self) -> ValidationPromptItemSpec:
        if (bool(self.mode) != bool(self.image_sha256s)
                or (self.mode == "edit" and len(self.image_sha256s) != 1)
                or (self.mode and not self.encoding_key)
                or any(not re.fullmatch("[0-9a-f]{64}", d) for d in self.image_sha256s or ())):
            raise ValueError("Expected ordered image SHA-256s and exactly one input for edit")
        return self

    @model_serializer(mode="wrap")
    def _prompt_payload(self, handler) -> dict:
        # V1 and v2 text manifests must remain byte-for-byte compatible.
        data = handler(self)
        if self.mode is None:
            data.pop("mode", None)
            data.pop("image_sha256s", None)
        return data


class PrecacheJobSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str = Field(min_length=1)
    feature_cache_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
    cache_type: Literal["train_feature", "val_prompt"]
    backend_id: str = Field(min_length=1)
    model_profile_id: str = Field(min_length=1)
    target_nodes: list[str] = Field(min_length=1)
    model_id: str = Field(min_length=1)
    model_revision_sha256: str = ""
    text_encoder_precision: Literal["bf16", "fp8", "int8"] = "bf16"
    cache_schema_version: str = "v1"
    # train_feature fields
    feature_version: str | None = Field(default=None, min_length=1)
    dataset_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
    dataset_manifest_sha256: str | None = None
    resolution_profile: ResolutionProfileSpec | None = None
    # val_prompt fields
    val_prompt_set_id: str | None = None
    prompts: list[ValidationPromptItemSpec] | None = None
    encoder_config: dict[str, Any] | None = None
    reuse_only: bool = False
    trainer_image: TrainerImageRef
    callback_url: str = Field(min_length=1)
    callback_token: str = ""

    @model_validator(mode="after")
    def validate_by_cache_type(self) -> PrecacheJobSpec:
        if self.reuse_only and self.encoder_config is None:
            raise ValueError("reuse_only requires a v2 validation manifest")
        if self.cache_type == "train_feature":
            if not self.dataset_id or self.resolution_profile is None:
                raise ValueError("train_feature requires dataset_id and resolution_profile")
            if self.val_prompt_set_id is not None or self.prompts is not None or self.encoder_config is not None:
                raise ValueError("train_feature must not specify val_prompt_set_id or prompts")
        else:
            if not self.val_prompt_set_id or not self.prompts:
                raise ValueError("val_prompt requires val_prompt_set_id and non-empty prompts")
            if self.dataset_id is not None or self.feature_version is not None:
                raise ValueError("val_prompt must not specify dataset_id or feature_version")
            if len(self.target_nodes) != 1:
                raise ValueError("val_prompt runs exclusively on the Master node (single target_node)")
            v2 = self.feature_cache_id.startswith("vc2_")
            if v2 != (self.encoder_config is not None) or any(v2 != bool(p.encoding_key) for p in self.prompts):
                raise ValueError("Only vc2_ manifests require encoder_config and per-prompt encoding_key")
            visual = "image_conditioning" in (self.encoder_config or {})
            if any(bool(p.mode) != visual for p in self.prompts):
                raise ValueError("Image validation requires a matching multimodal encoder")
        return self


class ModelWeightsSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str = Field(min_length=1)
    precision: Literal["bf16", "fp8"] = "bf16"
    text_encoder_precision: Literal["bf16", "fp8", "int8"] = "bf16"
    training_adapter: str | None = None


class LoraHyperParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rank: int = Field(default=64, ge=4, le=256)
    alpha: float = Field(default=32.0, gt=0)
    target_modules: list[str] = Field(
        default_factory=lambda: ["attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"]
    )
    layer_range: tuple[int, int] | None = None
    extra_exclude: list[str] = Field(default_factory=lambda: ["adaln_proj"])


class TrainingHyperParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    objective: Literal["sft", "flow_dpo"] = "sft"
    dpo_mode: Literal["standard", "low_memory"] | None = None
    dpo_beta: float | None = Field(default=None, gt=0, allow_inf_nan=False, strict=True)
    dpo_timestep_sampling: Literal["uniform", "stratified"] | None = None
    dpo_anchor_ratio: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False, strict=True)
    dpo_mask_ratio: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False, strict=True)
    epochs: int = Field(default=2, ge=1, le=200)
    micro_batch_size: StrictInt = 1
    gradient_accumulation_steps: StrictInt = Field(default=8, ge=1, le=256)
    learning_rate: float = Field(default=4e-5, gt=0, le=1e-1)
    lr_scheduler: Literal["cosine", "constant_with_warmup", "constant"] = "cosine"
    warmup_ratio: float = Field(default=0.05, ge=0.0, le=0.5)
    optimizer: Literal["adamw8bit", "adamw"] = "adamw8bit"
    weight_decay: float = Field(default=0.01, ge=0.0, le=1.0)
    caption_dropout: float = Field(default=0.08, ge=0.0, le=0.5)
    save_every_steps: int = Field(default=250, ge=1)
    eval_every_steps: int = Field(default=250, ge=1)
    keep_last_snapshots: int = Field(default=2, ge=1, le=5)
    max_grad_norm: float = Field(default=1.0, gt=0)
    loss_ema_beta: float = Field(default=0.9, ge=0.0, lt=1.0)
    timestep_weighting: str = Field(default="pdd_balanced", min_length=1)
    training_adapter_strength: float = Field(default=1.0, gt=0.0, le=2.0)
    seed: int = Field(default=42, ge=0)

    @model_serializer(mode="wrap")
    def _training_payload(self, handler) -> dict:
        # Keep original run-spec hashes for SFT and existing DPO snapshots.
        data = handler(self)
        if self.dpo_timestep_sampling in (None, "uniform"):
            data.pop("dpo_timestep_sampling", None)
        if not self.dpo_anchor_ratio:
            data.pop("dpo_anchor_ratio", None)
        if self.dpo_mask_ratio is None:
            data.pop("dpo_mask_ratio", None)
        return data

    @model_validator(mode="after")
    def validate_objective(self) -> TrainingHyperParams:
        if self.micro_batch_size not in (1, 2, 4, 8):
            raise ValueError("micro_batch_size must be 1, 2, 4 or 8")
        if self.objective == "sft":
            if any(value is not None for value in (
                self.dpo_beta, self.dpo_mode, self.dpo_timestep_sampling, self.dpo_anchor_ratio,
                self.dpo_mask_ratio,
            )):
                raise ValueError("DPO settings require objective=flow_dpo")
            return self
        if self.micro_batch_size != 1 or self.caption_dropout != 0 or self.timestep_weighting != "uniform":
            raise ValueError("Flow-DPO needs one pair per microbatch, no caption dropout and uniform timesteps")
        self.dpo_beta = self.dpo_beta or 1000.0
        self.dpo_mode = self.dpo_mode or "low_memory"
        return self


class PreferenceSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version_id: str = Field(pattern=r"^pv_[0-9]{8}_[0-9a-f]{8}$")
    group_id: str = Field(min_length=1)
    pair_count: StrictInt = Field(gt=0)
    pairs_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    mask_count: StrictInt | None = Field(default=None, gt=0)
    masks_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    archive_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    dataset_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    cache_key: str = Field(pattern=r"^[0-9a-f]{16}$")
    reference_checkpoint_id: str = Field(min_length=1)
    reference_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    reference_source_path: str = Field(min_length=1)

    @model_serializer(mode="wrap")
    def _preference_payload(self, handler) -> dict:
        data = handler(self)
        if self.mask_count is None:
            data.pop("mask_count", None)
            data.pop("masks_sha256", None)
        return data

    @model_validator(mode="after")
    def check_masks(self) -> PreferenceSpec:
        masked = self.group_id.startswith("md_")
        if (masked != (self.mask_count is not None) or masked != (self.masks_sha256 is not None)
                or masked and (not re.fullmatch(r"md_[0-9]{8}_[0-9a-f]{8}", self.group_id)
                               or self.mask_count > self.pair_count)):
            raise ValueError("Mask DPO requires a valid collection ID, mask count and archive digest")
        return self


_PromptIndex = Annotated[str, Field(pattern=r"^(0|[1-9][0-9]{0,3})$")]
_Axis = Annotated[StrictInt, Field(ge=256, le=8192)]
PromptSizes = Annotated[dict[_PromptIndex, tuple[_Axis, _Axis]], Field(max_length=4096)]


class ValidationSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    parallel_generation: bool = False
    val_cache_id: str | None = None
    image_conditioning: dict[str, Any] | None = None
    steps: int = Field(default=6, ge=1, le=100)
    cfg_scale: float = Field(default=1.0, ge=0.0, le=20.0)
    negative_prompt: str | None = Field(default=None, max_length=4000)
    width: int = Field(default=1920, ge=256)
    height: int = Field(default=1088, ge=256)
    prompt_sizes: PromptSizes | None = None
    eval_at_step_zero: bool = True

    @property
    def uses_rounds(self) -> bool:
        return self.enabled and (self.parallel_generation or self.image_conditioning is not None)

    @model_serializer(mode="wrap")
    def _payload(self, handler) -> dict:
        data = handler(self)
        if self.image_conditioning is None:
            data.pop("image_conditioning", None)
        if not self.prompt_sizes:
            data.pop("prompt_sizes", None)
        return data

    @model_validator(mode="after")
    def check_val_cache(self) -> ValidationSpec:
        if self.prompt_sizes and (not self.enabled or self.image_conditioning or not (self.val_cache_id or "").startswith("vc2_")):
            raise ValueError("Per-prompt sizes require a text validation manifest")
        if self.enabled and not self.val_cache_id:
            raise ValueError("validation.val_cache_id is required when validation.enabled is true")
        if self.image_conditioning is not None:
            if not self.enabled or not re.fullmatch("vc2_[0-9a-f]{24}", self.val_cache_id or ""):
                raise ValueError("Training image validation requires a v2 validation cache")
            if self.image_conditioning != {
                "version": 1, "width": self.width, "height": self.height,
                "negative_prompt": (self.negative_prompt or "") if self.cfg_scale > 1 else None,
            }:
                raise ValueError("Training validation dimensions or negative condition changed")
        return self


class RuntimeSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trainer_image: TrainerImageRef
    pg_timeout_seconds: int = Field(default=1800, ge=60, le=7200)
    progress_stall_timeout_seconds: int = Field(default=2400, ge=120, le=14400)
    callback_url: str = Field(min_length=1)
    callback_token: str = ""


class TrainJobSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str = Field(min_length=1)
    backend_id: str = Field(min_length=1)
    model_profile_id: str = Field(min_length=1)
    target_nodes: list[str] = Field(min_length=1)
    dataset_id: str = Field(min_length=1)
    train_cache_id: str = Field(min_length=1)
    model_revision_sha256: str | None = None
    cache_schema_version: str | None = None
    train_cache_key: str | None = None
    feature_version: str | None = None
    dataset_manifest_sha256: str | None = None
    resolution_profile: ResolutionProfileSpec | None = None
    train_cache_item_count: StrictInt | None = Field(default=None, gt=0)
    upstream_commit: str | None = None
    init_checkpoint_id: str | None = None
    init_checkpoint_sha256: str | None = None
    init_checkpoint_source_path: str | None = None
    model_weights: ModelWeightsSpec
    lora: LoraHyperParams = Field(default_factory=LoraHyperParams)
    training: TrainingHyperParams = Field(default_factory=TrainingHyperParams)
    preference: PreferenceSpec | None = None
    validation: ValidationSpec = Field(default_factory=lambda: ValidationSpec(enabled=False))
    runtime: RuntimeSpec
    retry_count: int = Field(default=0, ge=0)
    resume_mode: Literal["none", "exact_state", "weights_only"] = "none"
    resume_from_step: int | None = Field(default=None, ge=0)

    @property
    def batch_plan_samples(self) -> int | None:
        """Versioned caches count images. An optimizer sample may consume a pair."""
        if not self.feature_version:
            return None
        return self.preference.pair_count if self.preference else self.train_cache_item_count

    def model_identity(self, model: ModelProfile) -> dict[str, Any]:
        """The immutable model and feature binding recorded by profile-aware runners."""
        return {
            "model_id": self.model_weights.model_id,
            "model_profile_id": self.model_profile_id,
            "model_precision": self.model_weights.precision,
            "text_encoder_precision": self.model_weights.text_encoder_precision,
            "image_digest": self.runtime.trainer_image.expected_digest,
            "checkpoint_format": model.capabilities.checkpoint_format,
            "lora": self.lora.model_dump(mode="json"),
            **self.model_dump(include={"model_revision_sha256", "train_cache_key", "cache_schema_version"},
                              exclude_none=True),
        }

    def with_profile_defaults(self, model: ModelProfile) -> TrainJobSpec:
        """Replace provisional v1 defaults only where the caller omitted a field."""
        lora, validation = model.lora, model.validation
        return self.model_copy(update={
            "lora": LoraHyperParams.model_validate({
                "rank": lora.default_rank, "alpha": lora.default_alpha,
                "target_modules": lora.target_modules, "extra_exclude": lora.forbidden_modules,
                **self.lora.model_dump(exclude_unset=True),
            }),
            "validation": ValidationSpec.model_validate({
                "enabled": self.validation.enabled,
                "steps": validation.default_steps, "cfg_scale": validation.default_cfg,
                "width": validation.default_width, "height": validation.default_height,
                **self.validation.model_dump(exclude_unset=True),
            }),
            "training": TrainingHyperParams.model_validate({
                "timestep_weighting": model.capabilities.default_timestep_weighting,
                "learning_rate": model.capabilities.default_learning_rate,
                **({"optimizer": "adamw"} if model.id == "moss_image_base" else {}),
                **self.training.model_dump(exclude_unset=True),
            }),
        })

    @model_validator(mode="after")
    def keep_single_node_timeouts(self) -> TrainJobSpec:
        pref = self.preference
        if (self.training.objective == "flow_dpo") != (pref is not None):
            raise ValueError("Only Flow-DPO jobs require a preference version")
        if pref is not None:
            if (pref.mask_count is not None) != (self.training.dpo_mask_ratio is not None):
                raise ValueError("dpo_mask_ratio is required exclusively for Mask DPO collections")
            if self.model_weights.precision != "bf16" or self.lora.layer_range is not None:
                raise ValueError("Flow-DPO requires BF16 without a layer range")
            if len(set(self.target_nodes)) != len(self.target_nodes) or len(self.target_nodes) > 2:
                raise ValueError("Flow-DPO requires one or two distinct nodes")
            if pref.pair_count < len(self.target_nodes) * self.training.gradient_accumulation_steps:
                raise ValueError("Not enough preference pairs for one complete optimizer step")
            if self.resume_mode == "none" and (
                self.init_checkpoint_id != pref.reference_checkpoint_id
                or self.init_checkpoint_sha256 != pref.reference_sha256
            ):
                raise ValueError("New Flow-DPO jobs must start at the frozen reference")
            if self.resume_mode != "exact_state" and not (
                self.init_checkpoint_source_path and self.init_checkpoint_id and self.init_checkpoint_sha256
            ):
                raise ValueError("Missing initial policy checkpoint")
        if len(self.target_nodes) == 1:
            defaults = {"pg_timeout_seconds": 600, "progress_stall_timeout_seconds": 1200}
            self.runtime = self.runtime.model_copy(
                update={k: v for k, v in defaults.items() if k not in self.runtime.model_fields_set}
            )
        return self


MAX_IMAGES_PER_PROMPT = 32
MAX_EVAL_PROMPTS = 4096


class GenerationItem(BaseModel):
    """The dispatch position stays fixed even on a sparse retry."""

    model_config = ConfigDict(extra="forbid")

    generated_image_id: str = Field(pattern=r"^gi_[0-9a-f]{32}([0-9a-f]{32})?$")
    retry_count: StrictInt = Field(ge=0)
    prompt_index: StrictInt = Field(ge=0)
    params: dict[str, Any]

    def cache_index(self, images_per_prompt: int | None, job_id: str | None) -> int:
        """Only a non-batch round omits the count. One candidate still has a group and slot."""
        if images_per_prompt is None:
            return self.prompt_index
        index, ordinal = divmod(self.prompt_index, images_per_prompt)
        source = self.params.get("source")
        if (not isinstance(source, dict) or not job_id or source.get("run_id") != job_id
                or type(source.get("prompt_index")) is not int or source["prompt_index"] != index
                or type(source.get("ordinal")) is not int or source["ordinal"] != ordinal
                or any(not isinstance(source.get(key), str) or not source[key].strip()
                       for key in ("group_id", "prompt_item_id", "candidate_id"))
                or not isinstance(self.params.get("cache_seed"), str)):
            raise ValueError("Batch candidate does not match its run, prompt and slot")
        return index

    def check_prompt(self, text: str, seed: int, *, allow_seed_override: bool,
                     mode: str | None = None, image_sha256s: list[str] | None = None) -> None:
        """The cached prompt stays immutable even when the sampler gets another seed."""
        actual = self.params.get("seed")
        if (not isinstance(actual, str) or not re.fullmatch(r"0|[1-9][0-9]{0,18}", actual)
                or int(actual) >= 2**63):
            raise ValueError("Invalid generation seed")
        if "cache_seed" in self.params and not allow_seed_override:
            raise ValueError("This round cannot override the cached seed")
        if self.params.get("positive_prompt") != text or self.params.get("cache_seed", actual) != str(seed):
            raise ValueError("Incompatible prompt snapshot")
        if (self.params.get("mode") != mode or self.params.get("image_sha256s") != image_sha256s
                or self.params.get("image_conditioning_version") != (1 if mode else None)):
            raise ValueError("Incompatible image validation snapshot")

    def check_settings(self, settings: dict, *, cache_index: int | None = None) -> None:
        # Batch slots use the owning prompt's dimensions, even on sparse retries.
        index = self.prompt_index if cache_index is None else cache_index
        size = (settings.get("prompt_sizes") or {}).get(str(index))
        if size:
            settings = {**settings, "width": size[0], "height": size[1]}
        for key in ("steps", "cfg_scale", "width", "height", "lora_weight"):
            value = self.params.get(key)
            if key in settings and (type(value) not in (int, float) or value != settings[key]):
                raise ValueError(f"Generation snapshot mismatch: {key}")
        negative = self.params.get("negative_prompt")
        if negative is not None and not isinstance(negative, str) or (negative or "") != (settings.get("negative_prompt") or ""):
            raise ValueError("Generation snapshot mismatch: negative_prompt")

    def check_identity(self, *, runtime: dict, source: dict) -> None:
        for section, expected in (("runtime", runtime), ("source", source)):
            actual = self.params.get(section)
            if not isinstance(actual, dict) or any(actual.get(k) != v for k, v in expected.items()):
                raise ValueError(f"Generation {section} does not match the frozen request")


class EvalCheckpoint(BaseModel):
    """Reference an indexed training step. The Master resolves the file locally."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    job_id: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}$")
    step: StrictInt = Field(ge=0, le=2**63 - 1)
    rank: StrictInt = Field(ge=1)
    alpha: float = Field(gt=0, strict=True)
    target_modules: list[str] | None = Field(default=None, min_length=1)

    @model_serializer(mode="wrap")
    def _checkpoint_payload(self, handler) -> dict:
        # Preserve the original checkpoint shape for H3 and previously persisted evaluations.
        data = handler(self)
        if self.target_modules is None:
            data.pop("target_modules", None)
        return data


class EvalJobSpec(BaseModel):
    """An explicit base-only evaluation or one pinned LoRA and a prompt manifest."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    job_id: str = Field(pattern=r"^eval_[a-zA-Z0-9_-]{1,80}$")
    type: Literal["evaluation", "batch"] = "evaluation"
    images_per_prompt: StrictInt = Field(default=1, ge=1, le=MAX_IMAGES_PER_PROMPT)
    backend_id: str = Field(min_length=1)
    model_profile_id: str = Field(min_length=1)
    model_id: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}$")
    model_revision_sha256: str | None = None
    cache_schema_version: str | None = None
    encoder_image_digest: str | None = None
    trainer_image: TrainerImageRef
    val_cache_id: str = Field(pattern=r"^vc2?_[a-zA-Z0-9_-]{1,128}$")
    prompts: list[ValidationPromptItemSpec] = Field(min_length=1, max_length=MAX_EVAL_PROMPTS)
    base_only: bool = Field(default=False, strict=True)
    checkpoint: EvalCheckpoint | None = None
    lora_asset_id: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}$")
    lora_filename: str | None = Field(
        default=None, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*\.safetensors$", max_length=255
    )
    lora_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    lora_weight: float = Field(ge=0, le=1)
    width: int = Field(ge=256, le=4096)
    height: int = Field(ge=256, le=4096)
    prompt_sizes: PromptSizes | None = None
    inference_steps: StrictInt = Field(default=6, ge=1, le=100)
    cfg_scale: float = Field(default=1.0, ge=0.0, le=20.0)
    negative_prompt: str | None = Field(default=None, max_length=4000)
    retry_count: int = Field(default=0, ge=0, le=2**63 - 1, strict=True)
    retry_indices: list[StrictInt] = Field(default_factory=list, max_length=MAX_EVAL_PROMPTS * MAX_IMAGES_PER_PROMPT)
    node_mode: Literal["single", "auto", "dual"] = "single"
    round_id: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,95}$")
    images: list[GenerationItem] = Field(default_factory=list, max_length=MAX_EVAL_PROMPTS * MAX_IMAGES_PER_PROMPT)
    callback_url: str
    callback_token: str = ""

    @model_validator(mode="after")
    def unique_positions(self) -> EvalJobSpec:
        if self.base_only:
            if (self.type != "evaluation" or self.lora_weight != 0 or self.lora_sha256 is not None
                    or self.checkpoint is not None or self.lora_asset_id is not None or self.lora_filename is not None):
                raise ValueError("Base-only evaluation requires zero strength and no LoRA or checkpoint")
        elif self.lora_sha256 is None:
            raise ValueError("LoRA evaluation requires a pinned weight digest")
        elif self.checkpoint is None:
            if not self.lora_asset_id or not self.lora_filename:
                raise ValueError("Published LoRA requires its asset ID and filename")
        elif self.lora_asset_id is not None or self.lora_filename is not None:
            raise ValueError("Select either a training checkpoint or a published LoRA")
        prompts = {p.index: p for p in self.prompts}
        if len(prompts) != len(self.prompts):
            raise ValueError("Duplicate prompt index in evaluation")
        if any(p.mode for p in self.prompts) and (
            not all(p.mode for p in self.prompts) or not self.round_id or not self.val_cache_id.startswith("vc2_")
        ):
            raise ValueError("Image validation requires a complete v2 image round")
        if self.prompt_sizes and (
            not self.round_id or not self.val_cache_id.startswith("vc2_") or any(p.mode for p in self.prompts)
            or any(int(key) not in prompts or max(size) > 4096 for key, size in self.prompt_sizes.items())
        ):
            raise ValueError("Per-prompt sizes must refer to text prompts in the evaluation round")
        count = self.images_per_prompt
        if self.type == "batch":
            if not self.val_cache_id.startswith("vc2_") or not self.round_id:
                raise ValueError("Batch generation requires a v2 prompt cache and a round ID")
        elif count != 1:
            raise ValueError("Ordinary evaluation requires one image per prompt")
        positions = {i * count + ordinal for i in prompts for ordinal in range(count)}
        retry = set(self.retry_indices)
        if bool(self.retry_count) != bool(retry) or len(retry) != len(self.retry_indices) or not retry <= positions:
            raise ValueError("Retry requires a positive count and unique indices from the prompt manifest")
        if any(self.val_cache_id.startswith("vc2_") != bool(p.encoding_key) for p in self.prompts):
            raise ValueError("Only vc2_ manifests require per-prompt encoding_key")
        if bool(self.round_id) != bool(self.images) or (self.node_mode != "single" and not self.round_id):
            raise ValueError("Parallel evaluation requires server-issued image IDs and round ID")
        if self.images:
            if (len({i.generated_image_id for i in self.images}) != len(self.images)
                    or len(self.images) != len(retry or positions)
                    or {i.prompt_index for i in self.images} != (retry or positions)):
                raise ValueError("Generation identities must exactly cover requested positions")
            batch_count = count if self.type == "batch" else None
            for item in self.images:
                prompt = prompts[item.cache_index(batch_count, self.job_id)]
                item.check_prompt(prompt.text, prompt.seed, allow_seed_override=True,
                                  mode=prompt.mode, image_sha256s=prompt.image_sha256s)
                if self.base_only:
                    item.check_identity(
                        runtime={"lora_sha256": None, "checkpoint_id": None},
                        source={"source_type": "base", "base_model_id": self.model_id, "run_id": self.job_id,
                                "lora_asset_id": None, "source_checkpoint_id": None},
                    )
                if item.retry_count != self.retry_count:
                    raise ValueError("Evaluation parameters disagree with the generation snapshot")
                settings = {"width": self.width, "height": self.height, "lora_weight": self.lora_weight,
                            "negative_prompt": self.negative_prompt}
                # Profile-dependent defaults are resolved at the Agent boundary.
                if "inference_steps" in self.model_fields_set:
                    settings["steps"] = self.inference_steps
                if "cfg_scale" in self.model_fields_set:
                    settings["cfg_scale"] = self.cfg_scale
                if self.prompt_sizes:
                    settings["prompt_sizes"] = self.prompt_sizes
                item.check_settings(settings, cache_index=prompt.index)
            if self.type == "batch":
                self._check_candidates()
        return self

    def _check_candidates(self) -> None:
        # Retried slots may cover only a subset of prompts. All still belong
        # to one group, with one stable item ID per prompt and distinct seeds.
        groups: set[str] = set()
        candidates: set[str] = set()
        prompt_ids: dict[int, str] = {}
        seeds: set[tuple[int, str]] = set()
        for image in self.images:
            source = image.params["source"]
            index = source["prompt_index"]
            groups.add(source["group_id"])
            candidates.add(source["candidate_id"])
            if prompt_ids.setdefault(index, source["prompt_item_id"]) != source["prompt_item_id"]:
                raise ValueError("Conflicting item IDs for one batch prompt")
            seeds.add((index, image.params["seed"]))
        if (len(groups) != 1 or len(candidates) != len(self.images) or len(set(prompt_ids.values())) != len(prompt_ids)
                or len(seeds) != len(self.images)):
            raise ValueError("Invalid batch group, duplicate candidate, prompt item or per-prompt seed")


class ResumeJobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    resume_mode: Literal["exact_state", "weights_only"] = "exact_state"
    expected_resume_step: StrictInt | None = Field(default=None, ge=0)
    weights_fallback_checkpoint_path: str | None = None
    weights_fallback_checkpoint_id: str | None = None
    weights_fallback_checkpoint_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class MetricPoint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ts: str
    step: int = Field(ge=0)
    epoch: float = Field(ge=0.0)
    loss: float
    ema_loss: float | None = None
    dpo: dict[str, Any] | None = None
    lr: float
    step_time_sec: float | None = None
    samples_per_sec: float | None = None


class NodeMetricsSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mem_used_gb: float = 0.0
    gpu_util_pct: float = 0.0
    temp_c: float = 0.0


class MetricBatchPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total_steps: int = Field(ge=0)
    eta_seconds: int | None = None
    points: list[MetricPoint] = Field(min_length=1)
    nodes: dict[str, NodeMetricsSnapshot] = Field(default_factory=dict)


CallbackEventType = Literal[
    "stage_changed",
    "sync_progress",
    "precache_progress",
    "feature_cache_ready",
    "metric_batch",
    "checkpoint_saved",
    "resume_state_saved",
    "validation_samples",
    "eval_sample",
    "job_finished",
]


class CallbackEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_id: str = Field(default_factory=lambda: f"evt_{uuid4().hex[:16]}")
    seq: int = Field(ge=1)
    job_id: str
    run_token: str
    timestamp: str = Field(default_factory=utc_now_iso)
    type: CallbackEventType
    payload: dict[str, Any]


# ---------------------------------------------------------------------------
# Link B: Master <-> Worker protocol models
# ---------------------------------------------------------------------------


class HardwareTelemetry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mem_total_gb: float = 0.0
    mem_available_gb: float = 0.0
    mem_page_cache_gb: float = 0.0
    gpu_util_pct: float = 0.0
    gpu_temp_c: float = 0.0
    disk_free_gb: float = 0.0
    rdma_link_up: bool = False
    rdma_speed_gbps: int = 0
    ib_devices: list[str] = Field(default_factory=list)


class NodeInventory(BaseModel):
    model_config = ConfigDict(extra="forbid")

    docker_images: dict[str, str] = Field(default_factory=dict)
    models: dict[str, str] = Field(default_factory=dict)
    datasets: dict[str, str] = Field(default_factory=dict)
    caches: list[str] = Field(default_factory=list)


class ActiveTaskState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_token: str
    container_id: str | None = None
    state: Literal["starting", "running", "stopping", "exited"] = "running"


class WorkerHeartbeat(BaseModel):
    model_config = ConfigDict(extra="forbid")

    node_id: str
    agent_version: str = "0.1.0"
    rdma_ip: str
    rdma_ifname: str
    worker_api_url: str
    rsync_port: int = 8730
    timestamp: str = Field(default_factory=utc_now_iso)
    hardware: HardwareTelemetry
    inventory: NodeInventory = Field(default_factory=NodeInventory)
    active_task: ActiveTaskState | None = None


class LeaseDirective(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_token: str | None = None
    action: Literal["renew", "abort", "none"] = "none"
    lease_ttl_sec: int = 45


class HeartbeatResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    server_time: str = Field(default_factory=utc_now_iso)
    lease: LeaseDirective = Field(default_factory=LeaseDirective)


class PreflightRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_token: str
    required_image_ref: str
    expected_image_digest: str
    min_available_mem_gb: float = 105.0
    min_disk_free_gb: float = 120.0
    require_rdma: bool = True
    master_rdma_ip: str = "10.0.0.10"


class PreflightCheckItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    ok: bool
    detail: str


class PreflightResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    node_id: str
    ok: bool
    needs_image_pull: bool = False
    checks: list[PreflightCheckItem] = Field(default_factory=list)


class ImagePullRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    image_ref: str
    expected_digest: str


class ImagePullResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    image_ref: str
    actual_digest: str
    matched: bool


class SyncPullRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_token: str
    scope: Literal["model", "dataset", "cache_shard", "job_init", "resume_state", "generation_input"]
    rsync_source: str
    target_dir: str
    expected_manifest_sha256: str | None = None
    delete_extraneous: bool = False
    verify_manifest: bool = True
    write_verified_marker: bool = True
    exclude_patterns: list[str] = Field(default_factory=list)


class PrepareDatasetViewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
    backend_id: str = "diffsynth_studio"
    num_shards: int = Field(default=2, ge=1, le=16)


class PrepareDatasetViewResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    sample_count: int
    csv_sha256: list[str]


class PrecacheShardRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    feature_cache_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
    rank: int = Field(ge=0, lt=16)
    expected_count: int = Field(ge=0)
    verify: bool = False
    # Only versioned training features have per-file receipts.
    cache_key: str | None = Field(default=None, pattern=r"^[0-9a-f]{16}$")


class PrecacheShardStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")

    completed: int = Field(ge=0)
    valid_indices: list[int] | None = None
    invalid_indices: list[int] = Field(default_factory=list)
    unexpected_count: int = Field(default=0, ge=0)
    empty_prompt_ready: bool = False


class TrainingAssetsRequest(BaseModel):
    """Expected identity and sample count of a merged, versioned training cache."""

    model_config = ConfigDict(extra="forbid")

    model_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
    model_profile_id: str
    model_revision_sha256: str = Field(min_length=1)
    train_cache_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
    train_cache_key: str = Field(pattern=r"^[0-9a-f]{16}$")
    train_cache_item_count: StrictInt = Field(gt=0)
    feature_version: str = Field(min_length=1)
    dataset_purpose: Literal["sft", "preference"] = "sft"

    @classmethod
    def from_job(cls, spec: TrainJobSpec) -> TrainingAssetsRequest:
        return cls(model_id=spec.model_weights.model_id,
                   dataset_purpose="preference" if spec.preference else "sft",
                   **spec.model_dump(include=set(cls.model_fields) - {"model_id", "dataset_purpose"}))


class TrainingAssetsStatus(BaseModel):
    model_error: str | None = None
    cache_error: str | None = None
    cache_fingerprint: str | None = None
    model_fingerprint: str | None = None


class NodeCacheDeleteResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    node_id: str
    ok: bool
    existed: bool = False
    freed_bytes: int = 0
    error: str | None = None


class CacheDeleteResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cache_id: str
    cache_type: Literal["train_feature", "val_prompt"]
    evicted_keys: list[str] = Field(default_factory=list)
    deleted_nodes: list[str] = Field(default_factory=list)
    failed_nodes: dict[str, str] = Field(default_factory=dict)
    total_freed_bytes: int = 0
    results: list[NodeCacheDeleteResult] = Field(default_factory=list)


class JobDeleteResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    deleted_nodes: list[str] = Field(default_factory=list)
    failed_nodes: dict[str, str] = Field(default_factory=dict)
    total_freed_bytes: int = 0
    results: list[NodeCacheDeleteResult] = Field(default_factory=list)


class WorkerImageRemoveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    image_ref: str
    expected_digest: str = ""


class NodeImageDeleteResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    node_id: str
    ok: bool
    existed: bool = False
    detail: str = ""
    error: str | None = None


class ImageDeleteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    image_ref: str
    image_digest: str = ""
    delete_from_registry: bool = True
    run_gc: bool = True
    target_nodes: list[str] = Field(default_factory=list)


class ImageDeleteResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    image_ref: str
    image_digest: str = ""
    registry_deleted: bool = False
    registry_status: str = "skipped"
    registry_error: str | None = None
    registry_job_id: str | None = None
    gc_ran: bool = False
    gc_status: str = "skipped"
    gc_error: str | None = None
    gc_detail: str = ""
    deleted_nodes: list[str] = Field(default_factory=list)
    failed_nodes: dict[str, str] = Field(default_factory=dict)
    results: list[NodeImageDeleteResult] = Field(default_factory=list)


class SyncStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sync_id: str
    scope: str
    status: Literal["running", "succeeded", "failed"]
    bytes_transferred: int = 0
    bytes_total: int = 0
    speed_mbps: float = 0.0
    error: str | None = None


class ContainerLaunchSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    container_name: str
    image_ref: str
    entrypoint: str | None = None
    env: dict[str, str] = Field(default_factory=dict)
    volumes: list[str] = Field(default_factory=list)
    command: list[str] = Field(default_factory=list)
    memory_limit_gb: float = 116.0
    use_gpus: bool = True
    use_host_network: bool = True
    use_host_ipc: bool = True
    pass_infiniband: bool = True
    log_file: str | None = None
    ensure_dirs: list[str] = Field(default_factory=list)
    staged_files: dict[str, str] = Field(default_factory=dict)


class ContainerStartRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_token: str
    stage: str
    docker_spec: ContainerLaunchSpec


ExitClassification = Literal[
    "running",
    "succeeded",
    "oom_killed",
    "cancelled",
    "peer_failed",
    "heartbeat_timeout",
    "lease_expired",
    "stall_timeout",
    "container_killed_externally",
    "train_error",
]


class ContainerStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")

    container_id: str
    container_name: str
    run_token: str
    state: Literal["created", "running", "exited", "missing"]
    exit_code: int | None = None
    oom_killed: bool = False
    stop_requested: bool = False
    stop_reason: str | None = None
    classification: ExitClassification = "running"
    tail_logs: str = ""


class ContainerStopRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_token: str
    timeout_sec: int = Field(default=15, ge=1, le=120)
    reason: str = "user_cancel"


class ContainerCleanupRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_token: str | None = None
    active_run_tokens: list[str] = Field(default_factory=list)
