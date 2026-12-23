from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ArchitectureSpec(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: str
    resolution_multiple: int = Field(ge=8)
    vae_scale_factor: int = Field(gt=0)
    latent_channels: int = Field(gt=0)
    supports_distilled_training: bool = False
    requires_pdd_fused_heads: bool = False


class ComponentsSpec(BaseModel):
    model_config = ConfigDict(extra="allow")

    dit_subpath: str = "transformer"
    text_encoder_subpath: str = "text_encoder"
    vae_subpath: str = "vae"
    pdd_fused_heads_subpath: str | None = None
    pdd_config_subpath: str | None = None
    text_encoder_type: str = Field(min_length=1)
    text_encoder_hidden_layer: int | None = None


class LoraDefaultsSpec(BaseModel):
    model_config = ConfigDict(extra="allow")

    default_rank: int = Field(ge=4, le=256)
    default_alpha: float = Field(gt=0, allow_inf_nan=False)
    target_modules: list[str] = Field(min_length=1)
    forbidden_modules: list[str] = Field(default_factory=list)


class ValidationDefaultsSpec(BaseModel):
    model_config = ConfigDict(extra="allow")

    default_steps: int = Field(ge=1, le=100)
    default_cfg: float = Field(ge=0.0, le=20.0)
    default_width: int = Field(ge=256, le=4096)
    default_height: int = Field(ge=256, le=4096)


class MemorySpec(BaseModel):
    model_config = ConfigDict(extra="allow")

    min_available_gb: float = Field(gt=0, allow_inf_nan=False)
    precache_peak_gb: float = Field(gt=0, allow_inf_nan=False)
    dit_bf16_peak_gb: float | None = None
    dit_fp8_peak_gb: float | None = None


class ComfyUILoraFormatSpec(BaseModel):
    model_config = ConfigDict(extra="allow")

    key_prefix: str
    strip_prefixes: list[str] = Field(default_factory=lambda: ["pipe.dit.", "transformer.", "base_model.model."])
    down_suffix: str = "lora_down.weight"
    up_suffix: str = "lora_up.weight"
    alpha_suffix: str = "alpha"
    write_alpha_tensors: bool = True


class ModelCapabilities(BaseModel):
    """Static upper bounds. Runtime image checks may narrow these, never widen them."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    tasks: list[Literal["precache_train", "precache_val", "train_dit", "evaluation", "batch"]]
    required_components: list[str] = Field(min_length=1)
    objectives: list[Literal["sft", "flow_dpo"]] = Field(default_factory=lambda: ["sft"])
    model_precisions: list[Literal["bf16", "fp8"]] = Field(default_factory=lambda: ["bf16"])
    text_encoder_precisions: list[Literal["bf16", "fp8", "int8"]] = Field(default_factory=lambda: ["bf16"])
    micro_batch_sizes: list[Literal[1, 2, 4, 8]] = Field(default_factory=lambda: [1])
    timestep_weightings: list[str] = Field(min_length=1)
    default_timestep_weighting: str
    default_learning_rate: float = Field(gt=0, le=0.1)
    training_adapter: bool = False
    custom_target_modules: bool = False
    parallel_generation: bool = False
    parallel_steps: list[int] = Field(default_factory=list)
    cfg_scale: list[float] = Field(default_factory=lambda: [1.0])
    cfg_scale_range: tuple[float, float] | None = None
    negative_prompt: bool = False
    feature_version: str | None = Field(default=None, min_length=1)
    encoding_version: str = Field(min_length=1)
    checkpoint_format: str = Field(min_length=1)

    def accepts_cfg(self, value: float) -> bool:
        if self.cfg_scale_range is not None:
            low, high = self.cfg_scale_range
            return low <= value <= high
        return value in self.cfg_scale


class ModelProfile(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    display_name: str
    family: str
    compatible_backends: list[str] = Field(min_length=1)
    # Host-only allowlist. A runtime label cannot claim compatibility by itself.
    compatible_encoder_digests: list[str] = Field(default_factory=list)
    capabilities: ModelCapabilities
    architecture: ArchitectureSpec
    components: ComponentsSpec
    lora: LoraDefaultsSpec
    validation: ValidationDefaultsSpec
    memory: MemorySpec
    comfyui_lora_format: ComfyUILoraFormatSpec
    resolution_presets: list[dict[str, Any]] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_defaults(self) -> ModelProfile:
        caps = self.capabilities
        if (not caps.tasks or caps.default_timestep_weighting not in caps.timestep_weightings
                or self.validation.default_width % self.architecture.resolution_multiple
                or self.validation.default_height % self.architecture.resolution_multiple
                or not caps.accepts_cfg(self.validation.default_cfg) or 1 not in caps.micro_batch_sizes):
            raise ValueError(f"Inconsistent defaults in profile {self.id}")
        if not self.lora.target_modules or set(self.lora.target_modules).intersection(self.lora.forbidden_modules):
            raise ValueError(f"Invalid LoRA target modules in profile {self.id}")
        return self

    @classmethod
    def from_toml(cls, path: Path) -> ModelProfile:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
        return cls.model_validate(raw)

    def to_discovery_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "display_name": self.display_name,
            "family": self.family,
            "compatible_backends": self.compatible_backends,
            "resolution_presets": self.resolution_presets,
            "capabilities": {
                **self.capabilities.model_dump(
                    exclude={"default_timestep_weighting", "default_learning_rate"}, exclude_none=True,
                ),
                "resolution_multiple": self.architecture.resolution_multiple,
            },
            "defaults": {
                "learning_rate": self.capabilities.default_learning_rate,
                "timestep_weighting": self.capabilities.default_timestep_weighting,
                "lora_rank": self.lora.default_rank,
                "lora_alpha": self.lora.default_alpha,
                "target_modules": self.lora.target_modules,
                "forbidden_modules": self.lora.forbidden_modules,
                "validation_steps": self.validation.default_steps,
                "validation_cfg": self.validation.default_cfg,
                "validation_width": self.validation.default_width,
                "validation_height": self.validation.default_height,
                "min_available_gb": self.memory.min_available_gb,
            },
            "comfyui_lora_format": self.comfyui_lora_format.model_dump(),
        }
