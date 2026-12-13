from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ArchitectureSpec(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: str
    resolution_multiple: int = 32
    vae_scale_factor: int = 16
    latent_channels: int = 24
    supports_distilled_training: bool = False
    requires_pdd_fused_heads: bool = False


class ComponentsSpec(BaseModel):
    model_config = ConfigDict(extra="allow")

    dit_subpath: str = "transformer"
    text_encoder_subpath: str = "text_encoder"
    vae_subpath: str = "vae"
    pdd_fused_heads_subpath: str | None = None
    pdd_config_subpath: str | None = None
    text_encoder_type: str = "qwen3_vl_32b"
    text_encoder_hidden_layer: int | None = None


class LoraDefaultsSpec(BaseModel):
    model_config = ConfigDict(extra="allow")

    default_rank: int = 64
    default_alpha: float = 32.0
    target_modules: list[str] = Field(default_factory=list)
    forbidden_modules: list[str] = Field(default_factory=list)


class ValidationDefaultsSpec(BaseModel):
    model_config = ConfigDict(extra="allow")

    default_steps: int = 6
    default_cfg: float = 1.0
    default_width: int = 1920
    default_height: int = 1088


class MemorySpec(BaseModel):
    model_config = ConfigDict(extra="allow")

    min_available_gb: float = 105.0
    precache_peak_gb: float = 70.0
    dit_bf16_peak_gb: float = 98.0
    dit_fp8_peak_gb: float = 68.0


class ComfyUILoraFormatSpec(BaseModel):
    model_config = ConfigDict(extra="allow")

    key_prefix: str = "diffusion_model."
    strip_prefixes: list[str] = Field(default_factory=lambda: ["pipe.dit.", "transformer.", "base_model.model."])
    down_suffix: str = "lora_down.weight"
    up_suffix: str = "lora_up.weight"
    alpha_suffix: str = "alpha"
    write_alpha_tensors: bool = True


class ModelProfile(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    display_name: str
    family: str
    compatible_backends: list[str] = Field(default_factory=list)
    architecture: ArchitectureSpec
    components: ComponentsSpec = Field(default_factory=ComponentsSpec)
    lora: LoraDefaultsSpec = Field(default_factory=LoraDefaultsSpec)
    validation: ValidationDefaultsSpec = Field(default_factory=ValidationDefaultsSpec)
    memory: MemorySpec = Field(default_factory=MemorySpec)
    comfyui_lora_format: ComfyUILoraFormatSpec = Field(default_factory=ComfyUILoraFormatSpec)
    resolution_presets: list[dict[str, Any]] = Field(default_factory=list)

    @classmethod
    def from_toml(cls, path: Path) -> "ModelProfile":
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
        return cls.model_validate(raw)

    def to_discovery_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "display_name": self.display_name,
            "family": self.family,
            "compatible_backends": self.compatible_backends,
            "resolution_presets": self.resolution_presets,
            "defaults": {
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
