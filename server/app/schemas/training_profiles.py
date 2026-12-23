"""Training capabilities and defaults exposed by the Agent's discovery endpoint."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ProfileDefaults(BaseModel):
    lora_rank: int
    lora_alpha: float
    target_modules: list[str]
    forbidden_modules: list[str]
    learning_rate: float
    timestep_weighting: str
    validation_steps: int
    validation_cfg: float
    validation_width: int
    validation_height: int


class ProfileCapabilities(BaseModel):
    tasks: list[str]
    objectives: list[str]
    model_precisions: list[str]
    text_encoder_precisions: list[str]
    micro_batch_sizes: list[int]
    timestep_weightings: list[str]
    resolution_multiple: int = Field(gt=0)
    custom_target_modules: bool = False
    training_adapter: bool = False
    parallel_generation: bool = False
    parallel_steps: list[int] = Field(default_factory=list)
    cfg_scale: list[float]
    cfg_scale_range: tuple[float, float] | None = None
    negative_prompt: bool = False
    encoding_version: str = Field(min_length=1)
    feature_version: str | None = Field(default=None, min_length=1)
    checkpoint_format: str = Field(min_length=1)


class TrainingProfile(BaseModel):
    id: str
    compatible_backends: list[str]
    defaults: ProfileDefaults
    capabilities: ProfileCapabilities
    resolution_presets: list[dict[str, Any]] = Field(default_factory=list)
    comfyui_lora_format: dict[str, Any] | None = None
