from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field


class PublishLoraRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    checkpoint_id: str
    name: Annotated[str, Field(min_length=1, max_length=120)]
    version: Annotated[str, Field(min_length=1, max_length=40)] = "v1"
    trigger_word: str | None = None
    recommended_weight: float = Field(default=0.85, ge=0.0, le=2.0)
    cover_sample_id: str | None = None
    tags: list[str] = Field(default_factory=list)
    notes: str = ""
    link_to_comfyui: bool = False


class UpdateLoraAssetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = None
    version: str | None = None
    trigger_word: str | None = None
    recommended_weight: float | None = Field(default=None, ge=0.0, le=2.0)
    cover_sample_id: str | None = None
    tags: list[str] | None = None
    notes: str | None = None
    status: Literal["active", "archived"] | None = None


class ToggleComfyUILinkRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enable: bool


class PruneCheckpointsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    keep_checkpoint_ids: list[str] = Field(default_factory=list)
