from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from ..services.errors import ServiceError
from .dependencies import LoraAssets, TrainAgent, TrainingRepo, require_auth


router = APIRouter(prefix="/loras", tags=["loras"], dependencies=[Depends(require_auth)])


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


@router.get("/jobs/{job_id}/checkpoints")
def list_job_checkpoints(job_id: str, repo: TrainingRepo) -> dict[str, Any]:
    return {"items": repo.list_checkpoints(job_id)}


@router.post("/jobs/{job_id}/checkpoints/prune")
def prune_job_checkpoints(job_id: str, body: PruneCheckpointsRequest, service: LoraAssets) -> dict[str, Any]:
    return service.prune_unselected_checkpoints(job_id, keep_checkpoint_ids=body.keep_checkpoint_ids)


@router.get("/jobs/{job_id}/samples")
def list_job_samples_matrix(job_id: str, repo: TrainingRepo) -> dict[str, Any]:
    samples = repo.list_samples(job_id)
    steps = sorted({int(s["step"]) for s in samples})
    prompts_by_idx: dict[int, str] = {}
    for s in samples:
        prompts_by_idx.setdefault(int(s["prompt_index"]), s["prompt_text"])
    prompts = [{"prompt_index": idx, "prompt_text": text} for idx, text in sorted(prompts_by_idx.items())]
    return {"steps": steps, "prompts": prompts, "items": samples}


@router.get("/samples/{sample_id}/image")
def get_sample_image(sample_id: str, repo: TrainingRepo) -> FileResponse:
    sample = repo.get_sample(sample_id)
    if not sample:
        raise ServiceError(404, "采样图不存在")
    path = Path(sample["image_path"])
    if not path.is_file():
        raise ServiceError(404, "采样图文件已不存在")
    return FileResponse(path)


@router.get("/assets")
def list_lora_assets(repo: TrainingRepo, status: str | None = None) -> dict[str, Any]:
    return {"items": repo.list_lora_assets(status=status)}


@router.post("/assets/publish", status_code=201)
def publish_lora_asset(
    body: PublishLoraRequest,
    service: LoraAssets,
    repo: TrainingRepo,
    agent: TrainAgent,
) -> dict[str, Any]:
    ckpt = repo.get_checkpoint(body.checkpoint_id)
    comfyui_format: dict[str, Any] | None = None
    if ckpt:
        job = repo.get_train_job(ckpt["job_id"])
        if job:
            plugins = agent.get_plugins()
            for m in plugins.get("models", []):
                if m.get("id") == job["model_profile_id"]:
                    comfyui_format = m.get("comfyui_lora_format")
                    break

    return service.publish_from_checkpoint(
        checkpoint_id=body.checkpoint_id,
        name=body.name.strip(),
        version=body.version.strip(),
        trigger_word=body.trigger_word,
        recommended_weight=body.recommended_weight,
        cover_sample_id=body.cover_sample_id,
        tags=body.tags,
        notes=body.notes,
        link_to_comfyui=body.link_to_comfyui,
        comfyui_format_spec=comfyui_format,
    )


@router.patch("/assets/{asset_id}")
def update_lora_asset(asset_id: str, body: UpdateLoraAssetRequest, repo: TrainingRepo) -> dict[str, Any]:
    updates = body.model_dump(exclude_none=True)
    updated = repo.update_lora_asset(asset_id, updates)
    if not updated:
        raise ServiceError(404, "LoRA 资产不存在")
    return updated


@router.post("/assets/{asset_id}/comfyui-link")
def toggle_comfyui_link(asset_id: str, body: ToggleComfyUILinkRequest, service: LoraAssets) -> dict[str, Any]:
    return service.toggle_comfyui_link(asset_id, enable=body.enable)


@router.get("/assets/{asset_id}/download")
def download_lora_asset(asset_id: str, repo: TrainingRepo) -> FileResponse:
    asset = repo.get_lora_asset(asset_id)
    if not asset:
        raise ServiceError(404, "LoRA 资产不存在")
    path = Path(asset["file_path"])
    if not path.is_file():
        raise ServiceError(404, "LoRA 权重文件已缺失")
    return FileResponse(path, filename=path.name, media_type="application/octet-stream")
