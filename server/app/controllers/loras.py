from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import FileResponse

from ..schemas.loras import (
    PruneCheckpointsRequest,
    PublishLoraRequest,
    ToggleComfyUILinkRequest,
    UpdateLoraAssetRequest,
)
from ..utils.errors import ServiceError
from .dependencies import LoraAssets, TrainAgent, Training, require_auth
from .images import get_image

router = APIRouter(prefix="/loras", tags=["loras"], dependencies=[Depends(require_auth)])


@router.get("/jobs/{job_id}/checkpoints")
def list_job_checkpoints(job_id: str, training: Training) -> dict[str, Any]:
    return {"items": training.lora_checkpoints.list(job_id)}


@router.post("/jobs/{job_id}/checkpoints/prune")
def prune_job_checkpoints(job_id: str, body: PruneCheckpointsRequest, service: LoraAssets) -> dict[str, Any]:
    return service.prune_unselected_checkpoints(job_id, keep_checkpoint_ids=body.keep_checkpoint_ids)


@router.get("/jobs/{job_id}/samples")
def list_job_samples_matrix(job_id: str, training: Training) -> dict[str, Any]:
    samples = training.lora_samples.list(job_id)
    steps = sorted({int(s["step"]) for s in samples})
    prompts_by_idx: dict[int, str] = {}
    for s in samples:
        prompts_by_idx.setdefault(int(s["prompt_index"]), s["prompt_text"])
    prompts = [{"prompt_index": idx, "prompt_text": text} for idx, text in sorted(prompts_by_idx.items())]
    return {"steps": steps, "prompts": prompts, "items": samples}


@router.get("/samples/{sample_id}/image", response_class=Response, deprecated=True)
async def get_sample_image(sample_id: str, request: Request) -> Response:
    return await get_image(request, sample_id, "train_sample")


@router.get("/assets")
def list_lora_assets(training: Training, status: str | None = None) -> dict[str, Any]:
    return {"items": training.lora_assets.list(status=status)}


@router.post("/assets/publish", status_code=201)
def publish_lora_asset(
    body: PublishLoraRequest,
    service: LoraAssets,
    agent: TrainAgent,
) -> dict[str, Any]:
    def resolve_format(model_profile_id: str) -> dict[str, Any] | None:
        for model in agent.get_plugins().get("models", []):
            if model.get("id") == model_profile_id:
                return model.get("comfyui_lora_format")
        return None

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
        resolve_format=resolve_format,
    )


@router.patch("/assets/{asset_id}")
def update_lora_asset(asset_id: str, body: UpdateLoraAssetRequest, training: Training) -> dict[str, Any]:
    updates = body.model_dump(exclude_none=True)
    updated = training.lora_assets.update(asset_id, updates)
    if not updated:
        raise ServiceError.not_found("LoRA 资产")
    return updated


@router.post("/assets/{asset_id}/comfyui-link")
def toggle_comfyui_link(asset_id: str, body: ToggleComfyUILinkRequest, service: LoraAssets) -> dict[str, Any]:
    return service.toggle_comfyui_link(asset_id, enable=body.enable)


@router.get("/assets/{asset_id}/download")
def download_lora_asset(asset_id: str, training: Training) -> FileResponse:
    asset = training.lora_assets.get(asset_id)
    if not asset:
        raise ServiceError.not_found("LoRA 资产")
    path = Path(asset["file_path"])
    if not path.is_file():
        raise ServiceError(404, "LoRA 权重文件已缺失")
    return FileResponse(path, filename=path.name, media_type="application/octet-stream")
