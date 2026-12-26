"""Shared original and thumbnail response contract for authenticated previews."""

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse

from ..schemas.image_cache import ImageResult, ImageType, Variant
from ..schemas.val_prompts import MAX_VAL_PROMPTS
from ..schemas.validation_cases import MAX_INPUTS
from ..services import generated_images
from ..services.image_cache import ImageCacheService
from .dependencies import Training, require_auth

router = APIRouter(prefix="/images", tags=["图片预览"], dependencies=[Depends(require_auth)])
generated_router = APIRouter(
    prefix="/generated-images", tags=["生成记录"], dependencies=[Depends(require_auth)]
)


@generated_router.get("")
def list_generations(
    training: Training,
    offset: int = Query(0, ge=0, le=2**63 - 1),
    limit: int = Query(24, ge=1, le=200),
    origin: Literal["train_sample", "eval_sample", "preference_candidate"] | None = None,
    status: Literal["pending", "running", "succeeded", "failed", "cancelled"] | None = None,
    model_id: str | None = None,
    checkpoint_id: str | None = None,
    file_sha256: str | None = Query(None, pattern="^[0-9a-f]{64}$"),
):
    return generated_images.history(
        training,
        offset=offset,
        limit=limit,
        origin=origin,
        status=status,
        model_id=model_id,
        checkpoint_id=checkpoint_id,
        file_sha256=file_sha256,
    )


def image_response(request: Request, image: ImageResult) -> Response:
    etag = f'"{image.digest}"'
    headers = {"Cache-Control": "private, no-cache", "ETag": etag}
    for header in request.headers.getlist("if-none-match"):
        if any(token.strip().removeprefix("W/") in ("*", etag) for token in header.split(",")):
            return Response(status_code=304, headers=headers)
    if image.thumbnail is not None:
        return Response(content=image.thumbnail, media_type=image.media_type, headers=headers)
    return FileResponse(image.path, media_type=image.media_type, stat_result=image.stat, headers=headers)


@router.get("/{item_id}/inputs/{position}", response_class=Response)
async def get_validation_input(
    request: Request,
    item_id: str,
    position: int,
    kind: Annotated[Literal["validation", "generated", "val_cache"], Query(alias="type")],
    variant: Variant = "original",
    prompt_index: int = Query(0, ge=0, lt=MAX_VAL_PROMPTS),
) -> Response:
    service: ImageCacheService = request.app.state.images
    image = await service.get_input(kind, item_id, position, prompt_index, variant) if 0 <= position < MAX_INPUTS else None
    if image is None:
        raise HTTPException(404, "输入图片不可用", headers={"Cache-Control": "no-store"})
    return image_response(request, image)


@router.get("/{item_id}", response_class=Response)
async def get_image(
    request: Request,
    item_id: str,
    kind: Annotated[ImageType, Query(alias="type")],
    variant: Variant = "original",
    generation_id: str | None = None,
) -> Response:
    service: ImageCacheService = request.app.state.images
    image = await service.get(kind, item_id, variant)
    if image is None or (generation_id is not None and image.generated_image_id != generation_id):
        raise HTTPException(404, "图片不可用", headers={"Cache-Control": "no-store"})
    return image_response(request, image)
