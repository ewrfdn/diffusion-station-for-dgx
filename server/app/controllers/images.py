"""Shared original and thumbnail response contract for authenticated previews."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse

from ..models.image_cache import ImageType, Variant
from ..services.image_cache import ImageCacheService, ImageResult
from .dependencies import require_auth

router = APIRouter(prefix="/images", tags=["图片预览"], dependencies=[Depends(require_auth)])


def image_response(request: Request, image: ImageResult) -> Response:
    etag = f'"{image.digest}"'
    headers = {"Cache-Control": "private, no-cache", "ETag": etag}
    for header in request.headers.getlist("if-none-match"):
        if any(token.strip().removeprefix("W/") in ("*", etag) for token in header.split(",")):
            return Response(status_code=304, headers=headers)
    if image.thumbnail is not None:
        return Response(content=image.thumbnail, media_type=image.media_type, headers=headers)
    return FileResponse(image.path, media_type=image.media_type, stat_result=image.stat, headers=headers)


@router.get("/{item_id}", response_class=Response)
async def get_image(
    request: Request,
    item_id: str,
    kind: Annotated[ImageType, Query(alias="type")],
    variant: Variant = "original",
) -> Response:
    service: ImageCacheService = request.app.state.images
    image = await service.get(kind, item_id, variant)
    if image is None:
        raise HTTPException(404, "图片不可用", headers={"Cache-Control": "no-store"})
    return image_response(request, image)
