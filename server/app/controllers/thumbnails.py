import hashlib

from fastapi import APIRouter, Depends, HTTPException, Request, Response

from ..services.thumbnails import ThumbnailService
from .dependencies import require_auth

router = APIRouter(prefix="/thumbnails", tags=["图片缩略图"], dependencies=[Depends(require_auth)])


@router.get("/{file_sha256}.webp", response_class=Response)
async def get_thumbnail(file_sha256: str, request: Request) -> Response:
    service: ThumbnailService = request.app.state.thumbnails
    data = await service.get(file_sha256.lower())
    if data is None:
        raise HTTPException(404, "缩略图不可用", headers={"Cache-Control": "no-store"})
    etag = f'"{hashlib.sha256(data).hexdigest()}"'
    headers = {"Cache-Control": "private, no-cache", "ETag": etag}
    candidates = request.headers.get("if-none-match", "").split(",")
    if any(value.strip().removeprefix("W/") in ("*", etag) for value in candidates):
        return Response(status_code=304, headers=headers)
    return Response(content=data, media_type="image/webp", headers=headers)
