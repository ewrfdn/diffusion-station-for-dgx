from typing import Annotated

from fastapi import APIRouter, Depends, Query
from fastapi.responses import FileResponse

from ..schemas.directories import DirectoryKind, DirectoryListing, FileFilter
from .dependencies import Directories, require_auth

router = APIRouter(prefix="/directories", tags=["directories"], dependencies=[Depends(require_auth)])
files_router = APIRouter(prefix="/files", tags=["files"], dependencies=[Depends(require_auth)])


@router.get("", response_model=DirectoryListing)
def list_directories(
    service: Directories,
    kind: DirectoryKind,
    path: str | None = None,
    files: FileFilter | None = None,
) -> dict:
    return service.browse(kind, path, files=files)


@files_router.get("/preview", response_class=FileResponse)
def preview_file(
    service: Directories,
    path: Annotated[str, Query(min_length=1)],
) -> FileResponse:
    resolved, mime = service.resolve_image_file(path)
    return FileResponse(resolved, media_type=mime, headers={"Cache-Control": "private, no-cache"})
