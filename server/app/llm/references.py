"""Capture and verify the reference images used by a caption task."""

import hashlib
import shutil
from collections.abc import Sequence
from io import BytesIO
from pathlib import Path
from uuid import UUID

import httpx
from PIL import Image, UnidentifiedImageError
from pydantic import HttpUrl, ValidationError

from ..schemas.llm import ReferencePart
from ..schemas.tasks import (
    CaptionParams,
    CaptionReferenceInput,
    CaptionReferenceSnapshot,
)
from ..services.directories import is_staging_directory
from ..utils.errors import ServiceError
from ..utils.paths import is_link
from .images import MAX_REFERENCE_IMAGE_DIM, encode_image_bytes, prepare_image_for_llm

MAX_REFERENCE_BYTES = 10 * 1024 * 1024
REFERENCE_DOWNLOAD_TIMEOUT = httpx.Timeout(30.0, connect=5.0)

ALLOWED_FORMATS: dict[str, tuple[str, str]] = {
    "JPEG": (".jpg", "image/jpeg"),
    "PNG": (".png", "image/png"),
    "WEBP": (".webp", "image/webp"),
    "GIF": (".gif", "image/gif"),
}


def _validate_task_id(task_id: str) -> str:
    try:
        if str(UUID(task_id)) != task_id:
            raise ValueError("invalid uuid")
    except ValueError as error:
        raise ServiceError(400, "无效的任务 ID") from error
    return task_id


def _is_http_url(source: str) -> bool:
    lowered = source.lower()
    return lowered.startswith(("http://", "https://"))


def _read_http_image(index: int, source: str) -> bytes:
    try:
        url = HttpUrl(source)
    except ValidationError:
        raise ServiceError(400, f"参考图 {index} 的 URL 格式无效") from None
    if url.username is not None or url.password is not None:
        raise ServiceError(400, f"参考图 {index} 的 URL 不能包含认证凭据")

    try:
        with (
            httpx.Client(timeout=REFERENCE_DOWNLOAD_TIMEOUT, follow_redirects=False) as client,
            client.stream("GET", str(url)) as response,
        ):
            if response.status_code >= 300:
                raise ServiceError(400, f"参考图 {index} 下载失败：HTTP {response.status_code}")
            content_length = response.headers.get("Content-Length")
            if content_length and content_length.isdigit() and int(content_length) > MAX_REFERENCE_BYTES:
                raise ServiceError(400, f"参考图 {index} 超过 10MB 大小限制")
            chunks: list[bytes] = []
            total = 0
            for chunk in response.iter_bytes():
                total += len(chunk)
                if total > MAX_REFERENCE_BYTES:
                    raise ServiceError(400, f"参考图 {index} 超过 10MB 大小限制")
                chunks.append(chunk)
            return b"".join(chunks)
    except ServiceError:
        raise
    except httpx.TimeoutException:
        raise ServiceError(400, f"参考图 {index} 下载超时") from None
    except (httpx.RequestError, httpx.InvalidURL) as error:
        raise ServiceError(400, f"参考图 {index} 下载失败：{error}") from None


def _read_local_image(index: int, source: str) -> bytes:
    candidate = Path(source)
    if not candidate.is_absolute():
        raise ServiceError(400, f"参考图 {index} 必须是服务器上的绝对路径或 http/https URL")
    try:
        if is_link(candidate):
            raise ServiceError(400, f"参考图 {index} 不能使用符号链接")
        resolved = candidate.resolve(strict=True)
        if any(map(is_staging_directory, resolved.parts)):
            raise ServiceError(403, f"参考图 {index} 不能指向任务临时目录")
        if not resolved.is_file():
            raise ServiceError(400, f"参考图 {index} 不是有效的文件")
        size = resolved.stat().st_size
        if size == 0:
            raise ServiceError(400, f"参考图 {index} 文件为空")
        if size > MAX_REFERENCE_BYTES:
            raise ServiceError(400, f"参考图 {index} 超过 10MB 大小限制")
        return resolved.read_bytes()
    except ServiceError:
        raise
    except FileNotFoundError:
        raise ServiceError(404, f"参考图 {index} 不存在") from None
    except PermissionError:
        raise ServiceError(403, f"服务没有读取参考图 {index} 的权限") from None
    except (OSError, RuntimeError) as error:
        raise ServiceError(400, f"无法读取参考图 {index}：{error}") from None


def _inspect_image_bytes(index: int, raw: bytes) -> tuple[str, str]:
    try:
        with Image.open(BytesIO(raw)) as image:
            fmt = (image.format or "").upper()
            image.verify()
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise ServiceError(400, f"参考图 {index} 不是有效的图片文件") from None
    info = ALLOWED_FORMATS.get(fmt)
    if info is None:
        raise ServiceError(400, f"参考图 {index} 仅支持 JPEG、PNG、WEBP 或 GIF 格式")
    return info


def snapshot_references(
    references_root: Path,
    task_id: str,
    references: Sequence[CaptionReferenceInput],
) -> list[CaptionReferenceSnapshot]:
    _validate_task_id(task_id)
    if not references:
        return []

    task_dir = references_root / task_id
    task_dir.mkdir(parents=True, exist_ok=True)
    snapshots: list[CaptionReferenceSnapshot] = []
    try:
        for index, ref in enumerate(references, start=1):
            raw = (
                _read_http_image(index, ref.source)
                if _is_http_url(ref.source)
                else _read_local_image(index, ref.source)
            )
            ext, mime = _inspect_image_bytes(index, raw)
            filename = f"ref_{index:02d}{ext}"
            (task_dir / filename).write_bytes(raw)
            snapshots.append(
                CaptionReferenceSnapshot(
                    file=filename,
                    mime=mime,
                    sha256=hashlib.sha256(raw).hexdigest(),
                    bytes=len(raw),
                )
            )
    except Exception:
        shutil.rmtree(task_dir, ignore_errors=True)
        raise
    return snapshots


def delete_reference_snapshot(references_root: Path, task_id: str) -> None:
    try:
        _validate_task_id(task_id)
    except ServiceError:
        return
    task_dir = references_root / task_id
    try:
        if task_dir.exists() and not is_link(task_dir) and task_dir.is_dir():
            resolved = task_dir.resolve(strict=True)
            if resolved.parent == references_root.resolve():
                shutil.rmtree(resolved)
    except (OSError, RuntimeError):
        pass


def resolve_reference_file(
    references_root: Path,
    task_id: str,
    index: int,
    params: CaptionParams,
) -> tuple[Path, str]:
    _validate_task_id(task_id)
    snaps = params.snapshot.references
    if index < 1 or index > len(snaps):
        raise ServiceError(404, "参考图不存在")
    snap = snaps[index - 1]
    task_dir = (references_root / task_id).resolve()
    file_path = task_dir / snap.file
    try:
        if is_link(file_path):
            raise ServiceError(404, "参考图快照不可访问")
        resolved = file_path.resolve(strict=True)
        if resolved.parent != task_dir or not resolved.is_file():
            raise ServiceError(404, "参考图快照不可访问")
    except (OSError, RuntimeError):
        raise ServiceError(404, "参考图快照不存在或无法访问") from None
    return resolved, snap.mime


def load_reference_parts(
    references_root: Path,
    task_id: str,
    params: CaptionParams,
) -> list[ReferencePart]:
    if len(params.references) != len(params.snapshot.references):
        raise ServiceError(409, "参考图快照数量与任务配置不符")
    parts: list[ReferencePart] = []
    for index, (ref_input, snap) in enumerate(zip(params.references, params.snapshot.references), start=1):
        try:
            file_path, mime = resolve_reference_file(references_root, task_id, index, params)
            raw = file_path.read_bytes()
        except (ServiceError, OSError) as error:
            raise ServiceError(409, f"参考图 {index} 快照缺失或无法读取") from error
        actual_hash = hashlib.sha256(raw).hexdigest()
        if actual_hash != snap.sha256:
            raise ServiceError(409, f"参考图 {index} 快照校验不通过（sha256 不符）")
        if mime in {"image/jpeg", "image/png", "image/webp"} and len(raw) <= 5 * 1024 * 1024:
            with Image.open(BytesIO(raw)) as img:
                if max(img.size) <= MAX_REFERENCE_IMAGE_DIM:
                    encoded = encode_image_bytes(raw, mime)
                else:
                    encoded = prepare_image_for_llm(file_path, max_dimension=MAX_REFERENCE_IMAGE_DIM)
        else:
            encoded = prepare_image_for_llm(file_path, max_dimension=MAX_REFERENCE_IMAGE_DIM)
        parts.append(ReferencePart(index=index, description=ref_input.description, image=encoded))
    return parts
