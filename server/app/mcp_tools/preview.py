"""Shared signed links and metadata-free previews for MCP image tools."""

from base64 import b64encode
from collections.abc import Callable
from contextvars import ContextVar
from io import BytesIO
from pathlib import Path

from mcp.types import ImageContent
from PIL import Image, ImageOps

from ..utils.errors import ServiceError

link_issuer: ContextVar[Callable[[str, str, str], dict[str, str]] | None] = ContextVar(
    "mcp_image_link_issuer", default=None
)


def image_link(table: str, item_id: str | int, version: str | None) -> dict[str, str | None]:
    issuer = link_issuer.get()
    if issuer is None or not version:
        return {"image_url": None, "image_expires_at": None}
    return issuer(table, str(item_id), version)


def image_preview(path: Path) -> ImageContent:
    # Always re-encode, even for small images, to omit EXIF, comments and other metadata.
    try:
        with Image.open(path, formats=["JPEG", "PNG", "WEBP"]) as image:
            if image.width * image.height > 40_000_000:
                raise ServiceError(413, "图片像素过多，请设置 include_image=false 跳过预览")
            image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            rgba = ImageOps.exif_transpose(image).convert("RGBA")
            preview = Image.new("RGB", rgba.size, "white")
            preview.paste(rgba, mask=rgba.getchannel("A"))
            buffer = BytesIO()
            preview.save(buffer, format="JPEG", quality=85)
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ServiceError(409, "无法生成预览，请设置 include_image=false 跳过预览") from exc
    return ImageContent(type="image", mimeType="image/jpeg", data=b64encode(buffer.getvalue()).decode("ascii"))
