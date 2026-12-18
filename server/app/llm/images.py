"""Encode, verify and resize input images for multimodal requests."""

import hashlib
from base64 import b64encode
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps

from ..schemas.llm import EncodedImage
from ..utils.errors import ServiceError

MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_TARGET_IMAGE_DIM = 2048
MAX_REFERENCE_IMAGE_DIM = 4096

FORMAT_MIME = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
    "GIF": "image/gif",
}


def encode_image_bytes(raw: bytes, mime_type: str) -> EncodedImage:
    return EncodedImage(
        mime_type=mime_type,
        base64_data=b64encode(raw).decode("ascii"),
        sha256=hashlib.sha256(raw).hexdigest(),
    )


def prepare_image_for_llm(
    path: Path,
    *,
    max_bytes: int = MAX_IMAGE_BYTES,
    max_dimension: int = MAX_TARGET_IMAGE_DIM,
    expected_digest: str | None = None,
) -> EncodedImage:
    raw = path.read_bytes()
    if expected_digest and hashlib.sha256(raw).hexdigest() != expected_digest:
        raise ServiceError(409, "候选图已变更，请重新加载")
    with Image.open(BytesIO(raw)) as image:
        fmt = (image.format or "").upper()
        width, height = image.size
        mime = FORMAT_MIME.get(fmt)
        if (
            mime in {"image/jpeg", "image/png", "image/webp"}
            and len(raw) <= max_bytes
            and max(width, height) <= max_dimension
        ):
            return encode_image_bytes(raw, mime)

        transposed = ImageOps.exif_transpose(image)
        if transposed.mode in {"RGBA", "LA"} or (transposed.mode == "P" and "transparency" in transposed.info):
            rgba = transposed.convert("RGBA")
            background = Image.new("RGB", rgba.size, (255, 255, 255))
            background.paste(rgba, mask=rgba.getchannel("A"))
            rgb = background
        else:
            rgb = transposed.convert("RGB")

        if max(rgb.size) > max_dimension:
            rgb.thumbnail((max_dimension, max_dimension), Image.Resampling.LANCZOS)

        encoded: bytes = b""
        for quality in (90, 82, 74, 65):
            buffer = BytesIO()
            rgb.save(buffer, format="JPEG", quality=quality, optimize=True)
            encoded = buffer.getvalue()
            if len(encoded) <= max_bytes:
                break
        return encode_image_bytes(encoded, "image/jpeg")
