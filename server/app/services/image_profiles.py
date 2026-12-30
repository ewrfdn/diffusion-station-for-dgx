"""Shared identities for versioned training, prompt encoders and offline preference support."""

from ..utils.errors import ServiceError
from .moss_image_base import PROFILE_ID as MOSS_PROFILE
from .qwen_image_21 import PROFILE_ID as QWEN_PROFILE
from .qwen_image_21 import encoder_digest as qwen_encoder_digest

VERSIONED_PROFILES = (QWEN_PROFILE, MOSS_PROFILE)
DPO_PROFILES = ("minimax_h3_image", MOSS_PROFILE)


def encoder_digest(profile_id: str, image_digest: str, reported: str | None) -> str:
    if profile_id == QWEN_PROFILE:
        return qwen_encoder_digest(image_digest, reported)
    if profile_id == MOSS_PROFILE and reported == image_digest:
        return image_digest
    raise ServiceError(409, f"{profile_id} 验证词编码镜像摘要与登记版本不一致")
