"""Route caption and review requests through the configured provider protocol."""

import hashlib
import json
from collections.abc import Sequence
from typing import Any
from urllib.parse import quote

from ..schemas.llm import (
    ANNOTATION_MAX_OUTPUT_TOKENS,
    CaptionRequest,
    ConfiguredModel,
    EncodedImage,
    Protocol,
    ReferencePart,
    TokenUsage,
)
from ..schemas.prompts import PromptRole
from ..utils.errors import ServiceError
from . import anthropic, gemini, openai

_PROVIDERS = {"openai": openai, "anthropic": anthropic, "gemini": gemini}


def _url(model: ConfiguredModel) -> str:
    endpoint = model.endpoint
    if model.protocol == "gemini":
        endpoint = endpoint.replace("{model}", quote(model.model_key, safe=""))
        if model.stream:
            if endpoint.endswith(":generateContent"):
                endpoint = endpoint.removesuffix(":generateContent") + ":streamGenerateContent"
            endpoint += "?alt=sse"
    return model.base_url + endpoint


def compute_prefix_hash(
    system_prompt: str,
    references: Sequence[ReferencePart],
    *,
    prompt_role: PromptRole = "system",
) -> str:
    payload: list[Any] = [
        system_prompt,
        [[ref.index, ref.description, ref.image.mime_type, ref.image.sha256] for ref in references],
    ]
    if prompt_role != "system":
        payload.append(prompt_role)
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def build_headers(model: ConfiguredModel) -> dict[str, str]:
    headers: dict[str, str] = {}
    if model.stream:
        headers["Accept"] = "text/event-stream"
    if model.protocol == "anthropic":
        headers["anthropic-version"] = "2023-06-01"

    auth = model.auth_type
    if auth == "default":
        if model.protocol == "openai":
            headers["Authorization"] = f"Bearer {model.api_key}"
        elif model.protocol == "anthropic":
            headers["x-api-key"] = model.api_key
        else:
            headers["x-goog-api-key"] = model.api_key
    elif auth == "bearer":
        headers["Authorization"] = f"Bearer {model.api_key}"
    elif auth == "x-api-key":
        headers["x-api-key"] = model.api_key
    elif auth == "x-goog-api-key":
        headers["x-goog-api-key"] = model.api_key
    elif auth == "both":
        headers["Authorization"] = f"Bearer {model.api_key}"
        headers["x-api-key"] = model.api_key
    return headers


def _request(
    model: ConfiguredModel, payload: dict[str, Any]
) -> tuple[str, dict[str, str], dict[str, Any]]:
    if model.stream and model.protocol != "gemini":
        payload["stream"] = True
        if model.protocol == "openai":
            payload["stream_options"] = {"include_usage": True}
    return _url(model), build_headers(model), payload


def build_payload(
    model: ConfiguredModel,
    system_prompt: str,
    references: Sequence[ReferencePart],
    target_image: EncodedImage,
    *,
    prompt_role: PromptRole = "system",
    annotation_schema: dict[str, Any] | None = None,
    cache_key: str | None = None,
    max_output_tokens: int = ANNOTATION_MAX_OUTPUT_TOKENS,
    include_cache_key: bool = True,
) -> tuple[str, dict[str, str], dict[str, Any]]:
    request = CaptionRequest(
        system_prompt=system_prompt,
        references=references,
        target_image=target_image,
        max_output_tokens=max_output_tokens,
        use_user_prompt=prompt_role == "user" and bool(system_prompt),
        cache_key=cache_key if include_cache_key else None,
        # The APIs accept schema constraints but not the JSON Schema dialect declaration.
        annotation_schema=(
            {key: value for key, value in annotation_schema.items() if key != "$schema"}
            if annotation_schema is not None
            else None
        ),
    )
    payload = _PROVIDERS[model.protocol].caption_payload(model, request)
    return _request(model, payload)


def build_image_payload(
    model: ConfiguredModel,
    prompt: str,
    images: Sequence[EncodedImage],
    max_tokens: int,
    *,
    system_prompt: str | None = None,
) -> tuple[str, dict[str, str], dict[str, Any]]:
    payload = _PROVIDERS[model.protocol].image_payload(model, prompt, images, max_tokens, system_prompt=system_prompt)
    return _request(model, payload)


def parse_response_text(protocol: Protocol, result: dict[str, Any]) -> str:
    try:
        text = _PROVIDERS[protocol].response_text(result)
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        raise ServiceError(502, "模型接口未返回可读取的文本") from None
    if not isinstance(text, str) or not text.strip():
        raise ServiceError(502, "模型接口未返回可读取的文本")
    return text.strip()


def parse_usage(protocol: Protocol, result: dict[str, Any]) -> tuple[TokenUsage, dict[str, Any] | None]:
    if not isinstance(result, dict):
        return TokenUsage(), None
    return _PROVIDERS[protocol].usage(result)
