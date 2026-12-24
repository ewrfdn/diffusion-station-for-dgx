"""OpenAI request and response formats."""

from collections.abc import Sequence
from typing import Any

from ..schemas.llm import CaptionRequest, ConfiguredModel, EncodedImage, TokenUsage
from .common import token_count
from .prompts import captioning as prompts


def caption_payload(model: ConfiguredModel, request: CaptionRequest) -> dict[str, Any]:
    messages: list[dict[str, Any]] = []
    if request.use_user_prompt:
        if request.references:
            prefix_content: list[dict[str, Any]] = [
                {"type": "text", "text": request.system_prompt},
                {"type": "text", "text": prompts.REFERENCE_INTRO_TEXT},
            ]
            for ref in request.references:
                prefix_content.append({"type": "text", "text": prompts.reference_label(ref)})
                prefix_content.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{ref.image.mime_type};base64,{ref.image.base64_data}",
                            "detail": "auto",
                        },
                    }
                )
            messages.append({"role": "user", "content": prefix_content})
        else:
            messages.append({"role": "user", "content": request.system_prompt})
        messages.append({"role": "assistant", "content": prompts.acknowledgement(request)})
    else:
        if request.effective_system:
            messages.append({"role": "system", "content": request.effective_system})
        if request.references:
            ref_content: list[dict[str, Any]] = [{"type": "text", "text": prompts.REFERENCE_INTRO_TEXT}]
            for ref in request.references:
                ref_content.append({"type": "text", "text": prompts.reference_label(ref)})
                ref_content.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{ref.image.mime_type};base64,{ref.image.base64_data}",
                            "detail": "auto",
                        },
                    }
                )
            messages.append({"role": "user", "content": ref_content})
            messages.append({"role": "assistant", "content": prompts.acknowledgement(request)})
    target_image_block = {
        "type": "image_url",
        "image_url": {
            "url": f"data:{request.target_image.mime_type};base64,{request.target_image.base64_data}",
            "detail": "auto",
        },
    }
    messages.append(
        {
            "role": "user",
            "content": [
                target_image_block,
                {"type": "text", "text": prompts.target_text(request)},
            ],
        }
    )
    payload: dict[str, Any] = {
        "model": model.model_key,
        "messages": messages,
        "max_completion_tokens": request.max_output_tokens,
    }
    if request.cache_key:
        payload["prompt_cache_key"] = request.cache_key
    if request.annotation_schema is not None:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "anime_annotation", "strict": True, "schema": request.annotation_schema},
        }
    return payload


def image_payload(
    model: ConfiguredModel,
    prompt: str,
    images: Sequence[EncodedImage],
    max_tokens: int,
    *,
    system_prompt: str | None = None,
) -> dict[str, Any]:
    content = [
        {"type": "text", "text": prompt},
        *({"type": "image_url", "image_url": {"url": f"data:{im.mime_type};base64,{im.base64_data}"}} for im in images),
    ]
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": content})
    return {
        "model": model.model_key,
        "messages": messages,
        "max_completion_tokens": max_tokens,
    }


def response_text(result: dict[str, Any]) -> str:
    content = result["choices"][0]["message"]["content"]
    if isinstance(content, list):
        text = "\n".join(
            part["text"] for part in content if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
    else:
        text = content
    return text


def usage(result: dict[str, Any]) -> tuple[TokenUsage, dict[str, Any] | None]:
    raw = result.get("usage")
    if not isinstance(raw, dict):
        return TokenUsage(), None
    prompt_details = raw.get("prompt_tokens_details")
    prompt_details = prompt_details if isinstance(prompt_details, dict) else {}
    completion_details = raw.get("completion_tokens_details")
    completion_details = completion_details if isinstance(completion_details, dict) else {}

    input_tokens = token_count(raw.get("prompt_tokens"))
    if input_tokens is None:
        input_tokens = token_count(raw.get("input_tokens"))
    cached = token_count(prompt_details.get("cached_tokens"))
    if cached is None:
        cached = token_count(raw.get("prompt_cache_hit_tokens"))
    if cached is None:
        cached = token_count(raw.get("cached_tokens"))
    cache_write = token_count(prompt_details.get("cache_creation_tokens"))
    if cache_write is None:
        cache_write = token_count(raw.get("prompt_cache_creation_tokens"))
    output_tokens = token_count(raw.get("completion_tokens"))
    if output_tokens is None:
        output_tokens = token_count(raw.get("output_tokens"))
    reasoning = token_count(completion_details.get("reasoning_tokens"))
    total_tokens = token_count(raw.get("total_tokens"))
    if total_tokens is None and input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens
    return TokenUsage(
        input_tokens=input_tokens,
        cached_tokens=cached,
        cache_write_tokens=cache_write,
        output_tokens=output_tokens,
        reasoning_tokens=reasoning,
        total_tokens=total_tokens,
    ), raw
