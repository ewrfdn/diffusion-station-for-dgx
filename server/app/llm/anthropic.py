"""Anthropic request and response formats."""

from collections.abc import Sequence
from typing import Any

from ..schemas.llm import CaptionRequest, ConfiguredModel, EncodedImage, TokenUsage
from .common import token_count
from .prompts import captioning as prompts


def _output_schema(schema: dict[str, Any]) -> dict[str, Any]:
    # Messages rejects length and numeric bounds. Keep the small integer ranges
    # as enums and validate the original schema locally, including minLength.
    result = {k: v for k, v in schema.items() if k not in ("minLength", "minimum", "maximum")}
    if "properties" in schema:
        result["properties"] = {name: _output_schema(prop) for name, prop in schema["properties"].items()}
    if "minimum" in schema and "maximum" in schema:
        result["enum"] = [*range(schema["minimum"], schema["maximum"] + 1), None]
    return result


def caption_payload(model: ConfiguredModel, request: CaptionRequest) -> dict[str, Any]:
    messages = []
    system_field: str | list[dict[str, Any]] | None = None
    if request.use_user_prompt:
        prefix_blocks: list[dict[str, Any]] = [{"type": "text", "text": request.system_prompt}]
        if request.references:
            prefix_blocks.append({"type": "text", "text": prompts.REFERENCE_INTRO_TEXT})
            for ref in request.references:
                prefix_blocks.append({"type": "text", "text": prompts.reference_label(ref)})
                prefix_blocks.append(
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": ref.image.mime_type,
                            "data": ref.image.base64_data,
                        },
                    }
                )
        prefix_blocks[-1]["cache_control"] = {"type": "ephemeral"}
        messages.append({"role": "user", "content": prefix_blocks})
        messages.append(
            {
                "role": "assistant",
                "content": prompts.acknowledgement(request),
            }
        )
    elif request.references:
        system_field = request.effective_system or None
        ref_blocks: list[dict[str, Any]] = [{"type": "text", "text": prompts.REFERENCE_INTRO_TEXT}]
        for ref in request.references:
            ref_blocks.append({"type": "text", "text": prompts.reference_label(ref)})
            ref_blocks.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": ref.image.mime_type,
                        "data": ref.image.base64_data,
                    },
                }
            )
        ref_blocks[-1]["cache_control"] = {"type": "ephemeral"}
        messages.append({"role": "user", "content": ref_blocks})
        messages.append({"role": "assistant", "content": prompts.acknowledgement(request)})
    else:
        system_field = (
            [{"type": "text", "text": request.effective_system, "cache_control": {"type": "ephemeral"}}]
            if request.effective_system
            else None
        )
    target_image_block = {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": request.target_image.mime_type,
            "data": request.target_image.base64_data,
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
    payload = {
        "model": model.model_key,
        "messages": messages,
        "max_tokens": request.max_output_tokens,
    }
    if system_field is not None:
        payload["system"] = system_field
    if request.annotation_schema is not None:
        payload["output_config"] = {
            "format": {"type": "json_schema", "schema": _output_schema(request.annotation_schema)},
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
        *(
            {"type": "image", "source": {"type": "base64", "media_type": im.mime_type, "data": im.base64_data}}
            for im in images
        ),
    ]
    payload = {
        "model": model.model_key,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
    }
    if system_prompt:
        payload["system"] = system_prompt
    return payload


def response_text(result: dict[str, Any]) -> str:
    text = "\n".join(
        part["text"]
        for part in result["content"]
        if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str)
    )
    return text


def usage(result: dict[str, Any]) -> tuple[TokenUsage, dict[str, Any] | None]:
    raw = result.get("usage")
    if not isinstance(raw, dict):
        return TokenUsage(), None
    base_in = token_count(raw.get("input_tokens"))
    cached = token_count(raw.get("cache_read_input_tokens"))
    cache_write = token_count(raw.get("cache_creation_input_tokens"))
    in_parts = [v for v in (base_in, cached, cache_write) if v is not None]
    input_tokens = sum(in_parts) if in_parts else None
    output_tokens = token_count(raw.get("output_tokens"))
    total_parts = [v for v in (input_tokens, output_tokens) if v is not None]
    total_tokens = sum(total_parts) if total_parts else None
    return TokenUsage(
        input_tokens=input_tokens,
        cached_tokens=cached,
        cache_write_tokens=cache_write,
        output_tokens=output_tokens,
        reasoning_tokens=None,
        total_tokens=total_tokens,
    ), raw
