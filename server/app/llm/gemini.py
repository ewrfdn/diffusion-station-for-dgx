"""Gemini request and response formats."""

from collections.abc import Sequence
from typing import Any

from ..schemas.llm import CaptionRequest, ConfiguredModel, EncodedImage, TokenUsage
from .common import token_count
from .prompts import captioning as prompts


def caption_payload(model: ConfiguredModel, request: CaptionRequest) -> dict[str, Any]:
    contents: list[dict[str, Any]] = []
    if request.use_user_prompt:
        prefix_parts: list[dict[str, Any]] = [{"text": request.system_prompt}]
        if request.references:
            prefix_parts.append({"text": prompts.REFERENCE_INTRO_TEXT})
            for ref in request.references:
                prefix_parts.append({"text": prompts.reference_label(ref)})
                prefix_parts.append(
                    {
                        "inlineData": {
                            "mimeType": ref.image.mime_type,
                            "data": ref.image.base64_data,
                        }
                    }
                )
        contents.append({"role": "user", "parts": prefix_parts})
        contents.append(
            {
                "role": "model",
                "parts": [{"text": prompts.acknowledgement(request)}],
            }
        )
    elif request.references:
        ref_parts: list[dict[str, Any]] = [{"text": prompts.REFERENCE_INTRO_TEXT}]
        for ref in request.references:
            ref_parts.append({"text": prompts.reference_label(ref)})
            ref_parts.append(
                {
                    "inlineData": {
                        "mimeType": ref.image.mime_type,
                        "data": ref.image.base64_data,
                    }
                }
            )
        contents.append({"role": "user", "parts": ref_parts})
        contents.append({"role": "model", "parts": [{"text": prompts.acknowledgement(request)}]})
    target_image_part = {
        "inlineData": {
            "mimeType": request.target_image.mime_type,
            "data": request.target_image.base64_data,
        }
    }
    contents.append(
        {
            "role": "user",
            "parts": [
                target_image_part,
                {"text": prompts.target_text(request)},
            ],
        }
    )
    generation: dict[str, Any] = {"maxOutputTokens": request.max_output_tokens}
    if request.annotation_schema is not None:
        generation["responseMimeType"] = "application/json"
        generation["responseJsonSchema"] = request.annotation_schema
    payload = {"contents": contents, "generationConfig": generation}
    if request.effective_system:
        payload["systemInstruction"] = {"parts": [{"text": request.effective_system}]}
    return payload


def image_payload(
    model: ConfiguredModel,
    prompt: str,
    images: Sequence[EncodedImage],
    max_tokens: int,
    *,
    system_prompt: str | None = None,
) -> dict[str, Any]:
    parts = [{"text": prompt}, *({"inlineData": {"mimeType": im.mime_type, "data": im.base64_data}} for im in images)]
    payload = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {"maxOutputTokens": max_tokens},
    }
    if system_prompt:
        payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}
    return payload


def response_text(result: dict[str, Any]) -> str:
    parts = result["candidates"][0]["content"]["parts"]
    text = "\n".join(
        part["text"]
        for part in parts
        if isinstance(part, dict) and isinstance(part.get("text"), str) and not part.get("thought")
    )
    return text


def usage(result: dict[str, Any]) -> tuple[TokenUsage, dict[str, Any] | None]:
    raw = result.get("usageMetadata")
    if not isinstance(raw, dict):
        return TokenUsage(), None
    input_tokens = token_count(raw.get("promptTokenCount"))
    cached = token_count(raw.get("cachedContentTokenCount"))
    output_tokens = token_count(raw.get("candidatesTokenCount"))
    reasoning = token_count(raw.get("thoughtsTokenCount"))
    total_tokens = token_count(raw.get("totalTokenCount"))
    return TokenUsage(
        input_tokens=input_tokens,
        cached_tokens=cached,
        cache_write_tokens=None,
        output_tokens=output_tokens,
        reasoning_tokens=reasoning,
        total_tokens=total_tokens,
    ), raw
