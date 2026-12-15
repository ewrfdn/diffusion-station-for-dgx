from base64 import b64encode
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
from io import BytesIO
import json
from pathlib import Path
import threading
import time
from typing import Any, Literal
from urllib.parse import quote

import httpx
from PIL import Image, ImageOps

from ..models.llm import ConfiguredModel, Protocol
from ..models.prompts import PromptRole
from .errors import ServiceError


CAPTION_TIMEOUT = httpx.Timeout(120.0, connect=5.0)
TEST_TIMEOUT = httpx.Timeout(30.0, connect=5.0)
MAX_RETRIES = 3
BACKOFF_SECONDS = (2.0, 4.0, 8.0)
MAX_RETRY_AFTER_SECONDS = 60.0
MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_TARGET_IMAGE_DIM = 2048
MAX_REFERENCE_IMAGE_DIM = 4096

FORMAT_MIME = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
    "GIF": "image/gif",
}

REFERENCE_INTRO_TEXT = "以下是人物参考图，用于识别截图中的人物。"
REFERENCE_ACK_TEXT = "已了解以上人物参考。"
TARGET_PROMPT_TEXT = "请标注这张截图。"
USER_PROMPT_ACK_TEXT = "已了解以上规则，请发送图片。"
USER_PROMPT_WITH_REFS_ACK_TEXT = "已了解以上规则和人物参考，请发送图片。"
USER_TARGET_PROMPT_TEXT = "请严格按照上述规则输出这张图片的纯文本描述。"


@dataclass(frozen=True, slots=True)
class EncodedImage:
    mime_type: str
    base64_data: str
    sha256: str


@dataclass(frozen=True, slots=True)
class ReferencePart:
    index: int
    description: str
    image: EncodedImage


@dataclass(frozen=True, slots=True)
class TokenUsage:
    input_tokens: int | None = None
    cached_tokens: int | None = None
    cache_write_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    total_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class CallResult:
    attempt: int
    status: Literal["succeeded", "failed"]
    text: str | None
    usage: TokenUsage
    raw_usage: dict[str, Any] | None
    http_status: int | None
    error: str | None
    latency_ms: int
    started_at: str
    finished_at: str
    prefix_hash: str


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return None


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
) -> EncodedImage:
    raw = path.read_bytes()
    with Image.open(BytesIO(raw)) as image:
        fmt = (image.format or "").upper()
        width, height = image.size
        mime = FORMAT_MIME.get(fmt)
        if mime in {"image/jpeg", "image/png", "image/webp"} and len(raw) <= max_bytes and max(width, height) <= max_dimension:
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


def compute_prefix_hash(
    system_prompt: str,
    references: Sequence[ReferencePart],
    *,
    prompt_role: PromptRole = "system",
) -> str:
    payload: list[Any] = [
        system_prompt,
        [
            [ref.index, ref.description, ref.image.mime_type, ref.image.sha256]
            for ref in references
        ],
    ]
    if prompt_role != "system":
        payload.append(prompt_role)
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _reference_label(ref: ReferencePart) -> str:
    return f"参考图 {ref.index}：{ref.description}" if ref.description else f"参考图 {ref.index}"


def build_headers(model: ConfiguredModel) -> dict[str, str]:
    headers: dict[str, str] = {}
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


def build_payload(
    model: ConfiguredModel,
    system_prompt: str,
    references: Sequence[ReferencePart],
    target_image: EncodedImage,
    *,
    prompt_role: PromptRole = "system",
    cache_key: str | None = None,
    max_output_tokens: int = 10240,
    include_cache_key: bool = True,
) -> tuple[str, dict[str, str], dict[str, Any]]:
    endpoint = model.endpoint
    headers = build_headers(model)
    use_user_prompt = prompt_role == "user" and bool(system_prompt)
    effective_system = "" if use_user_prompt else system_prompt

    if model.protocol == "openai":
        messages: list[dict[str, Any]] = []
        if use_user_prompt:
            if references:
                prefix_content: list[dict[str, Any]] = [
                    {"type": "text", "text": system_prompt},
                    {"type": "text", "text": REFERENCE_INTRO_TEXT},
                ]
                for ref in references:
                    prefix_content.append({"type": "text", "text": _reference_label(ref)})
                    prefix_content.append({
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{ref.image.mime_type};base64,{ref.image.base64_data}",
                            "detail": "auto",
                        },
                    })
                messages.append({"role": "user", "content": prefix_content})
                messages.append({"role": "assistant", "content": USER_PROMPT_WITH_REFS_ACK_TEXT})
            else:
                messages.append({"role": "user", "content": system_prompt})
                messages.append({"role": "assistant", "content": USER_PROMPT_ACK_TEXT})
        else:
            if effective_system:
                messages.append({"role": "system", "content": effective_system})
            if references:
                ref_content: list[dict[str, Any]] = [{"type": "text", "text": REFERENCE_INTRO_TEXT}]
                for ref in references:
                    ref_content.append({"type": "text", "text": _reference_label(ref)})
                    ref_content.append({
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{ref.image.mime_type};base64,{ref.image.base64_data}",
                            "detail": "auto",
                        },
                    })
                messages.append({"role": "user", "content": ref_content})
                messages.append({"role": "assistant", "content": REFERENCE_ACK_TEXT})
        target_image_block = {
            "type": "image_url",
            "image_url": {
                "url": f"data:{target_image.mime_type};base64,{target_image.base64_data}",
                "detail": "auto",
            },
        }
        messages.append({
            "role": "user",
            "content": [
                target_image_block,
                {"type": "text", "text": USER_TARGET_PROMPT_TEXT if use_user_prompt else TARGET_PROMPT_TEXT},
            ],
        })
        payload: dict[str, Any] = {
            "model": model.model_key,
            "messages": messages,
            "max_completion_tokens": max_output_tokens,
        }
        if cache_key and include_cache_key:
            payload["prompt_cache_key"] = cache_key
        return model.base_url + endpoint, headers, payload

    if model.protocol == "anthropic":
        messages = []
        system_field: str | list[dict[str, Any]] | None = None
        if use_user_prompt:
            prefix_blocks: list[dict[str, Any]] = [{"type": "text", "text": system_prompt}]
            if references:
                prefix_blocks.append({"type": "text", "text": REFERENCE_INTRO_TEXT})
                for ref in references:
                    prefix_blocks.append({"type": "text", "text": _reference_label(ref)})
                    prefix_blocks.append({
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": ref.image.mime_type,
                            "data": ref.image.base64_data,
                        },
                    })
            prefix_blocks[-1]["cache_control"] = {"type": "ephemeral"}
            messages.append({"role": "user", "content": prefix_blocks})
            messages.append({
                "role": "assistant",
                "content": USER_PROMPT_WITH_REFS_ACK_TEXT if references else USER_PROMPT_ACK_TEXT,
            })
        elif references:
            system_field = effective_system or None
            ref_blocks: list[dict[str, Any]] = [{"type": "text", "text": REFERENCE_INTRO_TEXT}]
            for ref in references:
                ref_blocks.append({"type": "text", "text": _reference_label(ref)})
                ref_blocks.append({
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": ref.image.mime_type,
                        "data": ref.image.base64_data,
                    },
                })
            ref_blocks[-1]["cache_control"] = {"type": "ephemeral"}
            messages.append({"role": "user", "content": ref_blocks})
            messages.append({"role": "assistant", "content": REFERENCE_ACK_TEXT})
        else:
            system_field = (
                [{"type": "text", "text": effective_system, "cache_control": {"type": "ephemeral"}}]
                if effective_system
                else None
            )
        target_image_block = {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": target_image.mime_type,
                "data": target_image.base64_data,
            },
        }
        messages.append({
            "role": "user",
            "content": [
                target_image_block,
                {"type": "text", "text": USER_TARGET_PROMPT_TEXT if use_user_prompt else TARGET_PROMPT_TEXT},
            ],
        })
        payload = {
            "model": model.model_key,
            "messages": messages,
            "max_tokens": max_output_tokens,
        }
        if system_field is not None:
            payload["system"] = system_field
        return model.base_url + endpoint, headers, payload

    # Gemini
    endpoint = endpoint.replace("{model}", quote(model.model_key, safe=""))
    contents: list[dict[str, Any]] = []
    if use_user_prompt:
        prefix_parts: list[dict[str, Any]] = [{"text": system_prompt}]
        if references:
            prefix_parts.append({"text": REFERENCE_INTRO_TEXT})
            for ref in references:
                prefix_parts.append({"text": _reference_label(ref)})
                prefix_parts.append({
                    "inlineData": {
                        "mimeType": ref.image.mime_type,
                        "data": ref.image.base64_data,
                    }
                })
        contents.append({"role": "user", "parts": prefix_parts})
        contents.append({
            "role": "model",
            "parts": [{"text": USER_PROMPT_WITH_REFS_ACK_TEXT if references else USER_PROMPT_ACK_TEXT}],
        })
    elif references:
        ref_parts: list[dict[str, Any]] = [{"text": REFERENCE_INTRO_TEXT}]
        for ref in references:
            ref_parts.append({"text": _reference_label(ref)})
            ref_parts.append({
                "inlineData": {
                    "mimeType": ref.image.mime_type,
                    "data": ref.image.base64_data,
                }
            })
        contents.append({"role": "user", "parts": ref_parts})
        contents.append({"role": "model", "parts": [{"text": REFERENCE_ACK_TEXT}]})
    target_image_part = {
        "inlineData": {
            "mimeType": target_image.mime_type,
            "data": target_image.base64_data,
        }
    }
    contents.append({
        "role": "user",
        "parts": [
            target_image_part,
            {"text": USER_TARGET_PROMPT_TEXT if use_user_prompt else TARGET_PROMPT_TEXT},
        ],
    })
    payload = {
        "contents": contents,
        "generationConfig": {"maxOutputTokens": max_output_tokens},
    }
    if effective_system:
        payload["systemInstruction"] = {"parts": [{"text": effective_system}]}
    return model.base_url + endpoint, headers, payload


def parse_response_text(protocol: Protocol, result: dict[str, Any]) -> str:
    try:
        if protocol == "openai":
            content = result["choices"][0]["message"]["content"]
            if isinstance(content, list):
                text = "\n".join(
                    part["text"]
                    for part in content
                    if isinstance(part, dict) and isinstance(part.get("text"), str)
                )
            else:
                text = content
        elif protocol == "anthropic":
            text = "\n".join(
                part["text"]
                for part in result["content"]
                if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str)
            )
        else:
            parts = result["candidates"][0]["content"]["parts"]
            text = "\n".join(
                part["text"]
                for part in parts
                if isinstance(part, dict) and isinstance(part.get("text"), str) and not part.get("thought")
            )
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        raise ServiceError(502, "模型接口未返回可读取的文本") from None
    if not isinstance(text, str) or not text.strip():
        raise ServiceError(502, "模型接口未返回可读取的文本")
    return text.strip()


def parse_usage(protocol: Protocol, result: dict[str, Any]) -> tuple[TokenUsage, dict[str, Any] | None]:
    if not isinstance(result, dict):
        return TokenUsage(), None

    if protocol == "anthropic":
        raw = result.get("usage")
        if not isinstance(raw, dict):
            return TokenUsage(), None
        base_in = _as_int(raw.get("input_tokens"))
        cached = _as_int(raw.get("cache_read_input_tokens"))
        cache_write = _as_int(raw.get("cache_creation_input_tokens"))
        in_parts = [v for v in (base_in, cached, cache_write) if v is not None]
        input_tokens = sum(in_parts) if in_parts else None
        output_tokens = _as_int(raw.get("output_tokens"))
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

    if protocol == "openai":
        raw = result.get("usage")
        if not isinstance(raw, dict):
            return TokenUsage(), None
        prompt_details = raw.get("prompt_tokens_details")
        prompt_details = prompt_details if isinstance(prompt_details, dict) else {}
        completion_details = raw.get("completion_tokens_details")
        completion_details = completion_details if isinstance(completion_details, dict) else {}

        input_tokens = _as_int(raw.get("prompt_tokens"))
        if input_tokens is None:
            input_tokens = _as_int(raw.get("input_tokens"))
        cached = _as_int(prompt_details.get("cached_tokens"))
        if cached is None:
            cached = _as_int(raw.get("prompt_cache_hit_tokens"))
        if cached is None:
            cached = _as_int(raw.get("cached_tokens"))
        cache_write = _as_int(prompt_details.get("cache_creation_tokens"))
        if cache_write is None:
            cache_write = _as_int(raw.get("prompt_cache_creation_tokens"))
        output_tokens = _as_int(raw.get("completion_tokens"))
        if output_tokens is None:
            output_tokens = _as_int(raw.get("output_tokens"))
        reasoning = _as_int(completion_details.get("reasoning_tokens"))
        total_tokens = _as_int(raw.get("total_tokens"))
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

    # Gemini
    raw = result.get("usageMetadata")
    if not isinstance(raw, dict):
        return TokenUsage(), None
    input_tokens = _as_int(raw.get("promptTokenCount"))
    cached = _as_int(raw.get("cachedContentTokenCount"))
    output_tokens = _as_int(raw.get("candidatesTokenCount"))
    reasoning = _as_int(raw.get("thoughtsTokenCount"))
    total_tokens = _as_int(raw.get("totalTokenCount"))
    return TokenUsage(
        input_tokens=input_tokens,
        cached_tokens=cached,
        cache_write_tokens=None,
        output_tokens=output_tokens,
        reasoning_tokens=reasoning,
        total_tokens=total_tokens,
    ), raw


def _parse_retry_after(header_value: str | None) -> float | None:
    if not header_value:
        return None
    stripped = header_value.strip()
    try:
        seconds = float(stripped)
        if seconds >= 0:
            return min(seconds, MAX_RETRY_AFTER_SECONDS)
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(stripped)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        if delta >= 0:
            return min(delta, MAX_RETRY_AFTER_SECONDS)
    except (TypeError, ValueError):
        return None
    return None


def _extract_error_detail(response: httpx.Response) -> str:
    try:
        data = response.json()
        if isinstance(data, dict):
            err = data.get("error")
            if isinstance(err, dict) and isinstance(err.get("message"), str):
                return err["message"].strip()[:300]
            if isinstance(err, str):
                return err.strip()[:300]
            if isinstance(data.get("message"), str):
                return data["message"].strip()[:300]
    except ValueError:
        pass
    text = " ".join(response.text.split())
    return text[:300]


def _should_retry_status(status_code: int) -> bool:
    return status_code in {408, 429} or status_code >= 500


def _sleep_or_stop(
    delay: float, stop_event: threading.Event | None, pause_requested: Callable[[], bool] | None = None
) -> bool:
    """Make even a long Retry-After interruptible by a per-task pause."""
    deadline = time.monotonic() + delay
    while True:
        if (stop_event and stop_event.is_set()) or (pause_requested and pause_requested()):
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        timeout = min(0.5, remaining) if pause_requested else remaining
        if stop_event is None:
            time.sleep(timeout)
        elif stop_event.wait(timeout):
            return True


def caption_image(
    model: ConfiguredModel,
    system_prompt: str,
    references: Sequence[ReferencePart],
    target_image: EncodedImage,
    *,
    prompt_role: PromptRole = "system",
    cache_key: str | None = None,
    max_output_tokens: int = 10240,
    client: httpx.Client | None = None,
    on_attempt: Callable[[CallResult], None] | None = None,
    stop_event: threading.Event | None = None,
    pause_requested: Callable[[], bool] | None = None,
    prefix_hash: str | None = None,
    max_retries: int = MAX_RETRIES,
    backoff_seconds: Sequence[float] = BACKOFF_SECONDS,
) -> CallResult:
    resolved_prefix_hash = prefix_hash or compute_prefix_hash(
        system_prompt, references, prompt_role=prompt_role
    )
    include_cache_key = bool(cache_key)
    own_client = client is None
    http = client or httpx.Client(timeout=CAPTION_TIMEOUT, follow_redirects=False)

    last_result: CallResult | None = None
    attempt = 0
    cache_key_fallback_used = False

    try:
        while True:
            attempt += 1
            url, headers, payload = build_payload(
                model,
                system_prompt,
                references,
                target_image,
                prompt_role=prompt_role,
                cache_key=cache_key,
                max_output_tokens=max_output_tokens,
                include_cache_key=include_cache_key,
            )
            started_at = _utc_now()
            t0 = time.perf_counter()
            http_status: int | None = None
            retry_after: float | None = None
            retryable = False
            error_msg: str | None = None
            usage = TokenUsage()
            raw_usage: dict[str, Any] | None = None
            text: str | None = None

            try:
                response = http.post(url, headers=headers, json=payload, timeout=CAPTION_TIMEOUT)
                http_status = response.status_code
                if response.status_code >= 400:
                    detail = _extract_error_detail(response)
                    if (
                        model.protocol == "openai"
                        and include_cache_key
                        and not cache_key_fallback_used
                        and response.status_code == 400
                        and "prompt_cache_key" in detail.lower()
                        and not (stop_event and stop_event.is_set())
                        and not (pause_requested and pause_requested())
                    ):
                        # Retry immediately without prompt_cache_key for strict compatible proxies.
                        include_cache_key = False
                        cache_key_fallback_used = True
                        attempt -= 1
                        continue
                    error_msg = f"HTTP {response.status_code}" + (f"：{detail}" if detail else "")
                    retryable = _should_retry_status(response.status_code)
                    if retryable:
                        retry_after = _parse_retry_after(response.headers.get("Retry-After"))
                else:
                    body = response.json()
                    usage, raw_usage = parse_usage(model.protocol, body)
                    text = parse_response_text(model.protocol, body)
            except httpx.TimeoutException:
                error_msg = "请求模型接口超时"
                retryable = True
            except httpx.InvalidURL:
                error_msg = "模型接口地址无效"
                retryable = False
            except httpx.RequestError as error:
                error_msg = f"无法连接模型接口：{error}"[:300]
                retryable = True
            except ServiceError as error:
                error_msg = str(error)
                retryable = False
            except ValueError:
                error_msg = "模型接口返回了无效的 JSON"
                retryable = False

            latency_ms = max(0, int((time.perf_counter() - t0) * 1000))
            finished_at = _utc_now()
            status: Literal["succeeded", "failed"] = "succeeded" if error_msg is None else "failed"
            last_result = CallResult(
                attempt=attempt,
                status=status,
                text=text,
                usage=usage,
                raw_usage=raw_usage,
                http_status=http_status,
                error=error_msg,
                latency_ms=latency_ms,
                started_at=started_at,
                finished_at=finished_at,
                prefix_hash=resolved_prefix_hash,
            )
            if on_attempt is not None:
                on_attempt(last_result)

            if status == "succeeded":
                return last_result

            retries_used = attempt - 1
            if not retryable or retries_used >= max_retries:
                return last_result

            default_delay = backoff_seconds[min(retries_used, len(backoff_seconds) - 1)] if backoff_seconds else 2.0
            delay = retry_after if retry_after is not None else default_delay
            if _sleep_or_stop(delay, stop_event, pause_requested):
                return last_result
    finally:
        if own_client:
            http.close()


def generate_from_image(model: ConfiguredModel, prompt: str, image: bytes, mime_type: str) -> str:
    data = b64encode(image).decode("ascii")
    endpoint = model.endpoint
    headers = build_headers(model)
    if model.protocol == "openai":
        content = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{data}"}},
        ]
        payload = {
            "model": model.model_key,
            "messages": [{"role": "user", "content": content}],
            "max_completion_tokens": 512,
        }
    elif model.protocol == "anthropic":
        content = [
            {"type": "text", "text": prompt},
            {"type": "image", "source": {"type": "base64", "media_type": mime_type, "data": data}},
        ]
        payload = {
            "model": model.model_key,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 512,
        }
    else:
        endpoint = endpoint.replace("{model}", quote(model.model_key, safe=""))
        parts = [{"text": prompt}, {"inlineData": {"mimeType": mime_type, "data": data}}]
        payload = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"maxOutputTokens": 512},
        }

    try:
        response = httpx.post(
            model.base_url + endpoint,
            headers=headers,
            json=payload,
            timeout=TEST_TIMEOUT,
            follow_redirects=False,
        )
        response.raise_for_status()
    except httpx.HTTPStatusError as error:
        raise ServiceError(502, f"模型接口返回 HTTP {error.response.status_code}，请检查供应商配置") from None
    except httpx.TimeoutException:
        raise ServiceError(504, "请求模型接口超时") from None
    except (httpx.RequestError, httpx.InvalidURL):
        raise ServiceError(502, "无法连接模型接口，请检查地址和网络") from None

    try:
        result = response.json()
    except ValueError:
        raise ServiceError(502, "模型接口未返回可读取的文本") from None
    return parse_response_text(model.protocol, result)


def test_image_request(model: ConfiguredModel) -> None:
    sample = BytesIO()
    with Image.new("RGB", (96, 96), "blue") as image:
        image.save(sample, format="PNG")
    generate_from_image(
        model,
        "Describe the dominant color in this image in one word.",
        sample.getvalue(),
        "image/png",
    )
