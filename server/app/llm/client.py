"""HTTP transport, retry handling and per-attempt accounting for model calls."""

import hashlib
import threading
import time
from collections.abc import Callable, Sequence
from contextlib import suppress
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from io import BytesIO
from typing import Any, Literal

import httpx
from PIL import Image

from ..schemas.llm import (
    ANNOTATION_MAX_OUTPUT_TOKENS,
    CallResult,
    ConfiguredModel,
    EncodedImage,
    Protocol,
    ReferencePart,
    TokenUsage,
)
from ..schemas.prompts import PromptRole
from ..utils.errors import ServiceError
from ..utils.time import utc_now
from .adapters import (
    build_image_payload,
    build_payload,
    compute_prefix_hash,
    parse_response_text,
    parse_usage,
)
from .annotation import parse_annotation
from .images import encode_image_bytes
from .prompts.connection import IMAGE_TEST_PROMPT
from .streaming import read_stream

CAPTION_TIMEOUT = httpx.Timeout(120.0, connect=5.0)
TEST_TIMEOUT = httpx.Timeout(30.0, connect=5.0)
MAX_RETRIES = 3
BACKOFF_SECONDS = (2.0, 4.0, 8.0)
MAX_RETRY_AFTER_SECONDS = 60.0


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
            dt = dt.replace(tzinfo=UTC)
        delta = (dt - datetime.now(UTC)).total_seconds()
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
    annotation_schema: dict[str, Any] | None = None,
    cache_key: str | None = None,
    max_output_tokens: int = ANNOTATION_MAX_OUTPUT_TOKENS,
    client: httpx.Client | None = None,
    on_attempt: Callable[[CallResult], None] | None = None,
    stop_event: threading.Event | None = None,
    pause_requested: Callable[[], bool] | None = None,
    prefix_hash: str | None = None,
    max_retries: int = MAX_RETRIES,
    backoff_seconds: Sequence[float] = BACKOFF_SECONDS,
) -> CallResult:
    resolved_prefix_hash = prefix_hash or compute_prefix_hash(system_prompt, references, prompt_role=prompt_role)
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
                annotation_schema=annotation_schema,
                cache_key=cache_key,
                max_output_tokens=max_output_tokens,
                include_cache_key=include_cache_key,
            )
            started_at = utc_now()
            t0 = time.perf_counter()
            http_status: int | None = None
            retry_after: float | None = None
            retryable = False
            error_msg: str | None = None
            usage = TokenUsage()
            raw_usage: dict[str, Any] | None = None
            stream_usage: dict[str, Any] = {}
            text: str | None = None
            annotation = None

            try:
                with http.stream("POST", url, headers=headers, json=payload, timeout=CAPTION_TIMEOUT) as response:
                    http_status = response.status_code
                    if not response.is_success:
                        response.read()
                    elif model.stream:
                        content = read_stream(model.protocol, response, stream_usage)
                    else:
                        response.read()
                        body = response.json()
                        usage, raw_usage = parse_usage(model.protocol, body)
                        content = parse_response_text(model.protocol, body)
                if not response.is_success:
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
                    if annotation_schema is not None:
                        annotation = parse_annotation(content, annotation_schema)
                    text = content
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

            if stream_usage:
                # Preserve usage received before a stream failure or validation error.
                field = "usageMetadata" if model.protocol == "gemini" else "usage"
                usage, raw_usage = parse_usage(model.protocol, {field: stream_usage})
            latency_ms = max(0, int((time.perf_counter() - t0) * 1000))
            finished_at = utc_now()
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
                annotation=annotation,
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
    return generate_from_images(
        model, prompt, [encode_image_bytes(image, mime_type)], max_tokens=512, timeout=TEST_TIMEOUT
    )


def _image_usage(protocol: Protocol, body: Any) -> tuple[TokenUsage, dict[str, Any] | None]:
    # Proxies can echo arbitrary data inside usage. Keep only the providers' token counters.
    key = "usageMetadata" if protocol == "gemini" else "usage"
    raw = body.get(key) if isinstance(body, dict) else None
    if not isinstance(raw, dict):
        return TokenUsage(), None

    def counts(data, fields):
        # Leave room for the adapters to sum counters in a signed SQLite integer.
        return {k: v for k, v in data.items() if k in fields and type(v) is int and 0 <= v < 2**60}

    receipt = counts(
        raw,
        {
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
            "prompt_cache_hit_tokens",
            "prompt_cache_creation_tokens",
            "cached_tokens",
            "input_tokens",
            "output_tokens",
            "cache_read_input_tokens",
            "cache_creation_input_tokens",
            "promptTokenCount",
            "cachedContentTokenCount",
            "candidatesTokenCount",
            "thoughtsTokenCount",
            "totalTokenCount",
        },
    )
    for name, fields in (
        ("prompt_tokens_details", ("cached_tokens", "cache_creation_tokens")),
        ("completion_tokens_details", ("reasoning_tokens",)),
    ):
        details = raw.get(name)
        if isinstance(details, dict) and (values := counts(details, fields)):
            receipt[name] = values
    return parse_usage(protocol, {key: receipt or None})


def generate_from_images(
    model: ConfiguredModel,
    prompt: str,
    images: Sequence[EncodedImage],
    *,
    system_prompt: str | None = None,
    max_tokens: int = 2048,
    timeout: httpx.Timeout = CAPTION_TIMEOUT,
    on_attempt: Callable[[CallResult], None] | None = None,
) -> str:
    """Send one ordered image request. Report transport metadata only, before vote validation."""
    url, headers, payload = build_image_payload(model, prompt, images, max_tokens, system_prompt=system_prompt)
    started_at = utc_now()
    t0 = time.perf_counter()
    http_status = None
    failure = None
    result = {}
    try:
        if model.stream:
            with httpx.stream(
                "POST", url, headers=headers, json=payload, timeout=timeout, follow_redirects=False
            ) as response:
                http_status = response.status_code
                response.raise_for_status()
                stream_usage: dict[str, Any] = {}
                result["usageMetadata" if model.protocol == "gemini" else "usage"] = stream_usage
                text = read_stream(model.protocol, response, stream_usage)
        else:
            response = httpx.post(url, headers=headers, json=payload, timeout=timeout, follow_redirects=False)
            http_status = response.status_code
            response.raise_for_status()
            result = response.json()
            text = parse_response_text(model.protocol, result)
    except httpx.HTTPStatusError as error:
        http_status = error.response.status_code
        failure = ServiceError(502, f"模型接口返回 HTTP {http_status}，请检查供应商配置")
        if on_attempt is not None:
            # Some providers include usage with a buffered error response.
            with suppress(ValueError, RecursionError, httpx.ResponseNotRead):
                result = error.response.json()
    except httpx.TimeoutException:
        failure = ServiceError(504, "请求模型接口超时")
    except (httpx.RequestError, httpx.InvalidURL):
        failure = ServiceError(502, "无法连接模型接口，请检查地址和网络")
    except (ValueError, RecursionError):
        failure = ServiceError(502, "模型接口未返回可读取的文本")
    except ServiceError as error:
        failure = error

    if on_attempt is not None:
        usage, receipt = _image_usage(model.protocol, result)
        on_attempt(
            CallResult(
                attempt=1,
                status="failed" if failure else "succeeded",
                text=None,
                usage=usage,
                raw_usage=receipt,
                http_status=http_status,
                error=str(failure) if failure else None,
                latency_ms=max(0, int((time.perf_counter() - t0) * 1000)),
                started_at=started_at,
                finished_at=utc_now(),
                prefix_hash=hashlib.sha256((system_prompt or prompt).encode("utf-8")).hexdigest(),
            )
        )
    if failure is not None:
        raise failure from None
    return text


def test_image_request(model: ConfiguredModel) -> None:
    sample = BytesIO()
    with Image.new("RGB", (96, 96), "blue") as image:
        image.save(sample, format="PNG")
    generate_from_image(
        model,
        IMAGE_TEST_PROMPT,
        sample.getvalue(),
        "image/png",
    )
