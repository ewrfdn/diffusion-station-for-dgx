"""Read provider SSE events, keeping only the selected text and cumulative usage."""

from collections.abc import Iterator
from typing import Any

import httpx
from httpx_sse import EventSource, SSEError

from ..schemas.llm import Protocol
from ..utils.errors import ServiceError

StreamEvents = Iterator[dict[str, Any] | None]


def _events(response: httpx.Response) -> StreamEvents:
    # None represents the explicit OpenAI [DONE] marker, distinct from a broken connection.
    for event in EventSource(response).iter_sse():
        if event.event == "error":
            raise ServiceError(502, "模型接口返回流式错误事件")
        if not event.data.strip() or event.event == "ping":
            continue
        if event.data.strip() == "[DONE]":
            yield None
            return
        chunk = event.json()
        if not isinstance(chunk, dict):
            raise TypeError
        if chunk.get("error") or chunk.get("type") == "error":
            raise ServiceError(502, "模型接口返回流式错误事件")
        yield chunk


def _openai(events: StreamEvents, usage: dict[str, Any]) -> Iterator[str]:
    for chunk in events:
        if chunk is None:
            return
        # The optional final usage event has an empty choices list.
        usage.update(chunk.get("usage") or {})
        for choice in chunk.get("choices", []):
            if choice.get("index", 0) != 0:
                continue
            delta = choice.get("delta") or {}
            if delta.get("refusal") or choice.get("finish_reason") not in (None, "stop"):
                raise ServiceError(502, "模型未正常完成流式输出")
            if delta.get("content") is not None:
                yield delta["content"]
    raise ServiceError(502, "流式响应提前结束，缺少 [DONE]")


def _anthropic(events: StreamEvents, usage: dict[str, Any]) -> Iterator[str]:
    for chunk in events:
        if chunk is None:
            break
        kind = chunk.get("type")
        if kind == "message_start":
            usage.update(chunk["message"].get("usage") or {})
        elif kind == "content_block_start":
            block = chunk["content_block"]
            if block["type"] == "text":
                yield block.get("text", "")
        elif kind == "content_block_delta":
            delta = chunk["delta"]
            if delta["type"] == "text_delta":
                yield delta["text"]
        elif kind == "message_delta":
            usage.update(chunk.get("usage") or {})
            if chunk.get("delta", {}).get("stop_reason") not in (None, "end_turn", "stop_sequence"):
                raise ServiceError(502, "模型未正常完成流式输出")
        elif kind == "message_stop":
            return
    raise ServiceError(502, "流式响应提前结束，缺少 message_stop")


def _gemini(events: StreamEvents, usage: dict[str, Any]) -> Iterator[str]:
    finished = False
    for chunk in events:
        if chunk is None:
            break
        usage.update(chunk.get("usageMetadata") or {})
        for candidate in chunk.get("candidates", []):
            if candidate.get("index", 0) != 0:
                continue
            reason = candidate.get("finishReason")
            if reason and reason != "STOP":
                raise ServiceError(502, "模型未正常完成流式输出")
            for part in candidate.get("content", {}).get("parts", []):
                if "text" in part and not part.get("thought"):
                    yield part["text"]
            finished |= reason == "STOP"
    if not finished:
        raise ServiceError(502, "流式响应提前结束，缺少 finishReason STOP")


_READERS = {"openai": _openai, "anthropic": _anthropic, "gemini": _gemini}


def read_stream(protocol: Protocol, response: httpx.Response, usage: dict[str, Any]) -> str:
    try:
        # A JSON token or a word can span events. Never strip individual fragments.
        text = "".join(_READERS[protocol](_events(response), usage)).strip()
    except SSEError:
        raise ServiceError(502, "供应商未返回 SSE 流，请检查接口或关闭流式响应") from None
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
        raise ServiceError(502, "模型接口返回了无效的流式数据") from None
    if not text:
        raise ServiceError(502, "模型接口未返回可读取的文本")
    return text
