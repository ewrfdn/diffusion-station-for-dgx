"""Exercise the HTTP stream and caption checks without contacting a provider."""

import json
import unittest
from dataclasses import replace

import httpx

from server.app.llm import adapters, client
from server.app.llm.prompts.captioning import build_annotation_prompt
from server.app.schemas.llm import TokenUsage
from server.tests.test_llm_adapters import TARGET, model


def _sse(events):
    lines = [": keep-alive\r\n\r\n"]
    for event in events:
        if isinstance(event, dict) and "type" in event:
            lines.append(f"event: {event['type']}\r\n")
        data = event if isinstance(event, str) else json.dumps(event, ensure_ascii=False)
        lines.append(f"data: {data}\r\n\r\n")
    # Split even UTF-8 characters and CRLF pairs across transport reads.
    data = "".join(lines).encode()
    return httpx.Response(
        200,
        headers={"Content-Type": "text/event-stream; charset=utf-8"},
        content=(data[i : i + 1] for i in range(len(data))),
    )


class TestLlmStreaming(unittest.TestCase):
    def call(self, protocol, events, **kwargs):
        attempts = []
        cfg = replace(model(protocol), stream=True)
        with httpx.Client(transport=httpx.MockTransport(lambda _: _sse(events))) as http:
            result = client.caption_image(
                cfg, "规则", [], TARGET, client=http, max_retries=0, on_attempt=attempts.append, **kwargs
            )
        self.assertEqual(attempts, [result])
        return result

    def test_caption_and_image_requests_use_the_same_stream_settings(self):
        for protocol in ("openai", "anthropic", "gemini"):
            cfg = replace(model(protocol), stream=True)
            for url, headers, body in (
                adapters.build_payload(cfg, "规则", [], TARGET),
                adapters.build_image_payload(cfg, "测试", [TARGET], 512),
            ):
                with self.subTest(protocol=protocol, url=url):
                    self.assertEqual(headers["Accept"], "text/event-stream")
                    if protocol == "gemini":
                        self.assertEqual(url, "https://example.invalid/models/demo%2Fv1:streamGenerateContent?alt=sse")
                        self.assertNotIn("stream", body)
                    else:
                        self.assertIs(body["stream"], True)
                    if protocol == "openai":
                        self.assertIs(body["stream_options"]["include_usage"], True)
                    else:
                        self.assertNotIn("stream_options", body)

    def test_openai_usage_after_finish_and_thoughts_ignored(self):
        usage = {"prompt_tokens": 10, "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": 4}}
        result = self.call(
            "openai",
            [
                {"choices": [{"delta": {"role": "assistant", "reasoning_content": "隐藏"}}]},
                {"choices": [{"delta": {"content": "白猫 "}}]},
                {"choices": [{"delta": {"content": "🐈"}, "finish_reason": "stop"}]},
                {"choices": [], "usage": usage},
                "[DONE]",
            ],
        )
        self.assertEqual((result.status, result.text), ("succeeded", "白猫 🐈"))
        self.assertEqual(result.raw_usage, usage)
        self.assertEqual(result.usage, TokenUsage(10, 4, None, 3, None, 13))

    def test_anthropic_merges_input_usage_and_cumulative_output(self):
        usage = {"input_tokens": 4, "cache_read_input_tokens": 5, "cache_creation_input_tokens": 1, "output_tokens": 1}
        result = self.call(
            "anthropic",
            [
                {"type": "message_start", "message": {"usage": usage}},
                {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "隐藏"}},
                {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
                {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "白"}},
                {"type": "ping"},
                {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "猫"}},
                {"type": "content_block_stop", "index": 1},
                {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 3}},
                {"type": "message_stop"},
            ],
        )
        self.assertEqual((result.status, result.text), ("succeeded", "白猫"))
        self.assertEqual(result.usage, TokenUsage(10, 5, 1, 3, None, 13))

    def test_gemini_validates_only_the_joined_annotation(self):
        _, schema = build_annotation_prompt("规则")
        scores = dict.fromkeys(schema["properties"]["scores"]["required"], 3)
        row = {
            "caption": "白猫",
            "fatal_defect": False,
            "scores": scores,
            "total_score": 75,
            "grade": "B",
            "decision": "复核",
            "reason": "遮挡",
        }
        text = json.dumps(row, ensure_ascii=False)
        split = text.index("猫")
        parts = [{"thought": True, "text": "隐藏"}, {"text": text[:split]}]
        usage = {"promptTokenCount": 10, "cachedContentTokenCount": 4, "candidatesTokenCount": 3, "totalTokenCount": 13}
        result = self.call(
            "gemini",
            [
                {"candidates": [{"content": {"parts": parts}}]},
                {
                    "candidates": [{"content": {"parts": [{"text": text[split:]}]}, "finishReason": "STOP"}],
                    "usageMetadata": usage,
                },
            ],
            annotation_schema=schema,
        )
        self.assertEqual((result.status, result.text), ("succeeded", text))
        self.assertEqual({"caption": result.annotation.caption, **result.annotation.attribute}, row)
        self.assertEqual(result.usage, TokenUsage(10, 4, None, 3, None, 13))

        invalid = {"content": {"parts": [{"text": "{}"}]}, "finishReason": "STOP"}
        result = self.call("gemini", [{"candidates": [invalid], "usageMetadata": usage}], annotation_schema=schema)
        self.assertEqual((result.status, result.text, result.annotation), ("failed", None, None))
        self.assertEqual(result.raw_usage, usage)

    def test_partial_or_failed_stream_never_produces_a_caption(self):
        openai = {"choices": [{"delta": {"content": "部分"}}]}
        anthropic = {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "部分"}}
        gemini = {"content": {"parts": [{"text": "部分"}]}}
        for protocol, events in (
            ("openai", [openai]),
            ("anthropic", [anthropic]),
            ("gemini", [{"candidates": [gemini]}]),
            ("openai", [openai, "invalid-json", "[DONE]"]),
            ("anthropic", [anthropic, {"type": "error", "error": {"message": "失败"}}, {"type": "message_stop"}]),
            ("gemini", [{"candidates": [{**gemini, "finishReason": "MAX_TOKENS"}]}]),
        ):
            with self.subTest(protocol=protocol, events=events):
                result = self.call(protocol, events)
                self.assertEqual((result.status, result.text, result.annotation), ("failed", None, None))
                self.assertTrue(result.error)
