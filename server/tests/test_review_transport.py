"""Offline accounting for one ordered, multi-image model request."""

import hashlib
import json
import unittest
from contextlib import nullcontext
from dataclasses import replace
from unittest.mock import patch

import httpx

from server.app.llm import client
from server.app.schemas.llm import TokenUsage
from server.app.utils.errors import ServiceError
from server.tests.test_llm_adapters import REFERENCE, TARGET, model


def response(status=200, **kwargs):
    return httpx.Response(status, request=httpx.Request("POST", "https://example.invalid"), **kwargs)


def stream(*events):
    data = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    return nullcontext(response(headers={"Content-Type": "text/event-stream"}, text=data))


class TestReviewTransport(unittest.TestCase):
    def test_one_call_keeps_order_and_reports_only_usage(self):
        prompt = "私密提示词"
        usage = {
            "prompt_tokens": 10,
            "completion_tokens": 3,
            "prompt_tokens_details": {"cached_tokens": 4},
            "completion_tokens_details": {"reasoning_tokens": 2},
        }
        body = {
            "choices": [{"message": {"content": " private response "}}],
            "usage": {**usage, "debug": "private response", "total_tokens": "private"},
        }
        attempts = []
        with (
            patch.object(client.httpx, "post", return_value=response(json=body)) as send,
            patch.object(client.time, "perf_counter", side_effect=[10, 10.125]),
        ):
            text = client.generate_from_images(
                model("openai"), prompt, [REFERENCE.image, TARGET], on_attempt=attempts.append
            )
        self.assertEqual(text, "private response")
        send.assert_called_once()
        blocks = send.call_args.kwargs["json"]["messages"][0]["content"]
        self.assertEqual(
            [block["image_url"]["url"] for block in blocks[1:]],
            [
                "data:image/png;base64,cmVm",
                "data:image/jpeg;base64,dGFyZ2V0",
            ],
        )
        (call,) = attempts
        self.assertEqual((call.attempt, call.status, call.http_status, call.latency_ms), (1, "succeeded", 200, 125))
        self.assertLessEqual(call.started_at, call.finished_at)
        self.assertEqual(call.prefix_hash, hashlib.sha256(prompt.encode()).hexdigest())
        self.assertEqual(call.usage, TokenUsage(10, 4, None, 3, 2, 13))
        self.assertEqual(call.raw_usage, usage)
        self.assertIsNone(call.error)
        self.assertIsNone(call.text)
        self.assertNotIn(prompt, repr(call))
        self.assertNotIn("private", repr(call))

    def test_stream_merges_anthropic_usage(self):
        events = stream(
            {"type": "message_start", "message": {"usage": {"input_tokens": 8, "cache_read_input_tokens": 2}}},
            {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "结果"}},
            {"type": "message_delta", "usage": {"output_tokens": 3}},
            {"type": "message_stop"},
        )
        attempts = []
        with patch.object(client.httpx, "stream", return_value=events) as send:
            text = client.generate_from_images(
                replace(model("anthropic"), stream=True), "提示词", [TARGET], on_attempt=attempts.append
            )
        send.assert_called_once()
        self.assertEqual(text, "结果")
        (call,) = attempts
        self.assertEqual((call.status, call.http_status), ("succeeded", 200))
        self.assertEqual(call.usage, TokenUsage(10, 2, None, 3, None, 13))

    def test_truncated_stream_keeps_partial_usage(self):
        events = stream({"usageMetadata": {"promptTokenCount": 10, "thoughtsTokenCount": 1}})
        attempts = []
        with patch.object(client.httpx, "stream", return_value=events), self.assertRaises(ServiceError) as caught:
            client.generate_from_images(
                replace(model("gemini"), stream=True), "提示词", [TARGET], on_attempt=attempts.append
            )
        (call,) = attempts
        self.assertEqual((call.status, call.http_status, caught.exception.status_code), ("failed", 200, 502))
        self.assertEqual(call.error, str(caught.exception))
        self.assertEqual(call.usage, TokenUsage(input_tokens=10, reasoning_tokens=1))

    def test_bad_response_or_connection_records_once_and_redacts_errors(self):
        for result, code, http_status, tokens in (
            (response(429, text="private provider error"), 502, 429, None),
            (response(500, json={"error": "private", "usage": {"prompt_tokens": 4}}), 502, 500, 4),
            (response(text="private invalid JSON"), 502, 200, None),
            (response(json={"usage": {"prompt_tokens": 9}, "error": "private"}), 502, 200, 9),
            (httpx.ReadTimeout("private timeout"), 504, None, None),
            (httpx.ConnectError("private URL"), 502, None, None),
        ):
            attempts = []
            with self.subTest(result=result), patch.object(client.httpx, "post", side_effect=[result]) as send:
                with self.assertRaises(ServiceError) as caught:
                    client.generate_from_images(model("openai"), "提示词", [TARGET], on_attempt=attempts.append)
                send.assert_called_once()
                (call,) = attempts
                self.assertEqual(caught.exception.status_code, code)
                self.assertEqual(
                    (call.status, call.http_status, call.usage.input_tokens), ("failed", http_status, tokens)
                )
                self.assertEqual(call.error, str(caught.exception))
                self.assertNotIn("private", repr(call))

    def test_stream_timeout_after_headers_keeps_http_status_and_usage(self):
        def chunks():
            yield b'data: {"usage":{"prompt_tokens":14},"choices":[]}\n\n'
            raise httpx.ReadTimeout("private connection error")

        events = response(headers={"Content-Type": "text/event-stream"}, content=chunks())
        attempts = []
        with (
            patch.object(client.httpx, "stream", return_value=nullcontext(events)),
            self.assertRaises(ServiceError) as caught,
        ):
            client.generate_from_images(
                replace(model("openai"), stream=True), "提示词", [TARGET], on_attempt=attempts.append
            )
        (call,) = attempts
        self.assertEqual((call.status, call.http_status, caught.exception.status_code), ("failed", 200, 504))
        self.assertEqual(call.usage.input_tokens, 14)
        self.assertNotIn("private", repr(call))

    def test_no_callback_still_returns_text_or_raises(self):
        success = response(json={"content": [{"type": "text", "text": "ok"}]})
        with patch.object(client.httpx, "post", side_effect=[success, response(403)]):
            self.assertEqual(client.generate_from_images(model("anthropic"), "提示词", [TARGET]), "ok")
            with self.assertRaisesRegex(ServiceError, "HTTP 403"):
                client.generate_from_images(model("anthropic"), "提示词", [TARGET])
