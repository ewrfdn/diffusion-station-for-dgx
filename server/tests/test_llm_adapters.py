"""Offline contracts for the three multimodal LLM protocols."""

import hashlib
import json
import unittest
from dataclasses import replace
from unittest.mock import patch

from server.app.llm import adapters, client
from server.app.llm.prompts import captioning, connection, preference_review
from server.app.schemas import llm
from server.app.utils.errors import ServiceError

REFERENCE = llm.ReferencePart(1, "红色", llm.EncodedImage("image/png", "cmVm", "1" * 64))
TARGET = llm.EncodedImage("image/jpeg", "dGFyZ2V0", "2" * 64)
VERSION = {"anthropic-version": "2023-06-01"}


def model(protocol, auth="default"):
    endpoint = llm.PROTOCOL_DEFAULTS[protocol][1]
    return llm.ConfiguredModel(protocol, "https://example.invalid", endpoint, "demo/v1", "test", auth_type=auth)


class TestLlmAdapters(unittest.TestCase):
    def test_review_digest_covers_instructions_only(self):
        text = '换行\n"带引号的提示词"'
        for kind in ("pairwise", "rewards"):
            with self.subTest(kind=kind):
                review = preference_review.build_prompt(kind, count=2, prompt=text)
                self.assertIsNone(review.system_prompt)
                self.assertEqual(review.metadata()["template_version"], "hands-v1")
                instructions, data = review.user_prompt.rsplit("\n", 1)
                self.assertEqual(json.loads(data), {"count": 2, "prompt": text})
                self.assertEqual(review.template_sha256, hashlib.sha256(instructions.encode()).hexdigest())
                other = preference_review.build_prompt(kind, count=4, prompt="另一条")
                self.assertEqual(review.template_sha256, other.template_sha256)

    def test_ordered_reviews_keep_system_rules_separate_from_images_across_protocols(self):
        for protocol in ("openai", "anthropic", "gemini"):
            with self.subTest(protocol=protocol):
                _, _, body = adapters.build_image_payload(
                    model(protocol), "评审数据", [REFERENCE.image, TARGET], 512, system_prompt="评审规则"
                )
                if protocol == "gemini":
                    self.assertEqual(body["systemInstruction"], {"parts": [{"text": "评审规则"}]})
                    blocks = body["contents"][0]["parts"]
                else:
                    if protocol == "openai":
                        self.assertEqual(body["messages"][0], {"role": "system", "content": "评审规则"})
                    else:
                        self.assertEqual(body["system"], "评审规则")
                    blocks = body["messages"][-1]["content"]
                self.assertEqual(len(blocks), 3)
                self.assertEqual(blocks[0]["text"], "评审数据")
                self.assertIn(REFERENCE.image.base64_data, str(blocks[1]))
                self.assertIn(TARGET.base64_data, str(blocks[2]))

    def test_connection_check_uses_the_shared_prompt(self):
        with patch.object(client, "generate_from_image") as send:
            client.test_image_request(model("openai"))
        self.assertEqual(send.call_args.args[1], connection.IMAGE_TEST_PROMPT)

    def test_openai_image_and_optional_cache_key(self):
        cfg = model("openai")
        url, headers, body = adapters.build_payload(cfg, "规则", [], TARGET, cache_key="prefix", max_output_tokens=42)
        self.assertEqual(url, "https://example.invalid/chat/completions")
        self.assertEqual(headers, {"Authorization": "Bearer test"})
        self.assertEqual(body["max_completion_tokens"], 42)
        self.assertEqual(body["messages"][0], {"role": "system", "content": "规则"})
        self.assertEqual(body["messages"][1]["content"][0]["image_url"]["url"], "data:image/jpeg;base64,dGFyZ2V0")
        self.assertEqual(body["prompt_cache_key"], "prefix")
        _, _, retry = adapters.build_payload(cfg, "规则", [], TARGET, cache_key="prefix", include_cache_key=False)
        self.assertNotIn("prompt_cache_key", retry)

    def test_anthropic_caches_only_the_shared_prefix(self):
        url, headers, body = adapters.build_payload(
            model("anthropic"), "规则", [REFERENCE], TARGET, max_output_tokens=42
        )
        self.assertEqual(url, "https://example.invalid/messages")
        self.assertEqual(headers, {**VERSION, "x-api-key": "test"})
        self.assertEqual(body["max_tokens"], 42)
        self.assertEqual(body["system"], "规则")
        reference, _, target = body["messages"]
        self.assertEqual(reference["content"][-1]["cache_control"], {"type": "ephemeral"})
        self.assertEqual(reference["content"][-1]["source"]["data"], "cmVm")
        image = target["content"][0]
        self.assertEqual(image["source"], {"type": "base64", "media_type": "image/jpeg", "data": "dGFyZ2V0"})
        self.assertNotIn("cache_control", image)

    def test_gemini_quotes_model_name_and_encodes_inline_data(self):
        url, headers, body = adapters.build_payload(model("gemini"), "规则", [], TARGET, max_output_tokens=42)
        self.assertEqual(url, "https://example.invalid/models/demo%2Fv1:generateContent")
        self.assertEqual(headers, {"x-goog-api-key": "test"})
        self.assertEqual(body["generationConfig"], {"maxOutputTokens": 42})
        self.assertEqual(body["systemInstruction"], {"parts": [{"text": "规则"}]})
        image = body["contents"][0]["parts"][0]["inlineData"]
        self.assertEqual(image, {"mimeType": "image/jpeg", "data": "dGFyZ2V0"})

    def test_user_prompt_with_reference_precedes_the_target(self):
        for protocol in ("openai", "anthropic", "gemini"):
            with self.subTest(protocol=protocol):
                _, _, body = adapters.build_payload(model(protocol), "规则", [REFERENCE], TARGET, prompt_role="user")
                self.assertFalse({"system", "systemInstruction"} & body.keys())
                messages = body["contents" if protocol == "gemini" else "messages"]
                reply = "model" if protocol == "gemini" else "assistant"
                self.assertEqual([m["role"] for m in messages], ["user", reply, "user"])
                blocks = messages[0]["parts" if protocol == "gemini" else "content"]
                self.assertEqual(blocks[0]["text"], "规则")
                self.assertEqual(blocks[1]["text"], captioning.REFERENCE_INTRO_TEXT)
                self.assertEqual(blocks[-2]["text"], captioning.reference_label(REFERENCE))
                ack = messages[1]["parts"][0]["text"] if protocol == "gemini" else messages[1]["content"]
                self.assertEqual(ack, captioning.USER_PROMPT_WITH_REFS_ACK_TEXT)
                target = messages[2]["parts" if protocol == "gemini" else "content"]
                self.assertEqual(target[-1]["text"], captioning.USER_TARGET_PROMPT_TEXT)

    def test_explicit_auth_replaces_the_protocol_default(self):
        bearer = {"Authorization": "Bearer test"}
        self.assertEqual(adapters.build_headers(model("anthropic", "bearer")), {**VERSION, **bearer})
        self.assertEqual(adapters.build_headers(model("gemini", "both")), {**bearer, "x-api-key": "test"})
        self.assertEqual(adapters.build_headers(model("openai", "x-goog-api-key")), {"x-goog-api-key": "test"})
        self.assertEqual(adapters.build_headers(model("openai", "x-api-key")), {"x-api-key": "test"})

    def test_response_ignores_non_text_and_private_thoughts(self):
        first, last = {"type": "text", "text": " A"}, {"type": "text", "text": "B "}
        cases = {
            "openai": {"choices": [{"message": {"content": [first, {"type": "image"}, last]}}]},
            "anthropic": {"content": [first, {"type": "thinking", "text": "hidden"}, last]},
            "gemini": {"candidates": [{"content": {"parts": [first, {"text": "hidden", "thought": True}, last]}}]},
        }
        for protocol, response in cases.items():
            with self.subTest(protocol=protocol):
                self.assertEqual(adapters.parse_response_text(protocol, response), "A\nB")
                with self.assertRaises(ServiceError) as error:
                    adapters.parse_response_text(protocol, {})
                self.assertEqual(error.exception.status_code, 502)

    def test_usage_keeps_original_receipts_and_protocol_specific_totals(self):
        openai = {
            "prompt_tokens": 10,
            "completion_tokens": 3,
            "prompt_tokens_details": {"cached_tokens": 4},
            "completion_tokens_details": {"reasoning_tokens": 2},
        }
        claude = {"input_tokens": 4, "cache_read_input_tokens": 5, "cache_creation_input_tokens": 1, "output_tokens": 3}
        gemini = {
            "promptTokenCount": 10,
            "cachedContentTokenCount": 4,
            "candidatesTokenCount": 3,
            "thoughtsTokenCount": 2,
            "totalTokenCount": 15,
        }
        for protocol, raw, expected in (
            ("openai", openai, llm.TokenUsage(10, 4, None, 3, 2, 13)),
            ("anthropic", claude, llm.TokenUsage(10, 5, 1, 3, None, 13)),
            ("gemini", gemini, llm.TokenUsage(10, 4, None, 3, 2, 15)),
        ):
            with self.subTest(protocol=protocol):
                field = "usageMetadata" if protocol == "gemini" else "usage"
                self.assertEqual(adapters.parse_usage(protocol, {field: raw}), (expected, raw))
                self.assertEqual(adapters.parse_usage(protocol, {}), (llm.TokenUsage(), None))

    def test_prefix_hash_preserves_existing_keys_and_distinguishes_role_and_image(self):
        digest = adapters.compute_prefix_hash("规则", [REFERENCE])
        self.assertEqual(digest, "82ef8a231f95a77352c821edd433492808381588debb7f114c9be8f5d2a60dfc")
        self.assertNotEqual(digest, adapters.compute_prefix_hash("规则", [REFERENCE], prompt_role="user"))
        changed = replace(REFERENCE, image=replace(REFERENCE.image, sha256="3" * 64))
        self.assertNotEqual(digest, adapters.compute_prefix_hash("规则", [changed]))
