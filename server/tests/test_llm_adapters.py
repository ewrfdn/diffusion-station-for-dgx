"""Offline contracts for the three multimodal LLM protocols."""

import json
import unittest
from dataclasses import replace
from unittest.mock import patch

from server.app.llm import adapters, client
from server.app.llm.prompts import captioning, connection, preference_review
from server.app.schemas import llm
from server.app.schemas.preferences import JudgeVote
from server.app.utils.errors import ServiceError

REFERENCE = llm.ReferencePart(1, "红色", llm.EncodedImage("image/png", "cmVm", "1" * 64))
TARGET = llm.EncodedImage("image/jpeg", "dGFyZ2V0", "2" * 64)
VERSION = {"anthropic-version": "2023-06-01"}


def model(protocol, auth="default"):
    endpoint = llm.PROTOCOL_DEFAULTS[protocol][1]
    return llm.ConfiguredModel(protocol, "https://example.invalid", endpoint, "demo/v1", "test", auth_type=auth)


class TestLlmAdapters(unittest.TestCase):
    def test_review_digest_covers_protocol_and_criteria_but_not_inputs(self):
        text = '换行\n"带引号的提示词"'
        review = preference_review.build_prompt(count=2, prompt=text)
        self.assertEqual(review.metadata()["template_version"], "dpo-scores-v1")
        self.assertEqual(json.loads(review.user_prompt), {"count": 2, "prompt": text})
        # Each frozen protocol narrows the general parser's one-to-32 score range.
        multi_schema = JudgeVote.model_json_schema()
        multi_schema["$defs"]["ScoredVote"]["properties"]["scores"]["minItems"] = 2
        self.assertEqual(json.loads(review.system_prompt.splitlines()[1]), multi_schema)
        single = preference_review.build_prompt(count=1, prompt=text)
        single_schema = JudgeVote.model_json_schema()
        single_schema["$defs"]["ScoredVote"]["properties"]["scores"]["maxItems"] = 1
        self.assertEqual(json.loads(single.system_prompt.splitlines()[1]), single_schema)
        self.assertNotEqual(single.template_sha256, review.template_sha256)
        self.assertEqual(review.instructions, "")
        other = preference_review.build_prompt(count=4, prompt="另一条")
        self.assertEqual(review.template_sha256, other.template_sha256)
        custom = replace(review, template_id=1, instructions="只看背景")
        self.assertNotEqual(review.template_sha256, custom.template_sha256)
        self.assertNotEqual(custom.template_sha256, replace(custom, prompt_role="user").template_sha256)
        digest = review.template_sha256
        with patch.object(preference_review, "SYSTEM_PROMPT", "不同的输出格式"):
            self.assertNotEqual(review.template_sha256, digest)

    def test_batch_snapshot_rejects_old_protocol_or_changed_criteria(self):
        review = preference_review.build_prompt(count=2, prompt="原词")
        snapshot = {**review.metadata(), "instructions": review.instructions}
        restore = preference_review.ReviewPrompt.from_snapshot
        self.assertEqual(restore(snapshot, 2, "原词"), review)
        for change in (
            {"template_version": "hands-v1"}, {"template_version": "detail-first-v1"},
            {"template_version": "dpo-v1"}, {"instructions": "新标准"}, {"prompt_role": "user"},
        ):
            with self.subTest(change=change), self.assertRaisesRegex(ServiceError, "新建任务") as caught:
                restore({**snapshot, **change}, 2, "原词")
            self.assertEqual(caught.exception.status_code, 409)

    def test_ordered_reviews_keep_system_rules_separate_from_images_across_protocols(self):
        prompt = preference_review.build_prompt(count=2, prompt="原始提示词")
        for protocol in ("openai", "anthropic", "gemini"):
            with self.subTest(protocol=protocol):
                _, _, body = adapters.build_image_payload(
                    model(protocol), prompt.user_prompt, [REFERENCE.image, TARGET], 512,
                    system_prompt=prompt.system_prompt,
                )
                if protocol == "gemini":
                    self.assertEqual(body["systemInstruction"], {"parts": [{"text": prompt.system_prompt}]})
                    blocks = body["contents"][0]["parts"]
                else:
                    if protocol == "openai":
                        self.assertEqual(body["messages"][0], {"role": "system", "content": prompt.system_prompt})
                    else:
                        self.assertEqual(body["system"], prompt.system_prompt)
                    blocks = body["messages"][-1]["content"]
                self.assertEqual(len(blocks), 3)
                self.assertEqual(blocks[0]["text"], prompt.user_prompt)
                self.assertIn(REFERENCE.image.base64_data, str(blocks[1]))
                self.assertIn(TARGET.base64_data, str(blocks[2]))

    def test_connection_check_uses_the_shared_prompt(self):
        with patch.object(client, "generate_from_image") as send:
            client.test_image_request(model("openai"))
        self.assertEqual(send.call_args.args[1], connection.IMAGE_TEST_PROMPT)

    def test_annotation_defaults_and_connection_probe_have_separate_output_limits(self):
        for protocol, key in (
            ("openai", "max_completion_tokens"), ("anthropic", "max_tokens"), ("gemini", "maxOutputTokens"),
        ):
            for stream in (True, False):
                with self.subTest(protocol=protocol, stream=stream):
                    cfg = replace(model(protocol), stream=stream)
                    _, _, payload = adapters.build_payload(cfg, "规则", [], TARGET)
                    self.assertEqual(payload.get("generationConfig", payload)[key], 100_000)
                    with patch.object(client, "generate_from_images") as send:
                        client.test_image_request(cfg)
                    self.assertEqual(send.call_args.kwargs["max_tokens"], 512)
                    self.assertEqual(send.call_args.kwargs["timeout"], client.TEST_TIMEOUT)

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
