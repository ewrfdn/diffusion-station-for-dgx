"""Offline tests for the annotation examples, provider payloads and model output."""

import json
import re
import unittest
from unittest.mock import patch

import httpx
from jsonschema import Draft202012Validator

from server.app.llm import adapters, client
from server.app.llm.annotation import parse_annotation
from server.app.llm.prompts import captioning
from server.app.utils.errors import ServiceError
from server.tests.test_llm_adapters import REFERENCE, TARGET, model


class TestCaptionAnnotation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prompt, cls.schema = captioning.build_annotation_prompt("用户配置的规则")
        cls.examples = re.findall(r"```json\n(.*?)\n```", cls.prompt, re.DOTALL)

    def test_reference_examples_and_schema_are_embedded_once(self):
        self.assertEqual(self.prompt.count("用户配置的规则"), 1)
        for filename in ("examples.md", "annotation.schema.json"):
            source = (captioning.REFERENCES_DIR / filename).read_text(encoding="utf-8").strip()
            self.assertEqual(self.prompt.count(source), 1)
        self.assertEqual(len(self.examples), 7)
        for text in self.examples:
            with self.subTest(reason=json.loads(text)["reason"]):
                parsed = parse_annotation(text, self.schema)
                self.assertEqual({"caption": parsed.caption, **parsed.attribute}, json.loads(text))

    def test_each_provider_requests_one_object_even_with_a_user_template_and_reference(self):
        original = json.dumps(self.schema)
        for protocol in ("openai", "anthropic", "gemini"):
            with self.subTest(protocol=protocol):
                _, _, payload = adapters.build_payload(
                    model(protocol),
                    self.prompt,
                    [REFERENCE],
                    TARGET,
                    prompt_role="user",
                    annotation_schema=self.schema,
                    max_output_tokens=812,
                )
                messages = payload["contents" if protocol == "gemini" else "messages"]
                parts = "parts" if protocol == "gemini" else "content"
                self.assertEqual(messages[0]["role"], "user")
                self.assertEqual(messages[0][parts][0]["text"], self.prompt)
                self.assertEqual(messages[-1][parts][-1]["text"], captioning.ANNOTATION_TARGET_TEXT)
                if protocol == "openai":
                    fmt = payload["response_format"]
                    self.assertEqual(fmt["type"], "json_schema")
                    self.assertTrue(fmt["json_schema"]["strict"])
                    schema = fmt["json_schema"]["schema"]
                elif protocol == "anthropic":
                    fmt = payload["output_config"]["format"]
                    self.assertEqual(fmt["type"], "json_schema")
                    schema = fmt["schema"]
                    for key in ("minimum", "maximum", "minLength"):
                        self.assertNotIn(key, json.dumps(schema))
                else:
                    config = payload["generationConfig"]
                    self.assertEqual(config["maxOutputTokens"], 812)
                    self.assertEqual(config["responseMimeType"], "application/json")
                    schema = config["responseJsonSchema"]
                self.assertNotIn("$schema", schema)
                self.assertEqual(schema["required"], self.schema["required"])
                validator = Draft202012Validator(schema)
                for text in self.examples:
                    validator.validate(json.loads(text))
                self.assertFalse(validator.is_valid([json.loads(self.examples[0])]))
                _, _, other = adapters.build_image_payload(model(protocol), "连接测试", [TARGET], 512)
                self.assertFalse({"response_format", "output_config"} & other.keys())
                self.assertNotIn("responseJsonSchema", other.get("generationConfig", {}))
        self.assertEqual(json.dumps(self.schema), original)

    def test_invalid_json_schema_and_inconsistent_scores_are_rejected(self):
        text = self.examples[0]
        row = json.loads(text)
        invalid = [
            "纯文本",
            f"```json\n{text}\n```",
            f"[{text}]",
            text + text,
            '{"caption": "重复",' + text[1:],
            json.dumps({k: v for k, v in row.items() if k != "grade"}),
        ]
        for changes in (
            {"caption": "  "},
            {"caption": None},
            {"reason": "\t"},
            {"fatal_defect": None},
            {"caption": "\ud800"},
            {"reason": "\udfff"},
            {"grade": "S"},
            {"total_score": 87},
            {"total_score": 88.0},
            {"decision": "复核"},
            {"fatal_defect": True},
            {"image_id": 10},
            {"scores": dict.fromkeys(row["scores"])},
            *({"scores": {**row["scores"], "clarity": value}} for value in (None, True, "4", 4.0, 5)),
        ):
            invalid.append(json.dumps({**row, **changes}))
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(ServiceError):
                parse_annotation(value, self.schema)

    def test_cache_retry_keeps_schema_and_invalid_response_records_token_usage(self):
        requests = []
        attempts = []

        def send(request):
            requests.append(json.loads(request.content))
            if len(requests) == 1:
                return httpx.Response(400, json={"error": "unsupported prompt_cache_key"})
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "不是 JSON"}}],
                    "usage": {"prompt_tokens": 45, "completion_tokens": 7},
                },
            )

        with httpx.Client(transport=httpx.MockTransport(send)) as http:
            result = client.caption_image(
                model("openai"),
                self.prompt,
                [],
                TARGET,
                annotation_schema=self.schema,
                cache_key="cache",
                client=http,
                on_attempt=attempts.append,
            )
        self.assertEqual(len(requests), 2)
        self.assertNotIn("prompt_cache_key", requests[-1])
        self.assertEqual(requests[0]["response_format"], requests[-1]["response_format"])
        self.assertEqual(attempts, [result])
        self.assertEqual((result.status, result.text, result.usage.total_tokens), ("failed", None, 52))
        self.assertIn("JSON", result.error)

    def test_missing_reference_files_fail_before_scheduling(self):
        with (
            patch.object(captioning, "REFERENCES_DIR", captioning.REFERENCES_DIR / "missing"),
            self.assertRaisesRegex(ServiceError, "references"),
        ):
            captioning.build_annotation_prompt("模板")
