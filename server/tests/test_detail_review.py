"""Absolute per-image scores over the single and batch routes with a local judge."""

import json
import time
from base64 import b64decode
from unittest import TestCase
from unittest.mock import patch

from jsonschema import Draft202012Validator

from server.app.llm.preference_review import _parse_vote
from server.app.llm.prompts.preference_review import SYSTEM_PROMPT, TEMPLATE_VERSION
from server.app.schemas.llm import ConfiguredModel
from server.app.utils.errors import ServiceError
from server.tests.test_evaluations import sha
from server.tests.test_preference_templates import TEMPLATES, reply
from server.tests.test_preferences import PreferenceFixture

# Even an exact legacy protocol marker in the template must be ordinary text.
INSTRUCTIONS = "评分协议 detail-first-v1\n只看服饰细节和用色。\n"
NAME = "我的 DPO 评审"


def sample():
    return {
        "decision": "scored",
        "scores": [
            {"i": 1, "score": 0, "evidence": "服装轮廓破碎", "components": {"服饰": 0, "用色": None}},
            {"i": 2, "score": 73.5, "evidence": "衣摆自然，色彩偏暗", "components": {"服饰": 96.5, "用色": 61}},
            {"i": 3, "score": 73.5, "evidence": "衣摆有瑕疵，用色准确", "components": {}},
            {"i": 4, "score": 100, "evidence": "服饰细节和用色均合适"},
        ],
    }


class ScoreContractTest(TestCase):
    def test_schema_accepts_custom_dimensions_and_skip_but_excludes_extra_fields(self):
        schema = json.loads(SYSTEM_PROMPT.splitlines()[1])
        Draft202012Validator.check_schema(schema)
        validator = Draft202012Validator(schema)
        validator.validate(sample())
        validator.validate({"decision": "skip", "evidence": "整组无法识别"})
        self.assertFalse(validator.is_valid({"decision": "skip"}))
        self.assertFalse(validator.is_valid({**sample(), "chosen": 1}))
        for invalid in (
            {"i": True}, {"score": True}, {"score": 100.1}, {"score": -1}, {"score": "4"},
            {"evidence": "   "}, {"evidence": "超" * 201}, {"candidate_id": "private"},
            {"components": None}, {"components": {" ": 0}}, {"components": {"服饰": True}},
            {"components": {"服饰": 101}}, {"components": {"服饰": -0.1}},
        ):
            with self.subTest(invalid=invalid):
                data = sample()
                data["scores"][1].update(invalid)
                self.assertFalse(validator.is_valid(data))
                with self.assertRaises(ServiceError):
                    _parse_vote(json.dumps(data), ["a", "b", "c", "d"])

    def test_rejects_ambiguous_json_invalid_numbers_and_unstorable_text(self):
        text = json.dumps(sample())
        for invalid in (
            text.replace('"i": 1', '"i": 4, "i": 1'),
            text.replace('"score": 0', '"score": NaN'),
            text.replace('"score": 0', '"score": 1e999'),
            text.replace('96.5', 'Infinity'),
            r'{"decision":"skip","evidence":"\ud800"}',
            '{"decision":"skip","evidence":"原因","decision":"skip"}',
            text + text,
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ServiceError) as caught:
                _parse_vote(invalid, ["a", "b", "c", "d"])
            self.assertEqual(caught.exception.status_code, 502)


class AbsoluteReviewTest(PreferenceFixture):
    def setUp(self):
        super().setUp()
        self.batch(images_per_prompt=4)
        for i in range(4):
            self.publish(i)
        self.jobs = self.url + "/review-tasks"
        self.scope = {"model_id": 7, "prompt_item_ids": [self.p]}
        self.single = {"model_id": 7, "prompt_item_id": self.p, "expected_revision": 0}
        self.template_id = self.create_template(NAME)
        model = ConfiguredModel("openai", "https://example.invalid", "/chat", "judge", "ignored", id=7)
        self.enterContext(patch.object(self.client.app.state.llm, "resolve", return_value=model))
        self.send = self.enterContext(patch("server.app.llm.client.httpx.post"))

    def create_template(self, name, **changes):
        response = self.client.post(TEMPLATES, json={
            "name": name, "template_type": "dpo", "content": INSTRUCTIONS, "role": "system", **changes,
        })
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()["id"]

    def replace_template(self, template_id, **changes):
        response = self.client.put(f"{TEMPLATES}/{template_id}", json={
            "name": "新版画风", "template_type": "dpo", "content": "仅评价发饰", "role": "system", **changes,
        })
        self.assertEqual(response.status_code, 200, response.text)

    def judge(self, output, status=200, **changes):
        self.send.return_value = reply(json.dumps(output, ensure_ascii=False))
        response = self.client.post(
            self.url + "/model-review", json={**self.single, "template_id": self.template_id, **changes}
        )
        self.assertEqual(response.status_code, status, response.text)
        return response.json()

    def preview(self, **changes):
        response = self.client.post(self.jobs + "/preview", json={**self.scope, **changes})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def wait_for(self, task_id, expected):
        deadline = time.monotonic() + 10
        while True:
            (task,) = self.client.get(self.jobs).json()["items"]
            self.assertEqual(task["id"], task_id)
            if task["status"] in {"succeeded", "failed"} or time.monotonic() >= deadline:
                self.assertEqual(task["status"], expected, task)
                return task
            time.sleep(0.02)

    def sent_order(self, role="system"):
        self.assertEqual(self.send.call_args.kwargs["json"]["max_completion_tokens"], 100_000)
        system, user = self.send.call_args.kwargs["json"]["messages"]
        self.assertEqual(user["role"], "user")
        text, *images = user["content"]
        expected = SYSTEM_PROMPT + ("\n\n" + INSTRUCTIONS if role == "system" else "")
        self.assertEqual(system, {"role": "system", "content": expected})
        inputs = text["text"]
        if role == "user":
            instructions, inputs = inputs.rsplit("\n\n", 1)
            self.assertEqual(instructions, INSTRUCTIONS)
        self.assertEqual(json.loads(inputs), {"count": 4, "prompt": self.group["params"]["prompts"][0]["text"]})
        # Match bytes sent to the judge against the actual stored images without relying on display_order.
        by_sha = {item["file_sha256"]: item["id"] for item in self.candidates(self.p)["items"]}
        order = [by_sha[sha(b64decode(block["image_url"]["url"].split(",", 1)[1]))] for block in images]
        self.assertCountEqual(order, by_sha.values())
        return order

    def test_single_request_maps_scores_and_unmodified_evidence_to_real_images(self):
        rating = sample()
        vote = self.judge(rating)
        self.replace_template(self.template_id)
        self.assertEqual(self.judge(rating), vote)
        self.send.assert_called_once()
        order = self.sent_order()
        data = vote["validate_json"]
        self.assertEqual(vote["kind"], "rewards")
        self.assertEqual(data["display_order"], order)
        self.assertEqual(data["decision"], "scored")
        self.assertFalse({"chosen_id", "rejected_id"} & data.keys())
        self.assertEqual([s["candidate_id"] for s in data["scores"]], order)
        self.assertEqual([s["reward"] for s in data["scores"]], [0, 0.735, 0.735, 1])
        context = data["judge_context"]
        self.assertEqual(context["template_version"], TEMPLATE_VERSION)
        self.assertEqual((context["template_id"], context["template_name"]), (self.template_id, NAME))
        (call,) = self.client.get("/api/llm-calls").json()["items"]
        self.assertEqual((call["template_id"], call["template_name"]), (self.template_id, NAME))
        self.assertEqual(call["prefix_hash"], context["template_sha256"])
        for candidate_id, item, row in zip(order, rating["scores"], context["breakdown"], strict=True):
            self.assertEqual(row, {
                "candidate_id": candidate_id, "score": item["score"], "evidence": item["evidence"],
                "components": item.get("components", {}),
            })
        self.assertEqual(self.candidates(self.p)["annotations"], [vote])

    def test_default_has_same_contract_no_criteria_and_preserves_equal_absolute_scores(self):
        default = self.preview()
        stale = self.client.post(
            self.jobs, json={**self.scope, "template_id": self.template_id, "preview_token": default["preview_token"]}
        )
        self.assertEqual(stale.status_code, 409, stale.text)
        self.send.assert_not_called()
        rating = sample()
        for row in rating["scores"]:
            row["score"] = 24
        vote = self.judge(rating, template_id=None)["validate_json"]
        self.assertEqual(vote["judge_context"]["template_version"], TEMPLATE_VERSION)
        self.assertEqual([s["reward"] for s in vote["scores"]], [0.24] * 4)
        self.assertEqual(self.sent_order(role=None), vote["display_order"])
        for token in ("手部", "画风", "60/40", "detail-first", "chosen", "rejected"):
            self.assertNotIn(token, SYSTEM_PROMPT)
        self.assertEqual(self.preview()["skip_reasons"], {"model": 1})
        self.assertEqual(self.preview(template_id=self.template_id)["skip_reasons"], {"model": 1})
        self.assertEqual(self.preview(template_id=self.template_id, skip_annotated=False)["eligible"], 1)
        skip = self.judge({"decision": "skip", "evidence": "整组无法识别"}, expected_revision=1)["validate_json"]
        self.assertEqual((skip["decision"], skip["evidence"]), ("skip", "整组无法识别"))
        self.assertNotIn("scores", skip)
        self.assertNotIn("breakdown", skip["judge_context"])

    def test_old_formats_and_missing_or_out_of_order_scores_fail_without_votes(self):
        rows = sample()["scores"]
        for invalid in (
            {"decision": "pair", "chosen": 1, "rejected": 2},
            {"decision": "scored", "scores": [0, 1, 0.5, 0.5]},
            {"decision": "tie"},
            {"decision": "skip"},
            {"requirements": ["主体"], "items": [{"fatal": True}] * 4},
            {"decision": "scored", "scores": rows[:-1]},
            {"decision": "scored", "scores": [rows[1], rows[0], *rows[2:]]},
            {"decision": "scored", "scores": [rows[0], *rows[:3]]},
            {"decision": "scored", "scores": [*rows, {**rows[0], "i": 5}]},
        ):
            with self.subTest(invalid=invalid):
                self.judge(invalid, 502)
        self.assertEqual(self.candidates(self.p)["annotations"], [])
        calls = self.client.get("/api/llm-calls").json()
        self.assertEqual(calls["total"], self.send.call_count)
        self.assertTrue(all(c["status"] == "failed" for c in calls["items"]))

    def test_caption_cannot_be_used_as_dpo_even_with_identical_instructions(self):
        caption_id = self.create_template("单图", template_type="caption")
        for path, body in (
            (self.url + "/model-review", self.single),
            (self.jobs + "/preview", self.scope),
            (self.jobs, {**self.scope, "preview_token": "a" * 64}),
        ):
            result = self.client.post(path, json={**body, "template_id": caption_id})
            self.assertEqual(result.status_code, 422, result.text)
        self.send.assert_not_called()

    def test_retry_of_legacy_batch_requires_new_task_without_another_provider_call(self):
        self.send.return_value = reply("not JSON")
        preview = self.preview()
        created = self.client.post(self.jobs, json={**self.scope, "preview_token": preview["preview_token"]})
        self.assertEqual(created.status_code, 201, created.text)
        task_id = created.json()["id"]
        failed = self.wait_for(task_id, "failed")
        self.assertEqual(failed["call_count"], 1)

        # Simulate a failed batch persisted before the server upgrade. Even a
        # matching digest must not let the queue dispatch an old contract.
        with self.db:
            self.db.execute(
                """UPDATE tasks SET params_json=json_set(params_json,
                   '$.kind','pairwise','$.snapshot.template_version','hands-v1') WHERE id=?""",
                (task_id,),
            )
        self.client.post(f"{self.jobs}/{task_id}/retry", json={}).raise_for_status()
        retried = self.wait_for(task_id, "failed")
        self.assertIn("新建任务", retried["items"][0]["error"])
        self.assertEqual(retried["items"][0]["call_ids"], failed["items"][0]["call_ids"])
        self.assertEqual(retried["items"][0]["attempts"], failed["items"][0]["attempts"])
        self.assertEqual(self.candidates(self.p)["annotations"], [])
        self.send.assert_called_once()

    def test_batch_retry_keeps_frozen_user_template_and_original_order(self):
        name = "我的用户提示词"
        selected = self.create_template(name, role="user")
        self.send.side_effect = [reply("not JSON"), reply(json.dumps(sample(), ensure_ascii=False))]
        preview = self.preview(template_id=selected)
        self.assertEqual(preview["template_name"], name)
        response = self.client.post(
            self.jobs, json={**self.scope, "template_id": selected, "preview_token": preview["preview_token"]}
        )
        self.assertEqual(response.status_code, 201, response.text)
        task_id = response.json()["id"]
        failed = self.wait_for(task_id, "failed")
        self.assertEqual((failed["failed"], failed["call_count"]), (1, 1))
        self.assertEqual(self.candidates(self.p)["annotations"], [])
        self.replace_template(selected)
        self.client.post(f"{self.jobs}/{task_id}/retry", json={}).raise_for_status()
        done = self.wait_for(task_id, "succeeded")
        self.assertEqual((done["succeeded"], done["call_count"]), (1, 2))
        self.assertEqual((done["template_id"], done["template_name"]), (selected, name))
        first, retry = self.send.call_args_list
        for call in (first, retry):
            self.assertEqual(call.kwargs["json"]["max_completion_tokens"], 100_000)
        self.assertEqual(first.kwargs["json"]["messages"], retry.kwargs["json"]["messages"])
        (vote,) = self.candidates(self.p)["annotations"]
        self.assertEqual(vote["llm_call_id"], done["items"][0]["call_ids"][-1])
        data = vote["validate_json"]
        context = data["judge_context"]
        self.assertEqual(context["template_version"], TEMPLATE_VERSION)
        self.assertEqual((context["template_id"], context["template_name"]), (selected, name))
        self.assertEqual(context["prompt_role"], "user")
        order = self.sent_order(role="user")
        self.assertEqual([r["candidate_id"] for r in context["breakdown"]], order)
        self.assertEqual([r["candidate_id"] for r in data["scores"]], order)
        self.assertEqual([r["reward"] for r in data["scores"]], [0, 0.735, 0.735, 1])
        self.assertEqual(self.preview(template_id=selected)["skip_reasons"], {"model": 1})
        self.assertEqual(self.preview(template_id=selected, skip_annotated=False)["eligible"], 1)
