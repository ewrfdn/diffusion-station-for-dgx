"""Exercise the score-dpo-images contract through real review routes with a local fake judge."""

import json
import time
from base64 import b64decode
from unittest.mock import patch

from server.app.config import PROJECT_ROOT
from server.app.llm import detail_review
from server.app.schemas.llm import ConfiguredModel
from server.tests.test_evaluations import sha
from server.tests.test_preference_batches import answer
from server.tests.test_preference_templates import TEMPLATES
from server.tests.test_preferences import PreferenceFixture

VERSION = "detail-first-v1"
INSTRUCTIONS = (PROJECT_ROOT / "skills" / "score-dpo-images" / "SKILL.md").read_text(encoding="utf-8")
NAME = "我的 DPO 细节评审"


def test_reference_example_uses_the_same_scoring_contract_as_the_model():
    # The provider sees this literal JSON example. Parse it as a real provider response.
    assert f"评分协议 {VERSION}" in INSTRUCTIONS.splitlines()
    example = INSTRUCTIONS.rstrip().splitlines()[-1]
    pair = detail_review.parse(example, 4, "pairwise")
    ratings = detail_review.parse(example, 4, "rewards")
    assert (pair["chosen"], pair["rejected"]) == (1, 2)
    assert [row["adherence"] for row in pair["breakdown"]] == [40, None, None, 20]
    assert ratings["scores"] == [0.98, 0, 0.29, 0.8]


def sample():
    return {
        "requirements": ["主体", "动作", "场景"],
        "items": [
            {"i": 1, "fatal": True, "match": [2, 2, 2], "evidence": "出现额外手臂"},
            {"i": 2, "fatal": False, "errors": [50] * 4, "match": [2, 2, 2], "evidence": "关节和物体边缘不清"},
            {"i": 3, "fatal": False, "errors": [None, 0, 0, 0], "match": [2, 2, 1], "evidence": "手不入镜，场景略偏"},
            {"i": 4, "fatal": False, "errors": [51, 50, 50, 50], "match": [2, 2, 2], "evidence": "指节模糊，背景线条断续"},
        ],
    }


class DetailReviewTest(PreferenceFixture):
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
            "name": "新版画风", "template_type": "dpo", "content": "仅比较发饰与服装", "role": "system", **changes,
        })
        self.assertEqual(response.status_code, 200, response.text)

    def judge(self, output, status=200, **changes):
        self.send.return_value = answer(json.dumps(output, ensure_ascii=False))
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
        messages = self.send.call_args.kwargs["json"]["messages"]
        user = messages[-1]
        self.assertEqual(user["role"], "user")
        text, *images = user["content"]
        if role == "system":
            self.assertEqual([m["role"] for m in messages], ["system", "user"])
            instructions, inputs = messages[0]["content"], text["text"]
        else:
            self.assertEqual(len(messages), 1)
            instructions, inputs = text["text"].rsplit("\n", 1)
        self.assertIn(INSTRUCTIONS.rstrip(), instructions)
        self.assertNotIn("可比较时返回", instructions)
        self.assertEqual(json.loads(inputs), {"count": 4, "prompt": self.group["params"]["prompts"][0]["text"]})
        # These small PNGs are sent unchanged. Resolve actual bytes back to the
        # archived candidate IDs, independently of the order reported by the vote.
        by_sha = {item["file_sha256"]: item["id"] for item in self.candidates(self.p)["items"]}
        order = [by_sha[sha(b64decode(block["image_url"]["url"].split(",", 1)[1]))] for block in images]
        self.assertCountEqual(order, by_sha.values())
        return order

    def test_single_request_maps_fatal_gate_and_pair_to_real_images(self):
        rating = sample()
        vote = self.judge(rating)
        self.replace_template(self.template_id)
        # A lost response retried against the old revision must still replay
        # the vote, even after the operator has changed the template's protocol.
        self.assertEqual(self.judge(rating), vote)
        self.send.assert_called_once()
        order = self.sent_order()
        data = vote["validate_json"]
        self.assertEqual(data["display_order"], order)
        self.assertEqual((data["decision"], data["chosen_id"], data["rejected_id"]), ("pair", order[2], order[0]))
        context = data["judge_context"]
        self.assertEqual(context["template_version"], VERSION)
        self.assertEqual((context["template_id"], context["template_name"]), (self.template_id, NAME))
        (call,) = self.client.get("/api/llm-calls").json()["items"]
        self.assertEqual((call["template_id"], call["template_name"]), (self.template_id, NAME))
        self.assertEqual(call["prefix_hash"], context["template_sha256"])
        rows = context["breakdown"]
        self.assertEqual([r["candidate_id"] for r in rows], order)
        self.assertEqual([r["evidence"] for r in rows], [r["evidence"] for r in rating["items"]])
        self.assertEqual(
            [(r["fatal"], r["detail"], r["adherence"], r["total"]) for r in rows],
            [(True, 0, None, 0), (False, 30, 40, 70), (False, 60, 33, 93), (False, 29, None, 29)],
        )
        self.assertEqual(self.candidates(self.p)["annotations"], [vote])
        self.assertFalse(self.client.get(self.url).json()["progress"][0]["annotated"])

    def test_rewards_renormalize_visible_categories_and_round_half_up(self):
        rating = sample()
        rating["requirements"] = ["主体", "动作", "场景", "光线", "颜色", "构图", "服装", "发型"]
        for row, losses, match in zip(
            rating["items"],
            [[0, 100, None, None], [25, 0, 0, 0], [0, 0, 100, 0], [0, 0, 0, 100]],
            [[1] + [0] * 7, [2] * 8, [1] * 8, [0] * 8],
            strict=True,
        ):
            row.update(fatal=False, errors=losses, match=match)
        data = self.judge(rating, kind="rewards")["validate_json"]
        self.assertEqual(data["decision"], "scored")
        self.assertEqual([s["candidate_id"] for s in data["scores"]], self.sent_order())
        self.assertEqual([s["reward"] for s in data["scores"]], [0.37, 0.95, 0.65, 0.5])
        first = data["judge_context"]["breakdown"][0]
        self.assertEqual((first["detail"], first["adherence"]), (34, 3))

    def test_no_forced_pair_and_detail_breaks_total_score_ties(self):
        rating = sample()
        rating["requirements"] = ["主体", "动作"]
        for row in rating["items"]:
            row.update(fatal=False, errors=[51] * 4)
            row.pop("match")
        rejected = self.judge(rating)["validate_json"]
        self.assertEqual(rejected["decision"], "both_bad")
        for row in rating["items"]:
            row.update(errors=[0] * 4, match=[2, 0])
        tied = self.judge(rating, expected_revision=1)["validate_json"]
        self.assertEqual(tied["decision"], "tie")
        # Totals are 80, 80, 70, 70. Detail scores are 60, 40, 40, 50.
        rating["items"][1].update(errors=[100, 0, 0, 0], match=[2, 2])
        rating["items"][2].update(errors=[100, 0, 0, 0], match=[2, 1])
        rating["items"][3].update(errors=[0, 0, 0, 100])
        pair = self.judge(rating, expected_revision=2)["validate_json"]
        order = self.sent_order()
        self.assertEqual((pair["chosen_id"], pair["rejected_id"]), (order[0], order[2]))
        rating["items"][1].update(errors=[0] * 4, match=[2, 0])
        ambiguous = self.judge(rating, expected_revision=3)["validate_json"]
        self.assertEqual(ambiguous["decision"], "unsure")
        self.assertNotIn("chosen_id", ambiguous)
        skip = self.judge({"decision": "skip", "evidence": "候选图不可比较"}, expected_revision=4)
        self.assertEqual(skip["validate_json"]["decision"], "skip")

    def test_bad_formats_create_failed_receipts_without_votes(self):
        for invalid in (
            {"i": 1}, {"i": 5}, {"errors": [None] * 4}, {"errors": [0, 0, 0]},
            {"errors": [0, -1, 0, 0]}, {"errors": [101, 0, 0, 0]}, {"errors": [True, 0, 0, 0]},
            {"match": [2, 1]}, {"match": [2, 1, 3]}, {"match": [2, True, 0]}, {"evidence": ""},
        ):
            with self.subTest(invalid=invalid):
                rating = sample()
                rating["items"][1].update(invalid)
                self.judge(rating, 502)
        rating = sample()
        rating["items"].pop()
        self.judge(rating, 502)
        self.judge({**sample(), "requirements": ["角色", "场景", "角色"]}, 502)
        self.judge({**sample(), "requirements": []}, 502)
        self.judge({"decision": "pair", "chosen": 1, "rejected": 2}, 502)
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
        self.assertEqual(self.candidates(self.p)["annotations"], [])

    def test_regular_template_and_default_do_not_inherit_the_score_contract(self):
        # Mentioning the protocol in prose must not opt in to the observations format.
        ordinary = self.create_template("score-dpo-images", content=f"比较角色。评分协议 {VERSION} 仅供参考。")
        default = self.preview()
        stale = self.client.post(
            self.jobs, json={**self.scope, "template_id": self.template_id, "preview_token": default["preview_token"]}
        )
        self.assertEqual(stale.status_code, 409, stale.text)
        self.send.assert_not_called()
        self.send.return_value = answer()
        old = self.client.post(self.url + "/model-review", json=self.single).json()["validate_json"]
        self.assertEqual(old["judge_context"]["template_version"], "hands-v1")
        self.assertNotIn("breakdown", old["judge_context"])
        self.judge(sample(), 409)
        self.send.assert_called_once()
        self.assertEqual(self.preview()["eligible"], 0)
        result = self.judge(
            {"decision": "pair", "chosen": 4, "rejected": 2}, template_id=ordinary, expected_revision=1
        )["validate_json"]
        self.assertEqual(result["judge_context"]["template_version"], "dpo-v1")
        self.assertNotIn("breakdown", result["judge_context"])
        instructions = self.send.call_args.kwargs["json"]["messages"][0]["content"]
        self.assertIn("可比较时返回", instructions)
        self.assertNotIn(INSTRUCTIONS.rstrip(), instructions)
        self.assertEqual(self.preview(template_id=ordinary)["eligible"], 0)
        self.assertEqual(self.preview(template_id=self.template_id)["eligible"], 1)

    def test_batch_retry_keeps_frozen_user_template_and_original_order(self):
        name = "我的用户提示词"
        selected = self.create_template(name, role="user")
        self.send.side_effect = [answer("not JSON"), answer(json.dumps(sample(), ensure_ascii=False))]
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
        self.assertEqual(first.kwargs["json"]["messages"], retry.kwargs["json"]["messages"])
        (vote,) = self.candidates(self.p)["annotations"]
        self.assertEqual(vote["llm_call_id"], done["items"][0]["call_ids"][-1])
        data = vote["validate_json"]
        context = data["judge_context"]
        self.assertEqual(context["template_version"], VERSION)
        self.assertEqual((context["template_id"], context["template_name"]), (selected, name))
        self.assertEqual(context["prompt_role"], "user")
        order = self.sent_order(role="user")
        self.assertEqual((data["chosen_id"], data["rejected_id"]), (order[2], order[0]))
        self.assertEqual(self.preview(template_id=selected)["eligible"], 1)
        self.replace_template(selected, name=name, role="user", content=INSTRUCTIONS)
        self.assertEqual(self.preview(template_id=selected)["skip_reasons"], {"model": 1})
        self.assertEqual(self.preview(template_id=self.template_id)["eligible"], 1)
        self.assertEqual(self.preview()["eligible"], 1)
