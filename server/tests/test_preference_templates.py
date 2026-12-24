"""DPO-specific prompts over real HTTP routes and a fake model endpoint."""

import json
from unittest.mock import patch

import httpx

from server.app.llm.prompts.preference_review import SYSTEM_PROMPT, TEMPLATE_VERSION
from server.app.schemas.llm import ConfiguredModel
from server.tests.test_preferences import PreferenceFixture

TEMPLATES = "/api/prompt-templates"
SCORED = json.dumps({
    "decision": "scored",
    "scores": [{"i": i, "score": i * 20, "evidence": "画风符合要求"} for i in range(1, 5)],
})


def reply(content):
    return httpx.Response(
        200, request=httpx.Request("POST", "https://example.invalid/chat"),
        json={"choices": [{"message": {"content": content}}]},
    )


class PreferenceTemplateTest(PreferenceFixture):
    def setUp(self):
        super().setUp()
        self.batch(images_per_prompt=4)
        for index in range(4):
            self.publish(index)
        judge = ConfiguredModel("openai", "https://example.invalid", "/chat", "judge", "ignored", id=7)
        self.enterContext(patch.object(self.client.app.state.llm, "resolve", return_value=judge))
        self.send = self.enterContext(patch("server.app.llm.client.httpx.post"))
        self.send.return_value = reply(SCORED)

    def create(self, name, **changes):
        response = self.client.post(
            TEMPLATES, json={"template_type": "dpo", "name": name, "content": "比较角色画风", **changes}
        )
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()["id"]

    def judge(self, template_id, status=200, **changes):
        response = self.client.post(self.url + "/model-review", json={
            "prompt_item_id": self.p, "expected_revision": 0, "model_id": 7, "template_id": template_id, **changes
        })
        self.assertEqual(response.status_code, status, response.text)
        return response.json()

    def test_wrong_or_unknown_template_never_contacts_provider(self):
        for invalid in (0, -1, 2**63, "1", True, self.create("单图", template_type="caption")):
            self.judge(invalid, 422)
        self.judge(None, 422, kind="pairwise")
        self.judge(999, 404)
        self.send.assert_not_called()
        self.assertEqual(self.client.get("/api/llm-calls").json()["total"], 0)

    def test_template_snapshot_and_replay_stay_with_the_original_review(self):
        selected = self.create("画风")
        vote = self.judge(selected)
        system, user = self.send.call_args.kwargs["json"]["messages"]
        self.assertEqual(system["role"], "system")
        self.assertEqual(system["content"], SYSTEM_PROMPT + "\n\n比较角色画风")
        self.assertIn('"scores"', system["content"])
        self.assertNotIn('"chosen"', system["content"])
        self.assertNotIn("手部解剖", system["content"])
        self.assertNotIn("annotation.schema", system["content"])
        self.assertEqual(len(user["content"]), 5)
        self.assertEqual(json.loads(user["content"][0]["text"])["count"], 4)
        context = vote["validate_json"]["judge_context"]
        self.assertEqual((context["template_id"], context["template_name"]), (selected, "画风"))
        self.assertEqual(context["template_version"], TEMPLATE_VERSION)
        self.assertNotIn("比较角色画风", str(vote))
        params = json.loads(self.db.execute("SELECT params_json FROM tasks WHERE task_type='model_review'").fetchone()[0])
        self.assertEqual(params["template_id"], selected)
        self.assertEqual(params["snapshot"]["instructions"], "比较角色画风")
        self.assertEqual(params["snapshot"]["template_sha256"], context["template_sha256"])

        path = f"{TEMPLATES}/{selected}"
        self.assertEqual(self.client.get(path).json()["task_count"], 1)
        self.assertEqual(self.client.delete(path).status_code, 409)
        self.client.put(path, json={"name": "新版", "content": "比较服装", "template_type": "dpo"}).raise_for_status()
        self.assertEqual(self.judge(selected), vote)
        self.judge(None, 409)
        self.judge(self.create("另一个模板"), 409)
        self.send.assert_called_once()
        other = self.judge(selected, expected_revision=1)
        self.assertNotEqual(other["validate_json"]["judge_context"]["template_sha256"], context["template_sha256"])
        recent, original = self.client.get("/api/llm-calls").json()["items"]
        self.assertEqual([recent["template_name"], original["template_name"]], ["新版", "画风"])
        self.assertEqual((original["template_id"], original["prefix_hash"]), (selected, context["template_sha256"]))

    def test_user_role_and_failed_review_keep_reward_contract_and_call_history(self):
        selected = self.create("打分", role="user")
        self.send.return_value = reply('{"decision":"pair","chosen":3,"rejected":2}')
        self.judge(selected, 502)
        self.assertEqual(self.candidates(self.p)["annotations"], [])
        system, user = self.send.call_args.kwargs["json"]["messages"]
        self.assertEqual(system, {"role": "system", "content": SYSTEM_PROMPT})
        self.assertEqual(user["role"], "user")
        instructions, data = user["content"][0]["text"].rsplit("\n\n", 1)
        self.assertEqual(json.loads(data)["count"], 4)
        self.assertEqual(instructions, "比较角色画风")
        self.send.return_value = reply(SCORED)
        vote = self.judge(selected)
        success, failed = self.client.get("/api/llm-calls").json()["items"]
        self.assertEqual(success["id"], vote["llm_call_id"])
        self.assertEqual(failed["status"], "failed")
        self.assertEqual(failed["template_id"], selected)
        self.assertEqual(failed["prefix_hash"], success["prefix_hash"])

    def test_deleted_inflight_template_does_not_lose_the_receipt(self):
        selected = self.create("首次评审")

        def delayed(*args, **kwargs):
            self.client.app.state.prompts.delete(selected)
            return reply('{"decision":"skip","evidence":"图片无法判读"}')

        self.send.side_effect = delayed
        vote = self.judge(selected)
        self.assertEqual(self.judge(selected), vote)
        self.send.assert_called_once()
        self.assertEqual(vote["validate_json"]["judge_context"]["template_id"], selected)
        (receipt,) = self.client.get("/api/llm-calls").json()["items"]
        self.assertEqual(receipt["template_name"], "首次评审")
        self.assertIsNone(receipt["template_id"])
        self.assertFalse(self.db.execute("PRAGMA foreign_key_check").fetchall())
