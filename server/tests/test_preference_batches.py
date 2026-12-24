"""End-to-end DPO review jobs with real group images and a local, controllable judge."""

import json
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from threading import Barrier, Event
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from server.app.llm import preference_review
from server.app.main import create_app
from server.app.schemas.llm import ConfiguredModel
from server.tests.test_preference_templates import TEMPLATES
from server.tests.test_preferences import PreferenceFixture, scored_reply


def answer(text=None):
    if text is None:
        text = scored_reply(100, 60, 20, 0)
    return httpx.Response(
        200,
        request=httpx.Request("POST", "https://example.invalid/chat"),
        json={
            "choices": [{"message": {"content": text}}],
            "usage": {"prompt_tokens": 30, "completion_tokens": 12, "total_tokens": 42},
        },
    )


class PreferenceBatchTest(PreferenceFixture):
    def setUp(self):
        super().setUp()
        self.batch(images_per_prompt=4)
        self.jobs = self.url + "/review-tasks"
        self.options = {"model_id": 7, "kind": "rewards", "concurrency": 1}
        model = ConfiguredModel("openai", "https://example.invalid", "/chat", "judge", "private-test-key", id=7)
        self.real_resolve = self.client.app.state.llm.resolve
        self.enterContext(patch.object(self.client.app.state.llm, "resolve", return_value=model))
        self.send = self.enterContext(patch("server.app.llm.client.httpx.post", return_value=answer()))

    def ready(self):
        for index in range(8):
            self.publish(index)
        self.event(self.rid, 1, "job_finished", status="succeeded").raise_for_status()

    def template(self, role="system", template_type="dpo"):
        result = self.client.post(TEMPLATES, json={
            "name": "人物画风" if template_type == "dpo" else "单图描述",
            "content": "核对服装和发饰", "role": role, "template_type": template_type,
        })
        result.raise_for_status()
        return result.json()["id"]

    def preview(self, **overrides):
        response = self.client.post(self.jobs + "/preview", json={**self.options, **overrides})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def start(self, **overrides):
        ticket = self.preview(**overrides)["preview_token"]
        response = self.client.post(self.jobs, json={**self.options, **overrides, "preview_token": ticket})
        self.assertTrue(response.is_success, response.text)
        return response.json()["id"]

    def tasks(self):
        response = self.client.get(self.jobs)
        response.raise_for_status()
        self.assertNotIn("private-test-key", response.text)
        return response.json()["items"]

    def wait_for(self, task_id, status="succeeded"):
        deadline = time.monotonic() + 10
        while True:
            task = next(t for t in self.tasks() if t["id"] == task_id)
            if task["status"] == status:
                return task
            if task["status"] in {"succeeded", "failed", "cancelled"} or time.monotonic() >= deadline:
                self.fail(f"Expected {status}, got {task}")
            time.sleep(0.02)

    def action(self, task_id, action, **kwargs):
        response = self.client.post(f"{self.jobs}/{task_id}/{action}", **kwargs)
        self.assertTrue(response.is_success, response.text)
        return response.json()

    def blocked_job(self, **overrides):
        entered, release = Event(), Event()
        self.addCleanup(release.set)

        def wait(*args, **kwargs):
            entered.set()
            self.assertTrue(release.wait(10))
            return answer()

        self.send.side_effect = wait
        task_id = self.start(**overrides)
        self.assertTrue(entered.wait(10), self.tasks())
        return task_id, release

    def test_preflight_filters_partial_duplicate_draft_and_selected_prompts(self):
        for index in range(7):
            self.publish(index)
        plan = self.preview()
        self.assertEqual((plan["total"], plan["eligible"], plan["image_count"]), (2, 1, 4))
        self.assertEqual(plan["skip_reasons"]["unavailable"], 1)
        self.assertEqual(self.preview(prompt_item_ids=[self.p])["total"], 1)
        draft = self.preview(exclude_prompt_item_ids=[self.p])
        self.assertEqual((draft["eligible"], draft["skip_reasons"]["draft"]), (0, 1))
        self.publish(7, color=(12, 17, 6))
        self.assertEqual(self.preview()["eligible"], 2)
        self.send.assert_not_called()
        self.assertEqual(self.tasks(), [])
        task = self.wait_for(self.start(prompt_item_ids=[self.p]))
        self.assertEqual((task["total"], task["succeeded"], task["call_count"]), (1, 1, 1))
        self.assertEqual(self.candidates(self.q)["annotations"], [])

    def test_invalid_options_and_stale_preview_cannot_start_or_contact_model(self):
        self.ready()
        caption = self.template(template_type="caption")
        for change in (
            {"kind": "pairwise"}, {"template_id": caption}, {"concurrency": 0}, {"concurrency": True}, {"model_id": "7"},
            {"prompt_item_ids": [self.p, self.p]}, {"prompt_item_ids": ["unrelated"]},
            {"exclude_prompt_item_ids": ["unrelated"]},
        ):
            result = self.client.post(self.jobs + "/preview", json={**self.options, **change})
            self.assertEqual(result.status_code, 422, result.text)
        self.assertEqual(self.client.post(self.jobs, json=self.options).status_code, 422)
        plan = self.preview()
        self.review({"decision": "tie"})
        old = self.client.post(self.jobs, json={**self.options, "preview_token": plan["preview_token"]})
        self.assertEqual(old.status_code, 409, old.text)
        template_id = self.template()
        plan = self.preview(template_id=template_id)
        self.client.put(f"{TEMPLATES}/{template_id}", json={
            "template_type": "dpo", "name": "人物画风", "content": "只看脸型",
        }).raise_for_status()
        changed = self.client.post(self.jobs, json={
            **self.options, "template_id": template_id, "preview_token": plan["preview_token"],
        })
        self.assertEqual(changed.status_code, 409, changed.text)
        self.assertEqual(self.tasks(), [])
        self.send.assert_not_called()

    def test_parallel_requests_record_distinct_calls_on_one_task_without_auto_adoption(self):
        self.ready()
        selected = self.template()
        both_started = Barrier(2, timeout=8)

        def concurrent(*args, **kwargs):
            both_started.wait()
            return answer()

        self.send.side_effect = concurrent
        task_id = self.start(template_id=selected, concurrency=2)
        task = self.wait_for(task_id)
        self.assertEqual((task["succeeded"], task["call_count"], task["total_tokens"]), (2, 2, 84))
        self.assertEqual(task["template_name"], "人物画风")
        self.assertNotIn("核对服装和发饰", str(task))
        self.assertEqual(self.send.call_count, 2)
        prompts = set()
        for call in self.send.call_args_list:
            system, user = call.kwargs["json"]["messages"]
            self.assertEqual(system["role"], "system")
            self.assertIn("核对服装和发饰", system["content"])
            self.assertEqual(len(user["content"]), 5)
            prompts.add(json.loads(user["content"][0]["text"])["prompt"])
        self.assertEqual(prompts, {entry["text"] for entry in self.group["params"]["prompts"]})
        self.assertFalse(self.client.get("/api/tasks").json()["items"])
        self.assertEqual(self.client.delete(f"/api/tasks/{task_id}").status_code, 409)
        receipts = self.client.get(f"/api/tasks/{task_id}/llm-calls").json()["items"]
        self.assertEqual({call["item_rel_path"] for call in receipts}, {self.p, self.q})
        by_id = {call["id"]: call for call in receipts}
        for item in task["items"]:
            prompt = item["prompt_item_id"]
            (vote,) = self.candidates(prompt)["annotations"]
            self.assertEqual((vote["actor_type"], vote["role"]), ("model", "vote"))
            self.assertEqual(item["call_ids"], [vote["llm_call_id"]])
            log = by_id[vote["llm_call_id"]]
            self.assertEqual((log["task_id"], log["template_id"], log["item_rel_path"]), (task_id, selected, prompt))
            value = vote["validate_json"]
            self.assertNotIn("chosen_id", value)
            self.assertNotIn("rejected_id", value)
            self.assertEqual([s["candidate_id"] for s in value["scores"]], value["display_order"])
        self.assertFalse(any(p["annotated"] for p in self.client.get(self.url).json()["progress"]))
        self.assertEqual(self.preview(template_id=selected)["skip_reasons"]["model"], 2)
        self.assertEqual(self.preview(template_id=selected, skip_annotated=False)["eligible"], 2)
        self.client.put(f"{TEMPLATES}/{selected}", json={
            "template_type": "dpo", "name": "人物画风", "content": "对比头发轮廓",
        }).raise_for_status()
        self.assertEqual(self.preview(template_id=selected)["eligible"], 0)
        self.assertEqual(self.preview(template_id=selected, skip_annotated=False)["eligible"], 2)
        self.assertFalse(self.db.execute("PRAGMA foreign_key_check").fetchall())

    def test_scoring_uses_shared_schema_without_builtin_weights(self):
        self.ready()
        self.review({"decision": "tie"})
        task = self.wait_for(self.start(kind="rewards", prompt_item_ids=[self.p]))
        self.assertEqual((task["succeeded"], task["template_id"]), (1, None))
        system, user = self.send.call_args.kwargs["json"]["messages"]
        self.assertNotIn("手部解剖", system["content"])
        self.assertIn('"scores"', system["content"])
        self.assertEqual(len(user["content"]), 5)
        vote, human = self.candidates(self.p)["annotations"]
        self.assertEqual((vote["kind"], human["kind"]), ("rewards", "pairwise"))
        data = vote["validate_json"]
        self.assertEqual([s["candidate_id"] for s in data["scores"]], data["display_order"])
        self.assertEqual([s["reward"] for s in data["scores"]], [1, 0.6, 0.2, 0])

    def test_human_reviews_never_overwritten_even_when_rejudging(self):
        self.ready()
        for pid in (self.p, self.q):
            items = self.candidates(pid)["items"]
            self.client.post(self.url + "/scores", json={
                "prompt_item_id": pid, "request_id": "human_" + pid, "expected_revision": 0,
                "scores": [{"candidate_id": img["id"], "score": 70} for img in items],
            }).raise_for_status()
        for skip in (True, False):
            plan = self.preview(skip_annotated=skip)
            self.assertEqual((plan["eligible"], plan["skip_reasons"]["human"]), (0, 2))
            response = self.client.post(self.jobs, json={
                **self.options, "skip_annotated": skip, "preview_token": plan["preview_token"],
            })
            self.assertEqual(response.status_code, 409)
        self.send.assert_not_called()

    def test_retry_only_failed_item_preserves_history_and_uses_original_user_template(self):
        self.ready()
        selected = self.template(role="user")
        self.send.side_effect = [answer(), answer("not-json"), answer('{"decision":"skip","evidence":"无法判断"}')]
        task_id = self.start(template_id=selected)
        task = self.wait_for(task_id, "failed")
        self.assertEqual((task["succeeded"], task["failed"], task["call_count"]), (1, 1, 2))
        first, second = task["items"]
        self.assertEqual(self.candidates(second["prompt_item_id"])["annotations"], [])
        self.client.put(f"{TEMPLATES}/{selected}", json={
            "template_type": "dpo", "name": "新版", "content": "仅看背景", "role": "system",
        }).raise_for_status()
        self.action(task_id, "retry", json={"retry_unknown": False})
        done = self.wait_for(task_id)
        self.assertEqual((done["succeeded"], done["failed"], done["call_count"]), (2, 0, 3))
        self.assertEqual(done["items"][0], first)
        retried = done["items"][1]
        self.assertEqual((retried["attempts"], len(retried["call_ids"])), (2, 2))
        self.assertEqual(retried["call_ids"][0], second["call_ids"][0])
        self.assertEqual(self.send.call_count, 3)
        messages = [call.kwargs["json"]["messages"] for call in self.send.call_args_list]
        self.assertEqual(messages[1], messages[2])
        system, user = messages[2]
        self.assertEqual(system["role"], "system")
        self.assertEqual(user["role"], "user")
        self.assertIn("核对服装和发饰", user["content"][0]["text"])
        self.assertNotIn("仅看背景", str(user))
        self.assertEqual(self.client.post(f"{self.jobs}/{task_id}/retry", json={}).status_code, 409)

    def test_pause_drains_inflight_and_resume_only_dispatches_pending(self):
        self.ready()
        original = self.preview()
        task_id, release = self.blocked_job()
        try:
            self.assertEqual(self.client.get(self.url).json()["active_review_task_id"], task_id)
            duplicate = self.client.post(self.jobs, json={**self.options, "preview_token": original["preview_token"]})
            self.assertEqual(duplicate.status_code, 409)
            self.assertEqual(self.client.delete(self.url).status_code, 409)
            self.agent.delete_job.assert_not_called()
            single = self.client.post(self.url + "/model-review", json={
                "model_id": 7, "prompt_item_id": self.p, "expected_revision": 0,
            })
            self.assertEqual(single.status_code, 409)
            pending = self.action(task_id, "pause")
            self.assertEqual((pending["status"], pending["running"], pending["pending"]), ("pausing", 1, 1))
            self.send.assert_called_once()
        finally:
            release.set()
        paused = self.wait_for(task_id, "paused")
        self.assertEqual(self.client.get(f"/api/tasks/{task_id}").json()["status"], "paused")
        self.assertEqual((paused["succeeded"], paused["pending"]), (1, 1))
        self.assertEqual(self.client.delete(self.url).status_code, 409)
        self.action(task_id, "resume")
        done = self.wait_for(task_id)
        self.assertEqual((done["succeeded"], done["call_count"]), (2, 2))
        self.assertEqual(self.send.call_count, 2)
        self.assertEqual(done["items"][0]["call_ids"], paused["items"][0]["call_ids"])
        self.assertIsNone(self.client.get(self.url).json()["active_review_task_id"])

    def test_cancel_paused_job_before_group_deletion_cleans_only_its_receipts(self):
        other_url = self.jobs
        for index in range(4):
            self.publish(index)
        other = self.wait_for(self.start(prompt_item_ids=[self.p]))
        self.batch(images_per_prompt=4, weights=[0.4])
        self.jobs = self.url + "/review-tasks"
        self.ready()
        self.send.reset_mock()
        task_id, release = self.blocked_job()
        self.assertEqual(self.client.post(f"{other_url}/{task_id}/pause").status_code, 404)
        self.action(task_id, "pause")
        release.set()
        self.wait_for(task_id, "paused")
        self.action(task_id, "cancel")
        self.wait_for(task_id, "cancelled")
        self.assertEqual(self.client.get(f"/api/tasks/{task_id}").json()["status"], "cancelled")
        calls = self.client.get("/api/llm-calls").json()["tasks"]
        self.assertEqual(next(row["task_status"] for row in calls if row["task_id"] == task_id), "cancelled")
        self.assertEqual(self.client.post(f"{self.jobs}/{task_id}/resume").status_code, 409)
        self.client.delete(self.url).raise_for_status()
        self.agent.delete_job.assert_called_once()
        self.send.assert_called_once()
        (remaining,) = self.client.get("/api/llm-calls").json()["items"]
        self.assertEqual(remaining["task_id"], other["id"])
        self.assertIsNone(self.db.execute("SELECT 1 FROM tasks WHERE id=?", (task_id,)).fetchone())
        self.assertFalse(self.db.execute("PRAGMA foreign_key_check").fetchall())

    def test_provider_display_name_is_not_the_model_key(self):
        self.ready()
        response = self.client.post("/api/llm/providers", json={
            "name": "供应商", "protocol": "openai", "base_url": "https://example.invalid",
            "endpoint": "/chat", "api_key": "test-only",
            "models": [{"name": "评审模型", "model_key": "api-judge-v1", "status": "enabled"}],
        })
        response.raise_for_status()
        model_id = response.json()["models"][0]["id"]
        with patch.object(self.client.app.state.llm, "resolve", self.real_resolve):
            task = self.wait_for(self.start(model_id=model_id, prompt_item_ids=[self.p]))
        self.assertEqual(task["model_name"], "供应商 · 评审模型")
        self.assertEqual(self.candidates(self.p)["annotations"][0]["actor_ref"], "api-judge-v1")
        receipt = self.client.get(f"/api/tasks/{task['id']}/llm-calls").json()["items"][0]
        self.assertEqual(receipt["model_key"], "api-judge-v1")
        self.send.assert_called_once()

    def test_changed_endpoint_cannot_receive_remaining_images(self):
        self.ready()
        task_id, release = self.blocked_job()
        self.action(task_id, "pause")
        release.set()
        self.wait_for(task_id, "paused")
        resolve = self.client.app.state.llm.resolve
        original = resolve.return_value
        resolve.return_value = replace(original, base_url="https://other.invalid")
        self.action(task_id, "resume")
        failed = self.wait_for(task_id, "failed")
        self.assertEqual((failed["failed"], failed["call_count"]), (1, 1))
        self.send.assert_called_once()
        resolve.return_value = replace(original, api_key="rotated-test-key")
        self.action(task_id, "retry")
        done = self.wait_for(task_id)
        self.assertEqual((done["succeeded"], done["call_count"]), (2, 2))
        task = self.client.get(f"/api/tasks/{task_id}").text
        for private in ("private-test-key", "rotated-test-key", "https://other.invalid"):
            self.assertNotIn(private, task)

    def test_inflight_single_review_blocks_group_deletion_and_batch_start(self):
        self.ready()
        preview = self.preview()
        entered, release = Event(), Event()

        def wait(*args, **kwargs):
            entered.set()
            self.assertTrue(release.wait(10))
            return answer()

        self.send.side_effect = wait
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(self.client.post, self.url + "/model-review", json={
                "model_id": 7, "prompt_item_id": self.p, "expected_revision": 0,
            })
            try:
                self.assertTrue(entered.wait(10))
                self.assertEqual(self.client.delete(self.url).status_code, 409)
                self.agent.delete_job.assert_not_called()
                create = self.client.post(self.jobs, json={**self.options, "preview_token": preview["preview_token"]})
                self.assertEqual(create.status_code, 409)
            finally:
                release.set()
            future.result().raise_for_status()
        self.assertEqual(self.preview()["skip_reasons"], {"model": 1})
        self.send.assert_called_once()

    def test_human_intervention_keeps_receipt_but_skips_stale_and_unsent_votes(self):
        self.ready()
        task_id, release = self.blocked_job()
        try:
            first = self.review({"decision": "tie"})
            second = self.review({"decision": "skip"}, prompt_item_id=self.q, request_id="human2")
        finally:
            release.set()
        done = self.wait_for(task_id)
        self.assertEqual((done["succeeded"], done["skipped"], done["call_count"]), (0, 2, 1))
        self.send.assert_called_once()
        self.assertEqual(self.candidates(self.p)["annotations"], [first])
        self.assertEqual(self.candidates(self.q)["annotations"], [second])
        self.assertEqual(self.client.get("/api/llm-calls").json()["total"], 1)

    def test_pause_and_conflict_during_encoding_do_not_dispatch_or_keep_db_locked(self):
        self.ready()
        encoding, release = Event(), Event()
        encode = preference_review.encode_images

        def hold(*args):
            encoding.set()
            self.assertTrue(release.wait(10))
            return encode(*args)

        with patch.object(preference_review, "encode_images", hold):
            task_id = self.start()
            try:
                self.assertTrue(encoding.wait(10))
                self.action(task_id, "pause")
            finally:
                release.set()
            paused = self.wait_for(task_id, "paused")
            self.assertEqual((paused["pending"], paused["items"][0]["attempts"]), (2, 0))
            self.send.assert_not_called()
            encoding.clear()
            release.clear()
            self.action(task_id, "resume")
            try:
                self.assertTrue(encoding.wait(10))
                human = self.review({"decision": "tie"})
            finally:
                release.set()
            done = self.wait_for(task_id)
        self.assertEqual((done["succeeded"], done["skip_reasons"]["conflict"]), (1, 1))
        self.assertEqual(self.candidates(self.p)["annotations"], [human])
        self.send.assert_called_once()

    def test_timeout_requires_explicit_retry_and_other_failures_can_retry_first(self):
        self.ready()
        self.send.side_effect = [httpx.ReadTimeout("private-data"), answer("{}"), answer(), answer()]
        task_id = self.start()
        interrupted = self.wait_for(task_id, "failed")
        self.assertEqual((interrupted["unknown"], interrupted["failed"], self.send.call_count), (1, 1, 2))
        self.assertNotIn("private-data", str(interrupted))
        plan = self.preview()
        self.assertEqual((plan["eligible"], plan["skip_reasons"]["unknown"]), (1, 1))
        self.action(task_id, "retry", json={})
        partial = self.wait_for(task_id, "failed")
        self.assertEqual((partial["unknown"], partial["succeeded"], self.send.call_count), (1, 1, 3))
        self.assertEqual(self.client.post(f"{self.jobs}/{task_id}/retry", json={}).status_code, 409)
        self.assertEqual(self.candidates(self.p)["annotations"], [])
        self.action(task_id, "retry", json={"retry_unknown": True})
        done = self.wait_for(task_id)
        self.assertEqual((done["unknown"], done["succeeded"], done["call_count"]), (0, 2, 4))
        self.assertEqual(self.send.call_count, 4)

    def test_restart_recovers_inflight_request_as_unknown_without_resending(self):
        self.ready()
        task_id, release = self.blocked_job()
        # Start a second server from a consistent copy taken after dispatch but before
        # any HTTP response. The original can finish normally, without worker races.
        restarted = replace(self.settings, db_path=self.settings.db_path.with_name("restart.sqlite3"))
        try:
            with closing(sqlite3.connect(restarted.db_path)) as snapshot:
                self.db.backup(snapshot)
        finally:
            release.set()
        self.wait_for(task_id)
        self.send.reset_mock()
        with TestClient(create_app(restarted)) as client, patch.object(
            client.app.state.llm, "resolve", self.client.app.state.llm.resolve
        ):
            client.headers["Authorization"] = "Bearer " + restarted.token
            (task,) = client.get(self.jobs).json()["items"]
            self.assertEqual((task["id"], task["status"], task["unknown"]), (task_id, "paused", 1))
            self.assertEqual(task["items"][0]["status"], "unknown")
            self.assertEqual(task["items"][1]["status"], "pending")
            self.assertEqual(client.get("/api/llm-calls").json()["total"], 0)
            self.send.assert_not_called()
            with patch.object(self, "client", client):
                self.action(task_id, "resume")
                done = self.wait_for(task_id, "failed")
                self.assertEqual((done["unknown"], done["succeeded"]), (1, 1))
                self.assertEqual(self.candidates(self.p)["annotations"], [])
                self.assertEqual(len(self.candidates(self.q)["annotations"]), 1)
        self.send.assert_called_once()
