"""Temporary DB + real HTTP routes, image verification and model protocol. No GPU or network."""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import patch

import httpx
from PIL import Image

from server.app.schemas.llm import ConfiguredModel
from server.app.services.llm_calls import insert_call
from server.tests.test_evaluations import API, LARGE_SEED, EvaluationFixture, item, sha

GROUPS = "/api/training/preference/groups"
RESULTS = "/api/internal/generation/results"


def scored_reply(*scores):
    return json.dumps({"decision": "scored", "scores": [
        {"i": i, "score": n, "components": {"细节": min(60, n)}, "evidence": "手部清晰"}
        for i, n in enumerate(scores, 1)
    ]})


class PreferenceFixture(EvaluationFixture):
    def setUp(self):
        super().setUp()
        self.agent.get_cluster_status.return_value = {"supports_batch_evaluation": True}
        self.cache(self.sid)
        self.cid = self.complete_cache()["feature_cache_id"]
        self.body.update(
            type="batch",
            group_type="DPO",
            images_per_prompt=2,
            weights=[0.75],
            width=256,
            height=256,
            seed_mode="random",
            val_cache_id=self.cid,
        )

    def batch(self, **kwargs):
        runs = self.post_runs(**kwargs)
        self.run = runs[-1]
        self.rid = self.run["id"]
        self.url = GROUPS + "/" + self.run["group_id"]
        self.spec = self.agent.submit_eval_job.call_args.args[0]
        self.group = self.client.get(self.url).json()
        self.p, self.q = (p["prompt_item_id"] for p in self.group["params"]["prompts"])
        return runs

    def publish(self, i, *, color=None, failed=False):
        image = self.spec["images"][i]
        gid = image["generated_image_id"]
        result = {
            "job_id": self.rid,
            "round_id": self.spec["round_id"],
            "run_token": self.rid + ":r0",
            "prompt_index": i,
            "generated_image_id": gid,
            "retry_count": 0,
            "status": "failed" if failed else "succeeded",
        }
        if not failed:
            path = (
                self.root
                / "generation/incoming"
                / self.spec["round_id"]
                / gid
                / "image.png"
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (256, 256), color or (12, 17, i)).save(path)
            data = path.read_bytes()
            result.update(
                width=256, height=256, file_sha256=sha(data), file_size_bytes=len(data)
            )
        response = self.post_result(result)
        self.assertEqual(response.status_code, 200, response.text)
        return result

    def post_result(self, body):
        return self.client.post(
            RESULTS,
            json=body,
            headers={
                "Authorization": "Bearer " + self.settings.effective_train_agent_token,
            },
        )

    def candidates(self, prompt=None, **kwargs):
        if prompt:
            kwargs["prompt_item_id"] = prompt
        response = self.client.get(self.url + "/candidates", params=kwargs)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def review(self, value, status=200, **changes):
        response = self.client.post(
            self.url + "/annotations",
            json={
                "prompt_item_id": self.p,
                "request_id": "human1",
                "expected_revision": 0,
                "kind": "pairwise",
                "role": "decision",
                "rubric_version": "v1",
                "validate_json": {"version": 1, **value},
                **changes,
            },
        )
        self.assertEqual(response.status_code, status, response.text)
        return response.json()


class PreferenceTest(PreferenceFixture):
    def test_batch_requires_explicit_mode_cache_and_support(self):
        for bad in (
            {"type": "evaluation"},
            {"group_type": None},
            {"val_cache_id": "vc_old"},
            {"images_per_prompt": True},
            {"images_per_prompt": 0},
            {"images_per_prompt": 33},
            {"seed_mode": "cached"},
            {"seed": "1"},
            {"type": "train"},
        ):
            self.assertEqual(
                self.client.post(API, json={**self.body, **bad}).status_code, 422
            )
        self.agent.get_cluster_status.return_value = {}
        self.assertEqual(self.client.post(API, json=self.body).status_code, 409)
        self.agent.get_cluster_status.return_value = {"agent_online": False}
        self.assertEqual(self.client.post(API, json=self.body).status_code, 503)
        self.assertEqual(self.client.get(API).json()["total"], 0)
        self.agent.submit_eval_job.assert_not_called()

    def test_one_group_per_weight_real_ids_frozen_grid_and_separate_members(self):
        original = self.repo.val_prompt_sets.get(self.sid)["items"]
        runs = self.batch(weights=[0, 1], images_per_prompt=4)
        self.assertEqual(len({r["group_id"] for r in runs}), 2)
        groups = self.client.get(GROUPS, params={"val_prompt_set_id": self.sid}).json()
        self.assertEqual(groups["total"], 2)
        self.assertEqual(
            self.client.get(GROUPS, params={"val_prompt_set_id": "missing"}).json()[
                "items"
            ],
            [],
        )
        self.assertEqual(self.group["item_count"], 8)
        self.assertEqual(self.group["run_id"], self.rid)
        self.assertEqual(self.run["total"], 8)
        self.assertEqual(self.run["generated"], 0)
        self.assertEqual(self.group["params"]["request"]["weights"], [0, 1])
        self.assertEqual([self.p, self.q], [r["id"] for r in original])
        self.assertEqual(self.spec["prompts"][0]["seed"], LARGE_SEED)
        self.assertEqual(
            self.group["params"]["prompts"][0]["cache_seed"], str(LARGE_SEED)
        )
        self.assertNotIn("callback_token", str(self.group))
        for p in self.group["params"]["prompts"]:
            self.assertEqual(len(set(p["seeds"])), 4)
            self.assertTrue(
                all(isinstance(x, str) and 0 <= int(x) < 2**63 for x in p["seeds"])
            )
        first = self.agent.submit_eval_job.call_args_list[0].args[0]["images"]
        for i, image in enumerate(self.spec["images"]):
            self.assertEqual(i, image["prompt_index"])
            self.assertEqual(image["params"]["seed"], first[i]["params"]["seed"])
            self.assertNotEqual(
                image["generated_image_id"], first[i]["generated_image_id"]
            )
            self.assertEqual(image["params"]["source"]["ordinal"], i % 4)
            self.assertEqual(image["params"]["source"]["prompt_index"], i // 4)
        self.assertEqual(len(self.candidates()["items"]), 8)
        self.assertEqual(
            self.db.execute("SELECT count(*) FROM lora_eval_samples").fetchone()[0], 0
        )
        self.assertEqual(
            self.db.execute("SELECT count(*) FROM lora_samples").fetchone()[0], 0
        )
        previous = self.url
        self.repo.val_prompt_sets.update(self.sid, None, None, [item("替换原词")])
        self.batch()
        self.assertEqual(self.p, "snap_0")
        self.assertEqual(
            self.group["params"]["prompts"][0]["text"], original[0]["prompt_text"]
        )
        self.assertEqual(
            self.client.get(previous).json()["params"]["prompts"][0]["prompt_item_id"],
            original[0]["id"],
        )

    def test_pause_resume_and_whole_group_deletion_preserve_other_batches(self):
        sibling, _ = self.batch(weights=[0.5, 1])
        finished = self.publish(0)
        self.publish(1)
        self.review({"decision": "tie"})
        self.event(self.rid, 1, "stage_changed", to_stage="E_GENERATING").raise_for_status()
        self.agent.cancel_job.return_value = {
            "status": "cancelled", "run_token": self.rid + ":r0", "seq": 2,
            "round_id": self.spec["round_id"],
        }
        url = f"{API}/{self.rid}"
        paused = self.client.post(url + "/pause").json()
        self.assertEqual((paused["status"], paused["generated"], paused["total"]), ("paused", 2, 4))
        groups = self.client.get(GROUPS).json()["items"]
        self.assertEqual(next(g["status"] for g in groups if g["id"] == self.group["id"]), "paused")
        self.assertEqual(self.client.delete(self.url).status_code, 409)
        self.agent.delete_job.assert_not_called()
        self.agent.submit_eval_job.side_effect = lambda spec: {"status": "queued", "run_token": self.rid + ":r1"}
        resumed = self.client.post(url + "/resume").json()
        self.assertEqual((resumed["status"], resumed["generated"], resumed["group_id"]), ("queued", 2, self.group["id"]))
        spec = self.agent.submit_eval_job.call_args.args[0]
        self.assertEqual(spec["images"], [{**i, "retry_count": 1} for i in self.spec["images"][2:]])
        self.assertEqual(spec["retry_indices"], [2, 3])
        self.assertEqual(self.client.get(self.url).json()["annotation_count"], 1)
        self.assertEqual(self.candidates(self.p)["revision"], 1)
        self.agent.cancel_job.return_value = {"status": "cancelled", "run_token": self.rid + ":r1", "seq": 1}
        self.assertEqual(self.client.post(url + "/pause").json()["status"], "paused")
        self.assertEqual(self.client.post(url + "/cancel").json()["status"], "cancelled")
        self.assertEqual(self.client.delete(url).status_code, 409)
        self.client.delete(self.url).raise_for_status()
        self.assertEqual(self.client.get(url).status_code, 404)
        self.assertEqual(self.client.get(self.url).status_code, 404)
        self.assertFalse((self.root / "generated" / finished["generated_image_id"] / "image.png").exists())
        self.assertEqual(self.client.get(API).json()["items"], [sibling])
        self.assertEqual(self.client.get(GROUPS).json()["total"], 1)
        self.assertFalse(self.db.execute("PRAGMA foreign_key_check").fetchall())

    def test_blind_review_independent_streams_replay_withdraw_and_delete(self):
        self.batch()
        self.assertEqual(self.client.delete(self.url).status_code, 409)
        self.review({"decision": "tie"}, 409)
        result = self.publish(0)
        self.publish(1)
        self.assertEqual(self.post_result(result).status_code, 200)
        self.assertEqual(
            self.post_result({**result, "prompt_index": 1}).status_code, 409
        )
        rows = self.candidates(self.p)["items"]
        self.assertEqual([c["ordinal"] for c in rows], [0, 1])
        image_url = "/api/images/" + rows[0]["id"] + "?type=preference_candidate"
        self.assertEqual(
            self.client.get(image_url).headers["content-type"], "image/png"
        )
        self.assertEqual(
            self.client.get(image_url + "&variant=thumbnail").headers["content-type"],
            "image/webp",
        )
        self.assertEqual(self.client.get(API + "/" + self.rid).json()["samples"], [])
        self.assertEqual(self.client.get(API).json()["items"][0]["generated"], 2)
        blind = self.candidates(self.p, blind=True)
        self.assertFalse(
            {"seed_text", "ordinal", "generated_image_id"} & blind["items"][0].keys()
        )
        ids = [r["id"] for r in blind["items"]]
        value = {
            "decision": "pair",
            "chosen_id": ids[1],
            "rejected_id": ids[0],
            "presentation_id": blind["presentation_id"],
            "display_order": ids,
        }
        self.review({**value, "display_order": ids[::-1]}, 409)
        self.review({**value, "chosen_id": ids[0]}, 422)
        self.review(
            {**value, "chosen_id": self.candidates(self.q)["items"][0]["id"]}, 422
        )
        self.review(value, 422, actor_type="model")
        saved = self.review(value)
        self.assertEqual(saved["actor_type"], "human")
        self.assertEqual(self.review(value), saved)
        self.review({"decision": "tie"}, 409)
        self.review(value, 409, request_id="other")
        self.assertEqual(self.candidates(self.p, blind=True)["annotations"], [])
        self.assertEqual(self.candidates(self.q)["revision"], 0)
        self.review(
            {"decision": "withdrawn"}, request_id="withdraw", expected_revision=1
        )
        self.review(
            {"decision": "withdrawn"},
            409,
            request_id="withdraw-again",
            expected_revision=2,
        )
        group = self.client.get(self.url).json()
        self.assertFalse(group["progress"][0]["annotated"])
        self.assertEqual(group["annotation_count"], 2)
        self.assertEqual(len(self.candidates(self.p)["annotations"]), 2)
        self.event(self.rid, 2, "job_finished", status="failed").raise_for_status()
        self.assertEqual(
            self.client.get(API + "/" + self.rid).json()["run"]["status"], "partial"
        )
        self.assertEqual(self.client.delete(API + "/" + self.rid).status_code, 409)
        self.assertIn(
            self.client.delete(self.url + "/annotations/" + saved["id"]).status_code,
            (404, 405),
        )
        self.assertIn(
            self.client.delete(self.url + "/candidates/" + ids[0]).status_code,
            (404, 405),
        )
        self.assertEqual(self.client.delete(self.url).status_code, 200)
        self.assertEqual(self.client.get(self.url).status_code, 404)
        self.assertEqual(self.client.get(image_url).status_code, 404)
        self.assertEqual(self.post_result(result).status_code, 409)
        self.assertFalse(
            (
                self.root / "generated" / result["generated_image_id"] / "image.png"
            ).exists()
        )
        for table in (
            "preference_annotations",
            "preference_candidates",
            "preference_groups",
            "generation_rounds",
            "lora_eval_runs",
        ):
            self.assertEqual(
                self.db.execute(f"SELECT count(*) FROM {table}").fetchone()[0], 0
            )
        history = self.client.get(
            "/api/generated-images?origin=preference_candidate"
        ).json()
        self.assertEqual(history["total"], 4)
        self.assertTrue(all(i["sample_id"] is None for i in history["items"]))
        self.assertEqual(sum(i["file_state"] == "purged" for i in history["items"]), 2)

    def test_duplicate_file_finite_rewards_and_missing_original(self):
        self.batch()
        self.publish(0, color="red")
        self.publish(1, color="red")
        self.review({"decision": "skip"}, 409)
        ids = [i["id"] for i in self.candidates(self.p)["items"]]
        scores = [{"candidate_id": k, "reward": i} for i, k in enumerate(ids)]
        for invalid in (
            [scores[0]] * 2,
            [scores[0], {**scores[1], "reward": True}],
            [scores[0], {**scores[1], "reward": "NaN"}],
        ):
            self.review({"decision": "scored", "scores": invalid}, 422, kind="rewards")
        self.review({"decision": "scored", "scores": scores}, kind="rewards")
        self.assertTrue(
            self.client.get(self.url).json()["progress"][0]["rewards_annotated"]
        )
        result = self.publish(2)
        self.publish(3)
        (self.root / "generated" / result["generated_image_id"] / "image.png").unlink()
        self.review({"decision": "tie"}, 409, prompt_item_id=self.q)
        self.assertEqual(self.candidates(self.q)["items"][0]["file_state"], "missing")

    def test_judge_is_vote_only_and_cannot_invent_ids(self):
        self.batch()
        self.publish(0)
        self.publish(1)
        body = {
            "prompt_item_id": self.p,
            "expected_revision": 0,
            "model_id": 7,
        }
        model = ConfiguredModel(
            "openai",
            "https://example.invalid",
            "/chat",
            "judge-v1",
            "private-test-key",
            id=7,
        )

        def judge(text):
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": text}}],
                    "usage": {"prompt_tokens": 30, "completion_tokens": 12, "total_tokens": 42},
                },
                request=httpx.Request("POST", "https://example.invalid/chat"),
            )

        with (
            patch.object(self.client.app.state.llm, "resolve", return_value=model),
            patch("server.app.llm.client.httpx.post") as send,
        ):
            for extra in ({"request_id": "old-client"}, {"llm_call_id": 123}):
                self.assertEqual(
                    self.client.post(self.url + "/model-review", json={**body, **extra}).status_code, 422
                )
            send.assert_not_called()
            send.return_value = judge('{"decision":"pair","chosen":3,"rejected":2}')
            self.assertEqual(
                self.client.post(self.url + "/model-review", json=body).status_code, 502
            )
            self.assertEqual(self.candidates(self.p)["annotations"], [])
            failed = self.db.execute("SELECT id, status FROM llm_calls").fetchone()
            self.assertEqual(failed["status"], "failed")
            send.return_value = judge(scored_reply(15, 90))
            response = self.client.post(self.url + "/model-review", json=body)
            self.assertEqual(response.status_code, 200, response.text)
            vote = response.json()
            self.assertNotIn("request_id", vote)
            self.assertIs(type(vote["llm_call_id"]), int)
            self.assertNotEqual(vote["llm_call_id"], failed["id"])
            self.assertEqual(self.candidates(self.p)["annotations"], [vote])
            receipt = self.db.execute(
                """SELECT a.request_id, c.id, c.task_id, c.item_id, c.model_id, c.status, c.total_tokens
                   FROM preference_annotations a JOIN llm_calls c
                     ON c.id=json_extract(a.validate_json,'$.judge_context.llm_call_id')
                   WHERE a.id=?""",
                (vote["id"],),
            ).fetchone()
            self.assertIsNotNone(receipt)
            self.assertIsNone(receipt["request_id"])
            self.assertIsNone(receipt["item_id"])
            self.assertEqual((receipt["model_id"], receipt["status"], receipt["total_tokens"]), (7, "succeeded", 42))
            self.assertEqual(receipt["id"], vote["llm_call_id"])
            context = vote["validate_json"]["judge_context"]
            self.assertEqual((context["task_id"], context["llm_call_id"]), (receipt["task_id"], receipt["id"]))
            calls = self.client.get(f"/api/tasks/{receipt['task_id']}/llm-calls")
            self.assertEqual(calls.status_code, 200, calls.text)
            self.assertEqual([c["id"] for c in calls.json()["items"]], [receipt["id"]])
            self.assertEqual(calls.json()["items"][0]["item_rel_path"], self.p)
            self.assertNotIn("private-test-key", calls.text)
            self.assertEqual(
                self.client.post(self.url + "/model-review", json={**body, "model_id": 8}).status_code, 409
            )
            self.assertEqual(
                self.client.post(self.url + "/model-review", json=body).json(), vote
            )
            self.assertEqual(send.call_count, 2)
            self.assertEqual(
                len(send.call_args.kwargs["json"]["messages"][-1]["content"]), 3
            )
            self.assertNotIn("private-test-key", str(vote))
            self.assertEqual((vote["actor_type"], vote["role"]), ("model", "vote"))
            self.assertFalse(
                self.client.get(self.url).json()["progress"][0]["annotated"]
            )
            value = vote["validate_json"]
            self.assertNotIn("chosen_id", value)
            self.assertNotIn("rejected_id", value)
            self.assertEqual([s["candidate_id"] for s in value["scores"]], value["display_order"])
            decision = {"decision": "scored", "scores": value["scores"]}
            self.review({**decision, "based_on_ids": ["bad"]}, 422, kind="rewards", expected_revision=1)
            accepted = self.review({**decision, "based_on_ids": [vote["id"]]}, kind="rewards", expected_revision=1)
            self.assertEqual(accepted["request_id"], "human1")
            self.assertNotIn("llm_call_id", accepted)
            self.assertTrue(self.client.get(self.url).json()["progress"][0]["rewards_annotated"])
            send.return_value = judge(scored_reply(0, 90))
            response = self.client.post(
                self.url + "/model-review",
                json={
                    **body,
                    "expected_revision": 2,
                    "kind": "rewards",
                },
            )
            self.assertEqual(
                response.json()["validate_json"]["scores"][1]["reward"], 0.9
            )
            scored = response.json()
            self.assertNotIn("request_id", scored)
            self.assertNotEqual(scored["llm_call_id"], receipt["id"])
            log = self.client.get("/api/llm-calls").json()
            self.assertEqual([c["id"] for c in log["items"]], [scored["llm_call_id"], receipt["id"], failed["id"]])
            self.assertEqual(log["summary"]["total_tokens"], 3 * 42)
            self.assertEqual(len(log["tasks"]), 3)
            self.assertFalse(self.db.execute("PRAGMA foreign_key_check").fetchall())

    def test_concurrent_votes_detect_conflict_and_cancel_before_removing(self):
        self.batch()
        self.publish(0)
        self.publish(1)

        def send(request_id):
            return self.client.post(
                self.url + "/annotations",
                json={
                    "prompt_item_id": self.p,
                    "request_id": request_id,
                    "expected_revision": 0,
                    "role": "vote",
                    "validate_json": {"version": 1, "decision": "unsure"},
                },
            ).status_code

        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(sorted(pool.map(send, ["aa", "bb"])), [200, 409])
        self.agent.cancel_job.return_value = {"status": "cancelled"}
        self.assertEqual(
            self.client.post(API + "/" + self.rid + "/cancel").json()["status"],
            "cancelled",
        )
        self.assertEqual(self.candidates(self.q)["items"][0]["status"], "cancelled")
        self.assertEqual(self.client.delete(self.url).status_code, 200)
        self.agent.delete_job.assert_called_once_with(self.rid, target_nodes=["spark-0"])

    def test_inflight_model_replay_calls_provider_once(self):
        self.batch()
        self.publish(0)
        self.publish(1)
        body = {
            "prompt_item_id": self.p,
            "expected_revision": 0,
            "model_id": 7,
        }
        model = ConfiguredModel(
            "anthropic",
            "https://example.invalid",
            "/messages",
            "judge",
            "ignored",
            id=7,
        )
        with (
            patch.object(self.client.app.state.llm, "resolve", return_value=model),
            patch(
                "server.app.llm.client.httpx.post",
                return_value=httpx.Response(
                    200, request=httpx.Request("POST", "https://example.invalid/messages"),
                    json={"content": [{"type": "text", "text": scored_reply(50, 50)}]},
                ),
            ) as send,
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            responses = list(
                pool.map(
                    lambda _: self.client.post(self.url + "/model-review", json=body),
                    range(2),
                )
            )
        self.assertEqual([response.status_code for response in responses], [200, 200])
        self.assertEqual(responses[0].json()["id"], responses[1].json()["id"])
        self.assertEqual(responses[0].json()["llm_call_id"], responses[1].json()["llm_call_id"])
        self.assertEqual(self.db.execute("SELECT count(*) FROM llm_calls").fetchone()[0], 1)
        send.assert_called_once()

    def test_four_image_reviews_link_real_calls_and_group_deletion_cleans_only_its_receipts(self):
        self.batch(images_per_prompt=4)
        for i in range(4):
            self.publish(i)
        model = ConfiguredModel("openai", "https://example.invalid", "/chat", "judge", "ignored", id=7)
        body = {"prompt_item_id": self.p, "expected_revision": 0, "model_id": model.id}
        reply = httpx.Response(
            200,
            json={"choices": [{"message": {"content": scored_reply(5, 25, 90, 40)}}]},
            request=httpx.Request("POST", "https://example.invalid/chat"),
        )
        with (
            patch.object(self.client.app.state.llm, "resolve", return_value=model),
            patch("server.app.llm.client.httpx.post", side_effect=[httpx.ReadTimeout("secret"), reply, reply]) as send,
        ):
            endpoint = self.url + "/model-review"
            failed = self.client.post(endpoint, json=body)
            self.assertEqual(failed.status_code, 504)
            self.assertNotIn("secret", failed.text)
            self.assertEqual(self.candidates(self.p)["revision"], 0)
            task_ids = []
            for i in range(2):
                body["expected_revision"] = i
                response = self.client.post(endpoint, json=body)
                self.assertEqual(response.status_code, 200, response.text)
                vote = response.json()
                value = vote["validate_json"]
                self.assertEqual([s["candidate_id"] for s in value["scores"]], value["display_order"])
                self.assertEqual([s["reward"] for s in value["scores"]], [0.05, 0.25, 0.9, 0.4])
                self.assertEqual(len(send.call_args.kwargs["json"]["messages"][-1]["content"]), 5)
                task_ids.append(value["judge_context"]["task_id"])
                self.assertEqual(self.client.post(endpoint, json=body).json(), vote)
                self.assertEqual(self.client.delete("/api/tasks/" + task_ids[-1]).status_code, 409)
            self.assertEqual(send.call_count, 3)
        log = self.client.get("/api/llm-calls").json()
        self.assertEqual(log["total"], 3)
        self.assertEqual(log["items"][-1]["status"], "failed")
        self.assertNotIn("secret", str(log))
        history = self.candidates(self.p)["annotations"]
        self.assertEqual([v["llm_call_id"] for v in history], [c["id"] for c in log["items"][:2]])
        self.assertEqual([c["task_id"] for c in log["items"][:2]], task_ids[::-1])
        self.assertEqual(len(set(task_ids)), 2)
        self.assertFalse(self.client.get("/api/tasks").json()["items"])
        self.assertEqual(self.candidates(self.p, blind=True)["annotations"], [])
        self.agent.cancel_job.return_value = {"status": "cancelled"}
        self.client.post(API + "/" + self.rid + "/cancel").raise_for_status()
        self.client.delete(self.url).raise_for_status()
        self.assertEqual(self.client.get("/api/llm-calls").json()["total"], 0)
        self.assertFalse(self.db.execute("SELECT 1 FROM tasks WHERE task_type='model_review'").fetchall())
        self.assertFalse(self.db.execute("PRAGMA foreign_key_check").fetchall())

    def test_model_result_cannot_overwrite_a_concurrent_human_decision(self):
        self.batch()
        self.publish(0)
        self.publish(1)
        body = {"prompt_item_id": self.p, "expected_revision": 0, "model_id": 7}
        model = ConfiguredModel("openai", "https://example.invalid", "/chat", "judge", "ignored", id=7)
        sent = Event()
        release = Event()

        def delayed(*args, **kwargs):
            sent.set()
            self.assertTrue(release.wait(10))
            return httpx.Response(
                200, json={"choices": [{"message": {"content": scored_reply(50, 50)}}]},
                request=httpx.Request("POST", "https://example.invalid/chat"),
            )

        with (
            patch.object(self.client.app.state.llm, "resolve", return_value=model),
            patch("server.app.llm.client.httpx.post", side_effect=delayed) as send,
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            endpoint = self.url + "/model-review"
            pending = pool.submit(self.client.post, endpoint, json=body)
            try:
                self.assertTrue(sent.wait(10))
                self.assertEqual(self.client.post(endpoint, json={**body, "model_id": 8}).status_code, 409)
                human = self.review({"decision": "skip"})
            finally:
                release.set()
            self.assertEqual(pending.result(timeout=10).status_code, 409)
            self.assertEqual(self.client.post(endpoint, json=body).status_code, 409)
            send.assert_called_once()
        self.assertEqual(self.candidates(self.p)["annotations"], [human])
        # The supplier did respond; keep the accounting record even though the vote was stale.
        self.assertEqual(self.client.get("/api/llm-calls").json()["total"], 1)

    def test_legacy_model_ids_are_not_calls_and_a_bad_link_rolls_back_the_whole_write(self):
        self.batch()
        self.publish(0)
        self.publish(1)
        with self.db:
            self.db.execute(
                """INSERT INTO preference_annotations
                   (id,group_id,prompt_item_id,request_id,revision,kind,role,actor_type,
                    actor_ref,rubric_version,validate_json,created_at)
                   VALUES ('legacy',?,?,'1',1,'pairwise','vote','model','old','v1',
                           '{"version":1,"decision":"skip"}','now')""",
                (self.group["id"], self.p),
            )
        legacy = self.candidates(self.p)["annotations"][0]
        self.assertNotIn("request_id", legacy)
        self.assertIsNone(legacy["llm_call_id"])
        model = ConfiguredModel("openai", "https://example.invalid", "/chat", "judge", "ignored", id=7)
        body = {"prompt_item_id": self.p, "expected_revision": 1, "model_id": 7}
        reply = httpx.Response(
            200, json={"choices": [{"message": {"content": scored_reply(50, 50)}}]},
            request=httpx.Request("POST", "https://example.invalid/chat"),
        )
        def broken_link(*args, **kwargs):
            return insert_call(*args, **kwargs) + 1

        with (
            patch.object(self.client.app.state.llm, "resolve", return_value=model),
            patch("server.app.llm.client.httpx.post", return_value=reply),
        ):
            with (
                patch("server.app.services.preference_annotations.insert_call", side_effect=broken_link),
                self.assertRaisesRegex(sqlite3.IntegrityError, "successful LLM call"),
            ):
                self.client.post(self.url + "/model-review", json=body)
            self.assertEqual(self.candidates(self.p)["annotations"], [legacy])
            self.assertIsNone(self.db.execute("SELECT 1 FROM tasks WHERE task_type='model_review'").fetchone())
            self.assertIsNone(self.db.execute("SELECT 1 FROM llm_calls").fetchone())
            fresh = self.client.post(self.url + "/model-review", json=body)
            self.assertEqual(fresh.status_code, 200, fresh.text)
            self.assertEqual(fresh.json()["llm_call_id"], self.db.execute("SELECT id FROM llm_calls").fetchone()[0])
            self.assertEqual(self.candidates(self.p)["annotations"], [fresh.json(), legacy])

    def test_summary_cannot_publish_a_candidate_without_uploaded_image(self):
        self.batch()
        image = self.spec["images"][0]
        response = self.event(
            self.rid,
            1,
            "job_finished",
            status="succeeded",
            round_id=self.spec["round_id"],
            samples=[
                {
                    "prompt_index": 0,
                    "status": "succeeded",
                    "image_relpath": "prompt_00.png",
                    "generated_image_id": image["generated_image_id"],
                    "file_sha256": "f" * 64,
                }
            ],
        )
        self.assertEqual(response.status_code, 409, response.text)
        self.assertEqual(self.candidates(self.p)["items"][0]["status"], "pending")
        self.assertEqual(
            self.client.get(API + "/" + self.rid).json()["run"]["generated"], 0
        )
