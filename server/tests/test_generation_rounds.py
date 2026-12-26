"""Exercise the authenticated Server/Master generation protocol with temporary files and SQLite."""

import hashlib
import json
import sqlite3
from unittest.mock import patch

from PIL import Image

from server.app.services.evaluations import reconcile
from server.tests.test_evaluations import API, LARGE_SEED, EvaluationFixture

REQUEST = "/api/internal/training/validation-requests"
ABANDON = "/api/internal/training/validation-abandon"
RESULT = "/api/internal/generation/results"


class GenerationRoundTest(EvaluationFixture):
    def setUp(self):
        super().setUp()
        self.headers = {"Authorization": "Bearer " + self.settings.effective_train_agent_token}
        self.cache(self.sid)
        self.cache_id = self.complete_cache()["feature_cache_id"]

    def _start_train(self, *, zero=True, parallel=True):
        response = self.client.post(
            "/api/training/jobs",
            json={
                "display_name": "parallel",
                "train_cache_id": "fc_old",
                "val_cache_id": self.cache_id,
                "training": {"eval_every_steps": 37},
                "validation": {
                    "enabled": True,
                    "parallel_generation": parallel,
                    "eval_at_step_zero": zero,
                    "width": 256,
                    "height": 256,
                },
            },
        )
        response.raise_for_status()
        self.assertEqual(self.agent.submit_train_job.call_args.args[0]["validation"]["parallel_generation"], parallel)
        return response.json()["id"]

    def _request(self, job, step, attempt=0, reason=None):
        token = f"{job}:r{attempt}"
        return {
            "job_id": job,
            "run_token": token,
            "step": step,
            "request_id": f"{token}:s{step}",
            "total_steps": 74,
            "reason": reason or ("initial" if step == 0 else "periodic"),
        }

    def _post(self, path, body, expected=200):
        response = self.client.post(path, headers=self.headers, json=body)
        self.assertEqual(response.status_code, expected, response.text)
        return response.json()

    def _result(self, job, plan, pos, *, attempt=0, fail=False, color="green"):
        image = plan["images"][pos]
        gid = image["generated_image_id"]
        result = {
            "job_id": job,
            "run_token": f"{job}:r{attempt}",
            "round_id": plan["round_id"],
            "generated_image_id": gid,
            "retry_count": image["retry_count"],
            "prompt_index": image["prompt_index"],
            "elapsed_ms": 124,
        }
        if fail:
            return {**result, "status": "failed", "error_detail": "render failed"}
        file = self.root / "generation" / "incoming" / plan["round_id"] / gid / "image.png"
        file.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (256, 256), color).save(file)
        return {
            **result,
            "status": "succeeded",
            "width": 256,
            "height": 256,
            "file_size_bytes": file.stat().st_size,
            "file_sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
        }

    def _row(self, gid):
        return dict(self.db.execute("SELECT * FROM generated_images WHERE id=?", (gid,)).fetchone())

    def _eval(self):
        self.agent.submit_eval_job.side_effect = lambda spec: {
            "status": "queued",
            "run_token": f"{spec['job_id']}:r{spec.get('retry_count', 0)}",
            "seq": 0,
            "round_id": spec["round_id"],
        }
        run = self.post_runs(weights=[0.75], width=256, height=256, node_mode="dual")[0]
        self.assertEqual(run["runtime"]["node_mode"], "dual")
        return run["id"], self.agent.submit_eval_job.call_args.args[0]

    def test_eval_plan_roundtrip_and_sparse_retry(self):
        job, plan = self._eval()
        self.assertEqual(plan["node_mode"], "dual")
        self.assertEqual(plan["images"][0]["params"]["seed"], str(LARGE_SEED))
        self.assertEqual(len(plan["images"]), 2)
        first, second = self.client.get(f"{API}/{job}").json()["samples"]
        for sample, item in zip([first, second], plan["images"], strict=True):
            self.assertEqual(sample["generated_image_id"], item["generated_image_id"])
            self.assertEqual(self._row(sample["generated_image_id"])["file_state"], "none")
        done = self._result(job, plan, 1)
        gid = done["generated_image_id"]
        self.assertEqual(self.client.post(RESULT, json=done).status_code, 401)
        self._post(RESULT, {**done, "prompt_index": 0}, 409)
        self._post(RESULT, {**done, "round_id": "../escape"}, 422)
        self._post(RESULT, {**done, "round_id": "gr_missing"}, 409)
        self._post(RESULT, {**done, "file_sha256": "c" * 64}, 409)
        self._post(RESULT, {**done, "width": 257}, 409)
        self._post(RESULT, {**done, "image_relpath": "../escape"}, 422)
        self.assertFalse((self.root / "generated" / gid / "image.png").exists())
        # A legacy callback must not bypass the verified image commit.
        bypass = self.event(
            job,
            1,
            "eval_sample",
            prompt_index=1,
            status="succeeded",
            image_relpath="prompt_01.png",
        )
        self.assertEqual(bypass.status_code, 409)
        receipt = self._post(RESULT, done)
        self.assertTrue(receipt["committed"])
        path = self.root / "generated" / gid / "image.png"
        self.assertEqual(self._row(gid)["file_relpath"], f"generated/{gid}/image.png")
        endpoint = f"{API}/samples/{second['id']}"
        self.assertEqual(self.client.get(endpoint + "/image").content, path.read_bytes())
        self.client.patch(endpoint, json={"verdict": "pass"}).raise_for_status()
        path_in = self.root / "generation/incoming" / plan["round_id"] / gid / "image.png"
        path_in.unlink()
        self.assertEqual(self._post(RESULT, done), receipt)
        self._post(RESULT, {**done, "file_sha256": "c" * 64}, 409)
        failure = self._result(job, plan, 0, fail=True)
        self._post(RESULT, failure)
        self.event(
            job,
            1,
            "job_finished",
            status="partial",
            round_id=plan["round_id"],
            samples=[
                {
                    "prompt_index": 1,
                    "status": "succeeded",
                    "generated_image_id": gid,
                    "image_relpath": "prompt_01.png",
                },
                {
                    "prompt_index": 0,
                    "status": "failed",
                    "generated_image_id": first["generated_image_id"],
                },
            ],
        ).raise_for_status()
        self.client.post(f"{API}/{job}/retry").raise_for_status()
        retry = self.agent.submit_eval_job.call_args.args[0]
        self.assertNotEqual(retry["round_id"], plan["round_id"])
        self.assertEqual(retry["images"], [{**plan["images"][0], "retry_count": 1}])
        self._post(RESULT, failure, 409)
        retry_done = self._result(job, retry, 0, attempt=1)
        self._post(RESULT, retry_done)
        self.agent.get_job.side_effect = None
        self.agent.get_job.return_value = {
            "status": "succeeded",
            "seq": 2,
            "round_id": retry["round_id"],
            "run_token": job + ":r1",
            "samples": [
                {
                    "generated_image_id": first["generated_image_id"],
                    "prompt_index": 0,
                    "status": "succeeded",
                    "image_relpath": "prompt_00.png",
                }
            ],
        }
        reconcile(self.repo, self.agent, self.settings)
        data = self.client.get(f"{API}/{job}").json()
        self.assertEqual(data["run"]["status"], "succeeded")
        self.assertEqual(data["samples"][1]["verdict"], "pass")
        self.client.delete(f"{API}/{job}").raise_for_status()
        self.assertFalse(path.exists())
        self.assertEqual(self._row(gid)["file_state"], "purged")
        self.assertEqual(self.db.execute("PRAGMA foreign_key_check").fetchall(), [])

    def test_pause_fences_old_results_and_resumes_only_unfinished_images(self):
        job, plan = self._eval()
        url = f"{API}/{job}"
        self.event(job, 1, "stage_changed", to_stage="E_GENERATING").raise_for_status()
        done = self._result(job, plan, 1)
        self._post(RESULT, done)
        sample = self.client.get(url).json()["samples"][1]
        self.client.patch(f"{API}/samples/{sample['id']}", json={
            "verdict": "pass", "review_note": "好", "quality_score": 96,
        }).raise_for_status()
        pending = self._result(job, plan, 0)

        def callback_before_reply(rid):
            self.event(rid, 2, "job_finished", status="cancelled", round_id=plan["round_id"],
                       error_code="USER_CANCELLED").raise_for_status()
            return {"run_token": rid + ":r0", "seq": 2, "status": "cancelled"}

        self.agent.cancel_job.side_effect = callback_before_reply
        paused = self.client.post(url + "/pause").json()
        self.assertEqual((paused["status"], paused["generated"], paused["retry_count"]), ("paused", 1, 0))
        self.assertIsNone(paused["error_detail"])
        self._post(RESULT, pending, 409)
        self.assertEqual(self.client.post(url + "/resume").json()["status"], "queued")
        resumed = self.agent.submit_eval_job.call_args.args[0]
        self.assertNotEqual(resumed["round_id"], plan["round_id"])
        self.assertEqual(resumed["images"], [{**plan["images"][0], "retry_count": 1}])
        self.assertEqual(resumed["retry_indices"], [0])
        self._post(RESULT, pending, 409)
        self._post(RESULT, self._result(job, resumed, 0, attempt=1))
        self.event(job, 1, "job_finished", status="succeeded", attempt=1, round_id=resumed["round_id"]).raise_for_status()
        detail = self.client.get(url).json()
        kept = detail["samples"][1]
        self.assertEqual((kept["id"], kept["verdict"], kept["quality_score"], kept["review_note"]),
                         (sample["id"], "pass", 96, "好"))
        self.assertEqual((detail["run"]["status"], detail["run"]["attempt_generated"]), ("succeeded", 2))

    def test_image_training_freezes_inputs_through_edit_resume_and_final(self):
        from server.tests.test_shared_images import png
        from server.tests.test_validation_archive import API as SETS
        from server.tests.test_validation_archive import case, package

        self.agent.get_cluster_status.return_value = {
            "supports_image_validation": True, "supports_training_image_validation": True,
        }
        a, b = "images/a.png", "images/b.png"
        data = package([("1.json", case("edit", [a])), ("2.json", case("reference", [b, a], use_trigger=True)),
                        (a, png("red")), (b, png("blue"))])
        saved = self.client.post(SETS + "/import", files={"file": ("test.zip", data)}).json()
        cached = self.client.post("/api/training/caches/val", json={
            "val_prompt_set_id": saved["id"], "model_id": "m", "width": 256, "height": 256,
            "trigger_word": "ink",
        })
        self.assertEqual(cached.status_code, 202, cached.text)
        self.cache_id = self.complete_cache()["feature_cache_id"]
        job = self._start_train(parallel=False)
        initial = self._post(REQUEST, self._request(job, 0))
        self.assertEqual([i["params"]["positive_prompt"] for i in initial["images"]],
                         ["图 1 的圆环", "ink，图 1 的圆环"])
        for pos in (0, 1):
            self._post(RESULT, self._result(job, initial, pos))
        edit = {"name": "other", "revision": saved["revision"],
                "items": [{"mode": "edit", "prompt_text": "different", "images": [{"upload": 0}]}]}
        result = self.client.put(f"{SETS}/{saved['id']}/image", data={"data": json.dumps(edit)},
                                 files={"files": ("new.png", png("green"))})
        self.assertEqual(result.status_code, 200, result.text)
        periodic = self._post(REQUEST, self._request(job, 37))
        self._post(RESULT, self._result(job, periodic, 1))
        self.assertEqual(len(self.repo.lora_samples.list(job)), 2)
        self.repo.train_jobs.update(job, status="failed", latest_resume_step=37, latest_resume_state_dir="snapshot")
        resumed = self.client.post(f"/api/training/jobs/{job}/resume", json={"resume_mode": "exact_state"})
        self.assertEqual(resumed.status_code, 202, resumed.text)
        retry = self._post(REQUEST, self._request(job, 37, 1, reason="resume"))
        self.assertEqual(retry["images"], [{**periodic["images"][0], "retry_count": 1}])
        self._post(RESULT, self._result(job, retry, 0, attempt=1))
        final = self._post(REQUEST, self._request(job, 74, 1, reason="final"))
        for pos in (0, 1):
            for plan in (periodic, final):
                for key in ("mode", "image_sha256s", "seed", "positive_prompt"):
                    self.assertEqual(plan["images"][pos]["params"][key], initial["images"][pos]["params"][key])
            self._post(RESULT, self._result(job, final, pos, attempt=1))
        samples = self.repo.lora_samples.list(job)
        self.assertEqual(sorted(s["step"] for s in samples), [0, 0, 37, 37, 74, 74])
        self.assertEqual(self.db.execute("SELECT count(*) FROM generated_image_inputs").fetchone()[0], 9)
        self.repo.train_jobs.update(job, status="succeeded")
        self.client.delete(f"/api/training/jobs/{job}").raise_for_status()
        self.client.delete(f"/api/training/caches/{self.cache_id}").raise_for_status()
        self.client.delete(f"{SETS}/{saved['id']}").raise_for_status()
        # History independently pins both original images, including after the output is retired.
        gid = initial["images"][1]["generated_image_id"]
        self.assertEqual(self._row(gid)["file_state"], "purged")
        self.assertEqual(self.client.get(f"/api/images/{gid}/inputs/0?type=generated").content, png("blue"))
        self.assertEqual(self.client.get(f"/api/images/{gid}/inputs/1?type=generated").content, png("red"))
        self.assertFalse(self.db.execute("PRAGMA foreign_key_check").fetchall())

    def test_training_preallocation_atomic_switch_and_failed_redraw(self):
        job = self._start_train()
        request = self._request(job, 0)
        plan = self._post(REQUEST, request)
        self.assertEqual(plan["action"], "generate")
        self.assertEqual(self._post(REQUEST, request), plan)
        self._post(REQUEST, {**request, "total_steps": 75}, 409)
        self.assertEqual(
            self.db.execute("SELECT count(*) FROM train_validation_items").fetchone()[0],
            2,
        )
        self.assertEqual(plan["images"][0]["params"]["seed"], str(LARGE_SEED))
        self.assertNotIn("callback_token", str(plan))
        later = self._result(job, plan, 1)
        self._post(RESULT, later)
        self.assertEqual(self.repo.lora_samples.list(job), [])
        self._post(ABANDON, request, 409)
        self._post(RESULT, self._result(job, plan, 0))
        before = self.repo.lora_samples.list(job)
        self.assertEqual(len(before), 2)
        self.assertEqual(
            [s["generated_image_id"] for s in before],
            [s["generated_image_id"] for s in plan["images"]],
        )
        self.assertIsNone(before[0]["checkpoint_id"])
        url = f"/api/images/{before[0]['id']}?type=train_sample"
        self.client.get(url).raise_for_status()
        self.repo.train_jobs.update(job, status="failed")
        self.repo.train_jobs.update(job, status="queued", retry_count=1, current_step=0)
        self.assertEqual(self._post(REQUEST, request)["action"], "abort")
        redraw = self._post(REQUEST, self._request(job, 0, 1))
        self.assertNotEqual(redraw["images"][0]["generated_image_id"], before[0]["generated_image_id"])
        self._post(RESULT, self._result(job, redraw, 0, attempt=1, color="blue"))
        self._post(RESULT, self._result(job, redraw, 1, attempt=1, fail=True))
        self.assertEqual(self.repo.lora_samples.list(job), before)
        self.repo.train_jobs.update(job, status="failed")
        self.client.delete(f"/api/training/jobs/{job}").raise_for_status()
        self.assertFalse((self.root / "generated" / before[0]["generated_image_id"] / "image.png").exists())

    def test_old_prompt_cache_skipped_request_and_abort_before_dispatch(self):
        self.cache_id = "vc_previous"
        self.repo.feature_caches.create(
            {
                "id": self.cache_id,
                "cache_type": "val_prompt",
                "cache_key": "previous",
                "val_prompt_set_id": self.sid,
                "model_id": "m",
                "backend_id": "diffsynth_studio",
                "mount_dir": str(self.root / "val-cache" / self.cache_id),
                "status": "ready",
                "item_count": 1,
                "prompts_snapshot": [{"index": 3, "label": "", "text": "旧快照", "seed": LARGE_SEED}],
            }
        )
        job = self._start_train()
        self.assertEqual(self.repo.train_jobs.get(job)["total_steps"], 0)
        missed = self._request(job, 0)
        self.assertEqual(self._post(ABANDON, missed)["action"], "skip")
        self.assertEqual(self._post(REQUEST, missed)["action"], "skip")
        plan = self._post(REQUEST, self._request(job, 37))
        self.assertEqual(len(plan["images"]), 1)
        item = plan["images"][0]
        self.assertEqual((item["prompt_index"], item["params"]["positive_prompt"]), (3, "旧快照"))
        self.assertEqual(item["params"]["seed"], str(LARGE_SEED))
        self.assertIsNone(self._row(item["generated_image_id"])["encoding_key"])
        self.assertEqual(self.repo.train_jobs.get(job)["total_steps"], 74)
        # Old training manifests cannot steal this slot, even with an otherwise valid token.
        response = self.event(job, 3, "validation_samples", step=37, images=[{"prompt_index": 3}])
        self.assertTrue(response.json()["duplicate"])
        self.assertEqual(self.repo.lora_samples.list(job), [])
        self._post(RESULT, self._result(job, plan, 0))
        self.assertEqual(self.repo.lora_samples.list(job)[0]["generated_image_id"], item["generated_image_id"])

    def test_invalid_png_and_failed_transaction_cannot_publish(self):
        job = self._start_train()
        req = self._request(job, 0)
        with (
            patch("server.app.services.generated_images._new_id", return_value="gi_" + "0" * 32),
            self.assertRaises(sqlite3.IntegrityError),
        ):
            self.client.post(REQUEST, json=req, headers=self.headers)
        for table in (
            "generation_rounds",
            "generation_round_items",
            "generated_images",
            "train_validation_items",
        ):
            self.assertEqual(self.db.execute(f"SELECT count(*) FROM {table}").fetchone()[0], 0)
        plan = self._post(REQUEST, req)
        packet = self._result(job, plan, 0)
        gid = packet["generated_image_id"]
        incoming = self.root / "generation/incoming" / plan["round_id"] / gid / "image.png"
        for data in (b"not a png", incoming.read_bytes()[:32]):
            incoming.write_bytes(data)
            invalid = {
                **packet,
                "file_size_bytes": len(data),
                "file_sha256": hashlib.sha256(data).hexdigest(),
            }
            self._post(RESULT, invalid, 409)
        self.assertFalse((self.root / "generated" / gid).exists())
        self.assertEqual(self._row(gid)["file_state"], "none")

    def test_skip_abandon_decision_and_final_step(self):
        job = self._start_train(zero=False)
        for step in (0, 35):
            self.assertEqual(self._post(REQUEST, self._request(job, step))["action"], "skip")
        self.assertEqual(
            self.db.execute("SELECT count(*) FROM train_validation_items").fetchone()[0],
            0,
        )
        req = self._request(job, 37)
        plan = self._post(REQUEST, req)
        for _ in range(2):
            self.assertEqual(self._post(ABANDON, req)["action"], "skip")
        self.assertEqual(self._post(REQUEST, req)["action"], "skip")
        self.assertEqual(self._row(plan["images"][0]["generated_image_id"])["status"], "cancelled")
        self._post(RESULT, self._result(job, plan, 0), 409)
        self.repo.train_metrics.upsert(job, [{"step": 35, "epoch": 0.5, "loss": 1.0, "lr": 1e-4}], 74)
        self.assertEqual(self.repo.train_jobs.get(job)["current_step"], 37)
        final = self._request(job, 74, reason="final")
        plan = self._post(REQUEST, final)
        self.assertEqual(self._post(REQUEST, final), plan)
        self.assertEqual(len(plan["images"]), 2)
        self.repo.train_jobs.update(job, status="cancelled")
        self._post(RESULT, self._result(job, plan, 0), 409)
        self.assertEqual(self._row(plan["images"][0]["generated_image_id"])["status"], "cancelled")

    def test_resume_missing_only_and_recover_committed_file(self):
        job = self._start_train()
        plan = self._post(REQUEST, self._request(job, 37))
        done = self._result(job, plan, 1)
        with (
            patch(
                "server.app.services.generation.save_result", side_effect=sqlite3.IntegrityError("rollback")
            ),
            self.assertRaises(sqlite3.IntegrityError),
        ):
            self.client.post(RESULT, json=done, headers=self.headers)
        gid = done["generated_image_id"]
        self.assertTrue((self.root / "generated" / gid / "image.png").exists())
        self.assertEqual(self._row(gid)["status"], "pending")
        self._post(RESULT, done)
        self.repo.train_jobs.update(job, status="failed", latest_resume_step=37)
        self.repo.train_jobs.update(job, status="queued", retry_count=1)
        resumed = self._post(REQUEST, self._request(job, 37, 1, reason="resume"))
        self.assertEqual(resumed["images"], [{**plan["images"][0], "retry_count": 1}])
        self._post(RESULT, self._result(job, resumed, 0, attempt=1))
        self.assertEqual(len(self.repo.lora_samples.list(job)), 2)
        self.repo.train_jobs.update(job, status="failed")
        self.repo.train_jobs.update(job, status="queued", retry_count=2)
        self.assertEqual(
            self._post(REQUEST, self._request(job, 37, 2, reason="resume"))["action"],
            "skip",
        )

    def test_weights_only_restarts_progress_and_never_binds_previous_step_weights(self):
        job = self._start_train()
        previous = self.repo.lora_checkpoints.upsert(
            job,
            {
                "step": 37,
                "file_path": "old",
                "sha256": "a" * 64,
                "file_size_bytes": 10,
            },
        )
        first = self._post(REQUEST, {**self._request(job, 37), "checkpoint_sha256": "a" * 64})
        self.assertEqual(self._row(first["images"][0]["generated_image_id"])["checkpoint_id"], previous["id"])
        self.repo.train_jobs.update(job, status="failed", latest_resume_step=37, latest_resume_state_dir="old")
        response = self.client.post(f"/api/training/jobs/{job}/resume", json={"resume_mode": "weights_only"})
        self.assertEqual(response.status_code, 202, response.text)
        current = self.repo.train_jobs.get(job)
        self.assertEqual(
            (current["current_step"], current["total_steps"], current["latest_resume_step"]), (0, 0, None)
        )
        step_zero = self._post(REQUEST, self._request(job, 0, 1))
        self.assertEqual(step_zero["action"], "generate")
        self.assertIsNone(self._row(step_zero["images"][0]["generated_image_id"])["checkpoint_id"])
        current_plan = self._post(REQUEST, {**self._request(job, 37, 1), "checkpoint_sha256": "b" * 64})
        item = current_plan["images"][0]
        self.assertIsNone(self._row(item["generated_image_id"])["checkpoint_id"])
        self.assertEqual(item["params"]["runtime"]["checkpoint_sha256"], "b" * 64)
        self.assertNotEqual(item["generated_image_id"], first["images"][0]["generated_image_id"])
