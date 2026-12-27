"""Training batch discovery and pre-insert checks against a temporary workspace."""

import json
from unittest.mock import patch

from server.app.services.train_agent_client import FALLBACK_PLUGINS, TrainAgentClient
from server.app.utils.errors import ServiceError
from server.tests.test_evaluations import CACHE, EvaluationFixture

JOBS = "/api/training/jobs"
SIZES = "/api/training/batch-sizes"
DIGEST = "sha256:" + "a" * 64
OTHER_DIGEST = "sha256:" + "b" * 64


class TestTrainBatches(EvaluationFixture):
    def setUp(self):
        super().setUp()
        self.legacy = self.repo.trainer_images.get_default("diffsynth_studio")
        self.image = self.repo.trainer_images.create(
            {
                "backend_id": "diffsynth_studio",
                "image_ref": "test:batch",
                "image_digest": DIGEST,
                "is_default": True,
            }
        )
        self.agent.get_batch_sizes.return_value = {"micro_batch_sizes": [1, 2], "image_digest": DIGEST}
        self.query = {"train_cache_id": "fc_old", "backend_id": "diffsynth_studio"}
        self.request = {
            **self.query,
            "display_name": "batch",
            "validation": {"enabled": False},
            "training": {"micro_batch_size": 2, "gradient_accumulation_steps": 2},
        }

    def ready_h3_cache(self, name, pixels, count=8):
        with self.db:
            self.db.execute("UPDATE exported_datasets SET sample_count=? WHERE id='d'", (count,))
        result = self.client.post(CACHE + "/train", json={
            "dataset_id": "d", "model_id": "m",
            "resolution_profile": {"name": name, "mode": "max_pixels", "max_pixels": pixels},
        })
        self.assertEqual(result.status_code, 202, result.text)
        cache_id = result.json()["feature_cache"]["id"]
        self.repo.feature_caches.update_status(cache_id, status="ready", item_count=count)
        return cache_id

    def test_h3_high_resolution_uses_verified_batch_sizes_on_one_or_two_nodes(self):
        supported = [1, 2, 4, 8]
        self.agent.get_batch_sizes.return_value["micro_batch_sizes"] = supported
        for name, pixels in (("2k_ar", 2560 * 1440), ("4k_ar", 3840 * 2160)):
            cache_id = self.ready_h3_cache(name, pixels, count=16)
            for nodes in (["spark-0"], ["spark-0", "spark-1"]):
                with self.subTest(name=name, nodes=nodes):
                    self.agent.get_plugins.return_value = {
                        **FALLBACK_PLUGINS, "source": "train-agent" if len(nodes) == 2 else "fallback",
                    }
                    query = {**self.query, "train_cache_id": cache_id, "target_nodes": nodes}
                    sizes = self.client.get(SIZES, params=query).json()
                    self.assertEqual(sizes["micro_batch_sizes"], supported)
                    for batch in supported:
                        training = {"micro_batch_size": batch, "gradient_accumulation_steps": 4}
                        result = self.client.post(JOBS, json={**self.request, **query, "training": training})
                        self.assertEqual(result.status_code, 202, result.text)
                        submitted = self.agent.submit_train_job.call_args.args[0]
                        self.assertEqual(submitted["train_cache_id"], cache_id)
                        self.assertEqual(submitted["target_nodes"], nodes)
                        self.assertEqual(submitted["training"]["micro_batch_size"], batch)
                        self.assertEqual(submitted["training"]["gradient_accumulation_steps"], 4)
                        if batch > 2:
                            self.assertEqual(submitted["train_cache_item_count"], 16)

    def test_h3_filters_by_sample_count_without_requiring_a_whole_accumulation_window(self):
        self.agent.get_batch_sizes.return_value["micro_batch_sizes"] = [1, 2, 4, 8]
        cache_id = self.ready_h3_cache("4k_ar", 3840 * 2160, count=15)
        dual = {"train_cache_id": cache_id, "target_nodes": ["spark-0", "spark-1"]}
        single = {**dual, "target_nodes": ["spark-0"]}
        self.assertEqual(self.client.get(SIZES, params=dual).json()["micro_batch_sizes"], [1, 2, 4])
        self.assertEqual(self.client.get(SIZES, params=single).json()["micro_batch_sizes"], [1, 2, 4, 8])
        body = {**self.request, **dual, "training": {"micro_batch_size": 8, "gradient_accumulation_steps": 8}}
        result = self.client.post(JOBS, json=body)
        self.assertEqual(result.status_code, 409, result.text)
        self.assertIn("样本不足", result.json()["detail"])
        self.agent.submit_train_job.assert_not_called()
        self.assertEqual(self.client.post(JOBS, json={**body, **single}).status_code, 202)
        self.assertEqual(self.client.post(JOBS, json={**body, "training": {"micro_batch_size": 4}}).status_code, 202)

    def test_old_h3_image_or_profile_cannot_enable_larger_batches(self):
        for batch in (4, 8):
            body = {**self.request, "training": {"micro_batch_size": batch}}
            self.assertEqual(self.client.post(JOBS, json=body).status_code, 409)
        self.agent.get_batch_sizes.return_value["micro_batch_sizes"] = [1, 2, 4, 8]
        model = FALLBACK_PLUGINS["models"][0]
        legacy = {**model, "capabilities": {**model["capabilities"], "micro_batch_sizes": [1, 2]}}
        self.agent.get_plugins.return_value = {"source": "train-agent", "models": [legacy]}
        self.assertEqual(self.client.get(SIZES, params=self.query).json()["micro_batch_sizes"], [1, 2])
        self.assertEqual(self.client.post(JOBS, json=body).status_code, 422)
        self.agent.submit_train_job.assert_not_called()

    def test_h3_4k_still_rechecks_image_support_before_submission(self):
        cache_id = self.ready_h3_cache("4k_ar", 3840 * 2160)
        query = {**self.query, "train_cache_id": cache_id}
        self.assertEqual(self.client.get(SIZES, params=query).json()["micro_batch_sizes"], [1, 2])
        self.agent.get_batch_sizes.return_value = {"micro_batch_sizes": [1], "image_digest": DIGEST}
        result = self.client.post(JOBS, json={**self.request, **query})
        self.assertEqual(result.status_code, 409, result.text)
        self.agent.submit_train_job.assert_not_called()

    def test_h3_custom_pixel_limits_do_not_require_the_original_precache_job_for_batch_sizes(self):
        for name, pixels in (("custom", 1920 * 1080 + 1), ("1080p_ar", 3840 * 2160), ("4k_ar", 1280 * 720)):
            with self.subTest(name=name):
                cache_id = self.ready_h3_cache(name, pixels)
                spec = self.agent.submit_precache_job.call_args.args[0]
                self.assertEqual(spec["resolution_profile"]["max_pixels"], pixels)
                sizes = self.client.get(SIZES, params={"train_cache_id": cache_id}).json()
                self.assertEqual(sizes["micro_batch_sizes"], [1, 2])
                result = self.client.post(JOBS, json={**self.request, "train_cache_id": cache_id})
                self.assertEqual(result.status_code, 202, result.text)

    def test_probe_and_submit_on_one_or_two_nodes(self):
        self.repo.feature_caches.update_status("fc_old", status="ready", item_count=9210)
        for nodes, k in [(["spark-0"], 4), (["spark-0", "spark-1"], 2)]:
            with self.subTest(nodes=nodes):
                query = {**self.query, "target_nodes": nodes}
                response = self.client.get(SIZES, params=query)
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json()["micro_batch_sizes"], [1, 2])
                self.assertEqual(response.json()["image_digest"], DIGEST)
                self.assertEqual(response.headers["cache-control"], "no-store")
                probe = {
                    "backend_id": "diffsynth_studio",
                    "model_profile_id": "minimax_h3_image",
                    "target_nodes": nodes,
                    "image_ref": "test:batch",
                    "expected_digest": DIGEST,
                }
                self.agent.get_batch_sizes.assert_called_once_with(probe)
                self.agent.get_batch_sizes.reset_mock()
                training = {"micro_batch_size": 2, "gradient_accumulation_steps": k}
                result = self.client.post(JOBS, json={**self.request, **query, "training": training})
                self.assertEqual(result.status_code, 202, result.text)
                self.agent.get_batch_sizes.assert_called_once_with(probe)
                self.agent.get_batch_sizes.reset_mock()
                stored = self.repo.train_jobs.get(result.json()["id"])
                submitted = self.agent.submit_train_job.call_args.args[0]
                # A legacy Agent receives its original payload. The Server also
                # stores the base revision to check future checkpoint reuse.
                self.assertNotIn("model_revision_sha256", submitted)
                revision = self.repo.local_models.get(stored["model_id"])["revision_sha256"]
                self.assertEqual(stored["spec"], {**submitted, "model_revision_sha256": revision})
                self.assertEqual(submitted["training"], training)
                self.assertEqual(submitted["target_nodes"], nodes)
                self.assertNotIn("callback_token", result.json()["spec"]["runtime"])

    def test_invalid_values_never_create_a_job(self):
        for key, invalid_sizes in [("micro_batch_size", [3, 5, 6, 7, 9, 16]), ("gradient_accumulation_steps", [257])]:
            for invalid in [0, -1, *invalid_sizes, None, True, 1.5, 2.0, "1", ""]:
                with self.subTest(key=key, invalid=invalid):
                    result = self.client.post(JOBS, json={**self.request, "training": {key: invalid}})
                    self.assertEqual(result.status_code, 422, result.text)
        for nodes in [[], [""], ["a", "a"], ["a", "b", "c"]]:
            result = self.client.post(JOBS, json={**self.request, "target_nodes": nodes})
            self.assertEqual(result.status_code, 422, result.text)
        self.agent.get_batch_sizes.assert_not_called()
        self.agent.submit_train_job.assert_not_called()
        self.assertEqual(len(self.repo.train_jobs.list()), 1)  # Only the fixture's historical job.

    def test_multi_image_training_is_limited_to_bf16_sft(self):
        response = self.client.get(SIZES, params={**self.query, "model_precision": "fp8"})
        self.assertEqual(response.json()["micro_batch_sizes"], [1])
        fp8 = {**self.request, "model_precision": "fp8"}
        self.assertEqual(self.client.post(JOBS, json=fp8).status_code, 422)
        dpo = {
            **self.request,
            "preference_version_id": "v",
            "training": {"objective": "flow_dpo", "micro_batch_size": 2},
        }
        self.assertEqual(self.client.post(JOBS, json=dpo).status_code, 422)
        self.agent.get_batch_sizes.assert_not_called()
        self.agent.submit_train_job.assert_not_called()
        self.assertEqual(self.client.post(JOBS, json={**fp8, "training": {}}).status_code, 202)

    def test_old_or_unverified_agents_fail_closed_without_breaking_single_image_jobs(self):
        for answer in [
            ServiceError(404, "old"),
            ServiceError(503, "offline"),
            {},
            {"image_digest": "", "micro_batch_sizes": [1], "reason": "Worker offline"},
            {"image_digest": DIGEST, "micro_batch_sizes": [1]},
            {"image_digest": DIGEST, "micro_batch_sizes": [True, 2]},
            {"image_digest": DIGEST, "micro_batch_sizes": [1, 2, 4]},
            {"image_digest": DIGEST, "micro_batch_sizes": [1, 4, 8]},
            {"image_digest": DIGEST, "micro_batch_sizes": [1, 2, 4, 8], "reason": "Worker offline"},
            {"image_digest": OTHER_DIGEST, "micro_batch_sizes": [1, 2, 4, 8]},
            {"image_digest": OTHER_DIGEST, "micro_batch_sizes": [1, 2]},
        ]:
            with self.subTest(answer=answer):
                self.agent.get_batch_sizes.side_effect = [answer, answer]
                result = self.client.get(SIZES, params=self.query)
                self.assertEqual(result.status_code, 200, result.text)
                self.assertEqual(result.json()["micro_batch_sizes"], [1])
                self.assertTrue(result.json()["reason"])
                reject = self.client.post(JOBS, json=self.request)
                self.assertEqual(reject.status_code, 409, reject.text)
                self.assertEqual(reject.json()["detail"], result.json()["reason"])
        self.agent.submit_train_job.assert_not_called()
        self.assertEqual(len(self.repo.train_jobs.list()), 1)
        self.agent.get_batch_sizes.reset_mock()
        for supplied, k in [({}, 8), ({"gradient_accumulation_steps": 256}, 256)]:
            result = self.client.post(JOBS, json={**self.request, "training": supplied})
            self.assertEqual(result.status_code, 202, result.text)
            self.assertEqual(
                result.json()["spec"]["training"], {"micro_batch_size": 1, "gradient_accumulation_steps": k}
            )
        self.agent.get_batch_sizes.assert_not_called()

    def test_explicit_image_and_default_change(self):
        query = {**self.query, "trainer_image_id": self.legacy["id"]}
        self.assertEqual(self.client.get(SIZES, params=query).json()["micro_batch_sizes"], [1])
        self.assertEqual(self.client.post(JOBS, json={**self.request, **query}).status_code, 409)
        self.agent.get_batch_sizes.assert_not_called()
        self.assertEqual(self.client.get(SIZES, params=self.query).json()["micro_batch_sizes"], [1, 2])
        self.repo.trainer_images.set_default(self.legacy["id"])
        self.assertEqual(self.client.post(JOBS, json=self.request).status_code, 409)
        self.agent.submit_train_job.assert_not_called()
        result = self.client.post(JOBS, json={**self.request, "trainer_image_id": self.image["id"]})
        self.assertEqual(result.status_code, 202, result.text)
        self.assertEqual(result.json()["trainer_image_id"], self.image["id"])

    def test_require_one_complete_micro_batch_per_node_not_a_whole_window(self):
        self.repo.feature_caches.update_status("fc_old", status="ready", item_count=3)
        self.assertEqual(self.client.get(SIZES, params=self.query).json()["micro_batch_sizes"], [1])
        self.assertEqual(self.client.post(JOBS, json=self.request).status_code, 409)
        self.agent.get_batch_sizes.assert_not_called()
        self.repo.feature_caches.update_status("fc_old", status="ready", item_count=4)
        result = self.client.post(JOBS, json=self.request)
        self.assertEqual(result.status_code, 202, result.text)
        self.assertEqual(result.json()["spec"]["training"], self.request["training"])

    def test_job_detail_reports_only_current_numerical_batch_plan(self):
        job = self.client.post(JOBS, json=self.request).json()
        endpoint = f"{JOBS}/{job['id']}"
        path = self.root / "jobs" / job["id"] / "effective_config_rank0.json"
        path.parent.mkdir(parents=True)
        plan = {
            "samples": 5,
            "world_size": 2,
            **self.request["training"],
            "steps_per_epoch": 1,
            "actual_accumulation_steps": 1,
            "effective_batch_size": 4,
        }
        config = {
            "job_id": job["id"],
            "run_token": f"{job['id']}:r0",
            "task_type": "train_dit",
            "node_rank": 0,
            "world_size": 2,
            "batch_plan": {**plan, "cache_manifest": "private"},
            "accelerate_config": "private",
        }
        for invalid in [
            "invalid-json",
            json.dumps({**config, "run_token": "old"}),
            json.dumps({**config, "batch_plan": {**plan, "micro_batch_size": 1}}),
            json.dumps({**config, "batch_plan": {**plan, "effective_batch_size": 8}}),
            json.dumps({**config, "batch_plan": {**plan, "actual_accumulation_steps": True}}),
        ]:
            path.write_text(invalid, encoding="utf-8")
            self.assertIsNone(self.client.get(endpoint).json()["batch_plan"])
        path.write_text(json.dumps(config), encoding="utf-8")
        self.assertEqual(self.client.get(endpoint).json()["batch_plan"], plan)
        self.assertNotIn("batch_plan", self.client.get(JOBS).json()["items"][0])

    def test_resume_rechecks_original_image_and_preserves_the_plan(self):
        response = self.client.post(JOBS, json=self.request)
        self.assertEqual(response.status_code, 202, response.text)
        job = response.json()
        self.repo.train_jobs.update(job["id"], status="failed", latest_resume_step=12, latest_resume_state_dir="s12")
        self.repo.trainer_images.set_default(self.legacy["id"])
        endpoint = f"{JOBS}/{job['id']}/resume"
        self.assertEqual(self.client.post(endpoint, json={"training": {"micro_batch_size": 1}}).status_code, 422)
        self.agent.get_batch_sizes.return_value["image_digest"] = OTHER_DIGEST
        self.assertEqual(self.client.post(endpoint, json={}).status_code, 409)
        self.agent.resume_job.assert_not_called()
        self.assertEqual(self.repo.train_jobs.get(job["id"])["retry_count"], 0)
        self.agent.get_batch_sizes.return_value["image_digest"] = DIGEST
        resumed = self.client.post(endpoint, json={})
        self.assertEqual(resumed.status_code, 202, resumed.text)
        self.assertEqual(resumed.json()["spec"], job["spec"])
        self.assertEqual(self.agent.get_batch_sizes.call_args.args[0]["expected_digest"], DIGEST)
        self.agent.resume_job.assert_called_once()

    def test_eight_image_resume_requires_original_capability_even_on_legacy_cache(self):
        self.agent.get_batch_sizes.return_value["micro_batch_sizes"] = [1, 2, 4, 8]
        result = self.client.post(JOBS, json={**self.request, "training": {"micro_batch_size": 8}})
        self.assertEqual(result.status_code, 202, result.text)
        job = result.json()
        self.assertNotIn("train_cache_item_count", job["spec"])
        self.repo.train_jobs.update(job["id"], status="failed", latest_resume_step=12, latest_resume_state_dir="s12")
        endpoint = f"{JOBS}/{job['id']}/resume"
        self.agent.get_batch_sizes.return_value["micro_batch_sizes"] = [1, 2]
        self.assertEqual(self.client.post(endpoint, json={}).status_code, 409)
        self.agent.resume_job.assert_not_called()
        self.agent.get_batch_sizes.return_value["micro_batch_sizes"] = [1, 2, 4, 8]
        resumed = self.client.post(endpoint, json={})
        self.assertEqual(resumed.status_code, 202, resumed.text)
        self.assertEqual(resumed.json()["spec"]["training"]["micro_batch_size"], 8)

    def test_agent_endpoint_and_offline_schema(self):
        client = TrainAgentClient(self.settings)
        with patch.object(client, "_request", side_effect=ServiceError(404, "old")) as send:
            options = client.get_plugins()["backends"][0]["options_schema"]["properties"]
            self.assertEqual(options["micro_batch_size"]["enum"], [1])
            with self.assertRaises(ServiceError):
                client.get_batch_sizes({"image_ref": "test:batch"})
            send.assert_called_with("POST", "/api/v1/training/batch-sizes", body={"image_ref": "test:batch"})
