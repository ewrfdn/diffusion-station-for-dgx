"""Exercise immutable base-model image plans and their historical provenance."""

from server.app.services import lora_eval_runs
from server.tests.test_evaluations import EvaluationFixture, sha


class BaseEvaluationHistoryTest(EvaluationFixture):
    def setUp(self):
        super().setUp()
        self.agent.get_cluster_status.return_value = {"agent_online": True, "supports_base_evaluation": True}
        self.cache(self.sid)
        self.cid = self.complete_cache()["feature_cache_id"]

    def start_base(self):
        run, = self.post_runs(
            base_model_id="m", lora_asset_id=None, val_cache_id=self.cid, weights=[0],
            seed_mode="fixed", seed="27",
        )
        return run

    def test_base_generation_history_preserves_model_and_seed_without_fake_weights(self):
        run = self.start_base()
        spec = self.agent.submit_eval_job.call_args.args[0]
        self.assertTrue(spec["base_only"])
        self.repo.local_models.rename("m", "Renamed after submission")
        history = self.client.get("/api/generated-images", params={"origin": "eval_sample", "model_id": "m"}).json()
        self.assertEqual(history["total"], 2)
        planned = {img["generated_image_id"]: img["params"] for img in spec["images"]}
        for row in history["items"]:
            params = row["params"]
            self.assertEqual(params, planned[row["id"]])
            self.assertIsNone(row["checkpoint_id"])
            self.assertEqual(params["lora_weight"], 0)
            self.assertEqual(params["seed"], "27")
            self.assertNotEqual(params["cache_seed"], "27")
            self.assertEqual(params["runtime"]["model_revision_sha256"], "rev")
            self.assertTrue({"lora_sha256", "checkpoint_id"}.isdisjoint(params["runtime"]))
            source = params["source"]
            self.assertEqual(source["run_id"], run["id"])
            self.assertEqual(source["source_type"], "base")
            self.assertEqual(source["base_model_id"], "m")
            self.assertEqual(source["base_model_name"], "Test")
            self.assertTrue({"lora_asset_id", "lora_name", "lora_version", "source_checkpoint_id"}.isdisjoint(source))

        token = self.client.app.state.mcp_keys.create("base evaluation test")["token"]
        response = self.client.post("/mcp", headers={
            "Host": "127.0.0.1", "Accept": "application/json, text/event-stream", "Authorization": "Bearer " + token,
        }, json={
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "list_lora_evaluations", "arguments": {}},
        })
        response.raise_for_status()
        entry, = response.json()["result"]["structuredContent"]["items"]
        self.assertEqual(entry["source_type"], "base")
        self.assertEqual(entry["source_id"], "m")
        self.assertEqual(entry["name"], "Test")
        self.assertNotIn("runtime", entry)

    def test_explicit_zero_strength_comparison_keeps_its_original_weight_source(self):
        self.post_runs(weights=[0], val_cache_id=self.cid)
        params = self.agent.submit_eval_job.call_args.args[0]["images"][0]["params"]
        self.assertEqual(params["lora_weight"], 0)
        self.assertEqual(params["source"]["lora_asset_id"], "lora_test")
        self.assertEqual(params["runtime"]["lora_sha256"], sha(b"asset"))
        self.assertNotEqual(params["source"].get("source_type"), "base")

    def test_retryable_base_evaluations_hold_the_original_trainer_image(self):
        run = self.start_base()
        image = run["runtime"]["trainer_image"]
        self.event(run["id"], 1, "job_finished", status="failed").raise_for_status()
        self.assertIn(image["id"], lora_eval_runs.protected_image_ids(self.db, image["expected_digest"]))
        self.repo.feature_caches.update_status(self.cid, status="failed")
        self.assertNotIn(image["id"], lora_eval_runs.protected_image_ids(self.db, image["expected_digest"]))
