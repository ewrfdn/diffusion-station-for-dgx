"""Exercise trainer image removal with two registry hosts and real training tables."""

from server.tests.test_evaluations import EvaluationFixture

IMAGES = "/api/training/images"
OLD = "192.168.100.1:5000/h3-diffsynth"
NEW = "192.168.50.149:5001/h3-diffsynth"
DIGEST = "sha256:" + "d" * 64
NODES = ["spark-0", "spark-1"]


class TestRegistryDeletion(EvaluationFixture):
    def setUp(self):
        super().setUp()
        self.agent.get_cluster_status.return_value = {"registry_mode": "nuc", "agent_online": True}
        self.agent.delete_image.return_value = {
            "registry_status": "deleted",
            "registry_deleted": True,
            "registry_job_id": "cleanup-1",
            "gc_status": "confirmation_required",
            "gc_ran": False,
            "deleted_nodes": NODES,
        }
        self.old = self.repo.trainer_images.get_default("diffsynth_studio")
        with self.db:
            self.db.execute("UPDATE trainer_images SET image_ref=?,image_digest=?", (OLD + ":v1", DIGEST))
            self.db.execute("UPDATE train_jobs SET image_digest=?", (DIGEST,))
        self.live = self.register(NEW + ":v1")
        self.register(NEW + ":v2", digest="sha256:" + "e" * 64, default=True)
        self.repo.trainer_images.update_status(self.old["id"], "deprecated")

    def register(self, ref, *, digest=DIGEST, default=False):
        response = self.client.post(
            IMAGES, json={"image_ref": ref, "image_digest": digest, "is_default": default, "synced_nodes": NODES},
        )
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()

    def remove(self, image, expected=200):
        response = self.client.delete(f"{IMAGES}/{image['id']}")
        self.assertEqual(response.status_code, expected, response.text)
        return response.json()

    def test_registry_maintenance_requests_do_not_echo_password_or_rewrite_versions(self):
        before = self.repo.trainer_images.list()
        response = self.client.post(IMAGES, json={"image_ref": " " + NEW + ":v2 ", "image_digest": DIGEST})
        self.assertEqual(response.status_code, 409)
        self.agent.verify_images.return_value = {"items": [], "unregistered": []}
        result = self.client.get(IMAGES + "/verify")
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.headers["cache-control"], "no-store")
        self.assertEqual(self.agent.verify_images.call_args.args[0][0]["synced_nodes"], NODES)
        preview = IMAGES + "/gc/preview"
        password = "test-admin-input"
        bad = self.client.post(preview, json={"password": password, "deep": True})
        self.assertEqual(bad.status_code, 400)
        self.assertNotIn(password, bad.text)
        self.agent.registry_gc.assert_not_called()
        self.agent.registry_gc.return_value = {"preview": "handle", "count": 2, "bytes": 99, "expires": 900}
        ok = self.client.post(preview, json={"password": password})
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(ok.headers["cache-control"], "no-store")
        self.assertNotIn(password, ok.text)
        self.agent.registry_gc.assert_called_once_with("preview", {"password": password})
        self.assertEqual(before, self.repo.trainer_images.list())

    def test_cross_host_and_cross_repo_are_independent_and_nuc_gc_needs_confirmation(self):
        self.register(NEW + "-other:v1")
        result = self.remove(self.live)
        self.agent.get_cluster_status.assert_not_called()
        self.assertTrue(self.agent.delete_image.call_args.kwargs["delete_from_registry"])
        self.assertEqual(result["registry_job_id"], "cleanup-1")
        self.assertEqual(result["gc_status"], "confirmation_required")
        self.assertFalse(result["gc_ran"])
        self.agent.registry_gc.assert_not_called()
        self.assertEqual(self.repo.train_jobs.get("train_old")["trainer_image_id"], self.old["id"])
        self.assertEqual(self.repo.feature_caches.get("fc_old")["status"], "ready")

    def test_only_nuc_can_remove_a_single_tag_from_a_shared_manifest(self):
        other = self.register(NEW + ":alias")
        self.remove(self.live)
        self.assertTrue(self.agent.delete_image.call_args.kwargs["delete_from_registry"])
        self.assertEqual(self.agent.delete_image.call_args.kwargs["image_ref"], NEW + ":v1")
        self.assertEqual(self.repo.trainer_images.get(other["id"])["image_digest"], DIGEST)
        self.register(NEW + ":another-alias")
        self.agent.get_cluster_status.return_value = {"agent_online": True}
        self.agent.delete_image.return_value = {"deleted_nodes": NODES}
        self.assertEqual(self.remove(other)["registry_status"], "skipped_shared_digest")
        self.assertFalse(self.agent.delete_image.call_args.kwargs["delete_from_registry"])
        self.assertFalse(self.agent.delete_image.call_args.kwargs["run_gc"])

    def test_retry_partial_node_failure_keeps_identity_and_reports_gc_separately(self):
        self.agent.delete_image.return_value.update(deleted_nodes=["spark-0"], failed_nodes={"spark-1": "offline"})
        self.remove(self.live, 502)
        row = self.repo.trainer_images.get(self.live["id"])
        self.assertEqual(row["status"], "deprecated")
        self.assertIsNone(row["deleted_at"])
        self.assertEqual(row["synced_nodes"], NODES)
        self.agent.delete_image.return_value.update(failed_nodes={})
        self.remove(self.live, 502)  # Missing acknowledgement even without an error.
        self.agent.delete_image.return_value.update(
            deleted_nodes=NODES, registry_status="already_absent", gc_status="failed", gc_error="GC pending",
        )
        result = self.remove(self.live)
        self.assertEqual(result["gc_error"], "GC pending")
        self.assertEqual(result["gc_status"], "failed")
        self.assertIsNone(self.repo.trainer_images.get(self.live["id"]))

    def test_resumable_job_pins_old_id_and_last_migrated_copy(self):
        self.repo.train_jobs.update("train_old", status="failed", latest_resume_state_dir="s10", latest_resume_step=10)
        self.remove(self.old, 409)
        self.remove(self.live, 409)
        self.agent.delete_image.assert_not_called()
        self.register(NEW + ":backup")
        self.remove(self.live)
        self.remove(self.old, 409)

    def test_checkpoint_protects_weights_only_resume(self):
        point = self.repo.lora_checkpoints.upsert("train_old", {"step": 1, "file_path": "c.safetensors"})
        self.remove(self.old, 409)
        self.remove(self.live, 409)
        self.agent.delete_image.assert_not_called()
        self.repo.lora_checkpoints.mark_pruned([point["id"]])
        self.remove(self.live)

    def test_resumable_partial_cache_uses_original_id_and_digest(self):
        self.repo.feature_caches.update_status("fc_old", status="failed")
        self.repo.precache_jobs.create({
            "id": "partial", "feature_cache_id": "fc_old", "trainer_image_id": self.old["id"],
            "image_digest": DIGEST, "target_nodes": NODES, "status": "paused",
        })
        for status in ("paused", "failed"):
            with self.subTest(status=status):
                self.repo.precache_jobs.update("partial", status=status)
                self.remove(self.old, 409)
                self.remove(self.live, 409)
        self.agent.delete_image.assert_not_called()
        self.repo.precache_jobs.update("partial", status="failed", error_code="AGENT_UNAVAILABLE")
        self.remove(self.live)

    def test_prompt_encoder_digest_is_pinned_until_another_active_label_exists(self):
        self.repo.trainer_images.set_default(self.old["id"])
        self.cache(self.sid)
        cache_id = self.complete_cache()["feature_cache_id"]
        self.repo.trainer_images.update_status(self.old["id"], "deprecated")
        self.remove(self.live, 409)
        self.agent.delete_image.assert_not_called()
        self.register(NEW + ":encoder")
        self.remove(self.live)
        self.assertEqual(self.repo.feature_caches.get(cache_id)["status"], "ready")

    def test_retryable_evaluation_keeps_pinned_id_even_if_digest_has_an_alias(self):
        self.register(NEW + ":alias")
        self.repo.trainer_images.set_default(self.live["id"])
        self.cache(self.sid)
        cache_id = self.complete_cache()["feature_cache_id"]
        run, = self.post_runs(val_cache_id=cache_id, weights=[0.75])
        self.repo.trainer_images.update_status(self.live["id"], "deprecated")
        self.remove(self.live, 409)
        self.event(run["id"], 1, "job_finished", status="failed").raise_for_status()
        self.remove(self.live, 409)
        self.agent.delete_image.assert_not_called()
