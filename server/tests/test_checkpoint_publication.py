"""Exercise publication and checkpoint retention using a temporary workbench and mock Agent."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from server.app.utils.errors import ServiceError
from server.tests import test_evaluations
from server.tests.test_training_integration import _write_synthetic_peft_safetensors

PUBLISH = "/api/loras/assets/publish"
JOB = "/api/training/jobs/train_old"


class CheckpointPublicationTest(test_evaluations.EvaluationFixture):
    def setUp(self):
        super().setUp()
        self.agent.get_plugins.return_value = {"models": []}
        self.directory = self.root / "jobs" / "train_old"
        self.marker = self.directory / ".published-checkpoints" / "50.lock"
        self.ckpt = self.checkpoint(50)
        self.source = Path(self.ckpt["file_path"])
        self.body = {"checkpoint_id": self.ckpt["id"], "name": "test", "link_to_comfyui": True}

    def checkpoint(self, step):
        path = self.directory / "checkpoints" / f"step_{step:06d}.safetensors"
        _write_synthetic_peft_safetensors(path)
        return self.repo.lora_checkpoints.upsert(
            "train_old",
            {
                "step": step,
                "file_path": str(path),
                "sha256": test_evaluations.sha(path.read_bytes()),
                "file_size_bytes": path.stat().st_size,
            },
        )

    def test_concurrent_publication_is_once_even_after_archival_and_removal(self):
        with ThreadPoolExecutor(2) as pool:
            responses = list(
                pool.map(lambda v: self.client.post(PUBLISH, json={**self.body, "version": v}), ("v1", "v2"))
            )
        self.assertEqual(sorted(r.status_code for r in responses), [201, 409])
        asset = next(r.json() for r in responses if r.status_code == 201)
        self.assertEqual(len(list(self.settings.comfyui_loras_dir.iterdir())), 1)
        self.assertEqual(self.client.get(JOB).json()["job"]["last_published_step"], 50)
        self.assertEqual(self.client.get("/api/training/jobs").json()["items"][0]["last_published_step"], 50)
        self.assertEqual(self.repo.lora_checkpoints.get(self.ckpt["id"])["published_once"], 1)
        self.assertTrue(self.marker.is_file())

        self.repo.lora_assets.update(asset["id"], {"status": "archived"})
        self.assertEqual(self.client.post(PUBLISH, json=self.body).status_code, 409)
        self.repo.lora_assets.delete(asset["id"])
        self.assertEqual(self.client.post(PUBLISH, json={**self.body, "name": "other"}).status_code, 409)
        self.agent.get_plugins.assert_called_once()
        self.marker.unlink()
        self.client.app.state.lora_assets.restore_publication_markers()
        self.assertTrue(self.marker.is_file())
        self.assertEqual(self.client.delete(JOB).status_code, 409)
        self.agent.delete_job.assert_not_called()
        self.assertTrue(self.source.is_file())

    def test_failure_cleans_only_new_artifacts_and_preserves_retry(self):
        initial = set(self.settings.lora_assets_root.iterdir())
        link = self.settings.comfyui_loras_dir / "test_v1.safetensors"
        # A foreign key failure occurs after conversion and ComfyUI linking.
        self.assertEqual(
            self.client.post(PUBLISH, json={**self.body, "cover_sample_id": "missing"}).status_code, 409
        )
        self.assertFalse(link.exists())
        self.assertFalse(self.marker.exists())
        self.assertEqual(self.repo.lora_checkpoints.get(self.ckpt["id"])["published_once"], 0)
        link.write_bytes(b"another asset")
        self.assertEqual(self.client.post(PUBLISH, json=self.body).status_code, 409)
        self.assertEqual(link.read_bytes(), b"another asset")
        self.assertFalse(self.marker.exists())
        self.assertEqual(set(self.settings.lora_assets_root.iterdir()), initial)
        self.assertEqual(self.client.post(PUBLISH, json={**self.body, "name": "new"}).status_code, 201)

    def test_prune_resume_and_replayed_manifest(self):
        original = self.source.read_bytes()
        self.source.write_bytes(b"x" * len(original))
        self.assertEqual(self.client.post(PUBLISH, json=self.body).status_code, 409)
        self.source.write_bytes(original)
        self.assertEqual(self.client.post(PUBLISH, json=self.body).status_code, 201)
        repeated = self.repo.lora_checkpoints.upsert("train_old", self.ckpt)
        self.assertEqual(repeated["published_once"], 1)
        with self.assertRaises(ServiceError):
            self.repo.lora_checkpoints.upsert("train_old", {**self.ckpt, "sha256": "b" * 64})

        other = self.checkpoint(40)
        pruned = self.client.post("/api/loras/jobs/train_old/checkpoints/prune", json={}).json()
        self.assertEqual(pruned["kept_ids"], [self.ckpt["id"]])
        self.assertEqual(pruned["pruned_count"], 1)
        self.assertFalse(Path(other["file_path"]).exists())
        self.assertEqual(self.source.read_bytes(), original)
        self.repo.train_jobs.update("train_old", latest_resume_step=25, latest_resume_state_dir="step_000025")
        for mode in ("exact_state", "weights_only"):
            self.assertEqual(self.client.post(JOB + "/resume", json={"resume_mode": mode}).status_code, 409)
        self.agent.resume_job.assert_not_called()
        self.assertEqual(len(self.repo.lora_checkpoints.list("train_old")), 2)
        self.repo.train_jobs.update("train_old", latest_resume_step=50, latest_resume_state_dir="step_000050")
        self.marker.unlink()
        tail = self.checkpoint(60)
        self.agent.resume_job.side_effect = ServiceError(409, "agent refused")
        self.assertEqual(self.client.post(JOB + "/resume", json={}).status_code, 409)
        self.assertTrue(self.marker.is_file())
        self.assertIsNotNone(self.repo.lora_checkpoints.get(tail["id"]))
        self.agent.resume_job.reset_mock(side_effect=True)
        self.assertEqual(
            self.client.post(JOB + "/resume", json={"resume_mode": "exact_state"}).status_code, 202
        )
        self.agent.resume_job.assert_called_once()
        self.assertIsNone(self.repo.lora_checkpoints.get(tail["id"]))

    def test_stale_checkpoint_path_cannot_unlink_published_file(self):
        self.assertEqual(self.client.post(PUBLISH, json=self.body).status_code, 201)
        self.repo.lora_checkpoints.upsert("train_old", {**self.ckpt, "id": "cb_old", "step": 51})
        self.assertEqual(
            self.client.post("/api/loras/jobs/train_old/checkpoints/prune", json={}).status_code, 409
        )
        self.assertTrue(self.source.exists())
