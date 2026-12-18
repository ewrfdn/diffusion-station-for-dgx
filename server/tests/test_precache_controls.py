from __future__ import annotations

import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

from fastapi.testclient import TestClient

from server.app.main import create_app
from server.app.utils.errors import ServiceError
from server.app.services.train_agent_client import TrainAgentClient
from server.tests.test_training_integration import _make_settings


class PrecacheControlsTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.settings = _make_settings(Path(tmp.name))
        app = create_app(self.settings)
        self.client = self.enterContext(TestClient(app))
        self.client.headers["Authorization"] = f"Bearer {self.settings.token}"
        self.repo = app.state.training
        self.agent = app.state.train_agent = Mock(spec=TrainAgentClient)
        self.agent.get_job.side_effect = ServiceError(503, "offline")
        model_root = self.settings.train_model_root / "mdl"
        for component in ("text_encoder", "processor"):
            files = model_root / "files" / component
            files.mkdir(parents=True)
            (files / "config.json").write_text("{}", encoding="utf-8")
        self.repo.local_models.create({
            "id": "mdl", "display_name": "H3", "model_profile_id": "minimax_h3_image",
            "bind_mode": "bundle_dir", "source_paths": {}, "mount_dir": str(model_root),
            "revision_sha256": "rev", "total_bytes": 100,
        })
        self.repo.trainer_images.create({
            "backend_id": "diffsynth_studio", "image_ref": "h3:v1", "image_digest": "sha256:abc", "is_default": True,
        })
        self.repo.exported_datasets.create({
            "id": "ds", "display_name": "dataset", "sample_count": 9210, "shard_count": 2,
            "total_bytes": 1000, "mount_dir": "/data/ds", "manifest_sha256": "datarev",
        })
        self.agent.submit_precache_job.side_effect = lambda spec: {
            "status": "queued", "run_token": f"{spec['job_id']}:r0", "seq": 0, "total_count": 0,
        }
        self.body = {
            "dataset_id": "ds", "model_id": "mdl",
            "resolution_profile": {"name": "720p_ar", "mode": "max_pixels"},
        }
        result = self.client.post("/api/training/caches/train", json=self.body)
        self.assertEqual(result.status_code, 202, result.text)
        self.job = result.json()["precache_job"]["id"]
        self.cache = result.json()["feature_cache"]["id"]
        self.path = f"/api/training/precache-jobs/{self.job}"

    def event(self, seq, event_type, payload, attempt=0):
        response = self.client.post(
            "/api/internal/training/events",
            headers={"Authorization": f"Bearer {self.settings.effective_train_agent_token}"},
            json={
                "job_id": self.job, "seq": seq, "run_token": f"{self.job}:r{attempt}",
                "event_id": f"e{seq}", "timestamp": "2026-12-15T01:26:00Z", "type": event_type, "payload": payload,
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def latest(self):
        response = self.client.get("/api/training/precache-jobs")
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["items"][0]

    def test_precache_history_retains_sources_after_eviction(self):
        prompts = self.repo.val_prompt_sets.create("验证词", "", [{"prompt_text": "海边日出"}])
        response = self.client.post("/api/training/caches/val", json={
            "model_id": "mdl", "val_prompt_set_id": prompts["id"],
        })
        self.assertEqual(response.status_code, 202, response.text)
        validation = response.json()["precache_job"]
        self.assertEqual(validation["val_prompt_set_id"], prompts["id"])
        for job_id, cache_id in ((self.job, self.cache), (validation["id"], validation["feature_cache_id"])):
            self.repo.precache_jobs.update(job_id, status="succeeded")
            self.repo.feature_caches.update_status(cache_id, status="evicted")
        self.assertEqual(self.client.get("/api/training/caches").json()["items"], [])
        jobs = self.client.get("/api/training/precache-jobs").json()["items"]
        self.assertEqual(
            {job["id"]: (job["cache_type"], job["dataset_id"], job["val_prompt_set_id"]) for job in jobs},
            {self.job: ("train_feature", "ds", None), validation["id"]: ("val_prompt", None, prompts["id"])},
        )

    def test_progress_pause_continue_and_delayed_events(self):
        self.assertEqual(self.client.post(f"{self.path}/pause").status_code, 409)
        self.event(1, "stage_changed", {"to_stage": "P_ENCODING"})
        progress = {"processed_count": 7377, "total_count": 9210, "samples_per_sec": 2.06, "eta_seconds": 890}
        self.assertFalse(self.event(2, "precache_progress", progress)["duplicate"])
        self.assertTrue(self.event(2, "precache_progress", progress)["duplicate"])
        job = self.latest()
        self.assertTrue(job["can_pause"])
        self.assertEqual(job["progress_pct"], 80.1)
        self.assertEqual(job["eta_seconds"], 890)
        self.assertNotIn("run_token", job)
        self.agent.pause_precache_job.return_value = {"status": "pausing", "seq": 2, "run_token": f"{self.job}:r0"}
        pausing = self.client.post(f"{self.path}/pause").json()
        self.assertEqual(pausing["status"], "pausing")
        self.assertEqual(pausing["dataset_id"], "ds")
        self.assertEqual(self.client.delete(f"/api/training/caches/{self.cache}").status_code, 409)
        self.event(3, "job_finished", {"status": "paused", "processed_count": 7380})
        paused = self.latest()
        self.assertTrue(paused["can_resume"])
        self.assertIsNone(paused["eta_seconds"])
        self.assertEqual(paused["processed_count"], 7380)
        self.assertEqual(self.repo.feature_caches.get(self.cache)["status"], "building")
        self.assertEqual(self.client.post("/api/training/caches/train", json=self.body).status_code, 409)
        self.agent.submit_precache_job.assert_called_once()

        def resume(job_id):
            self.event(1, "stage_changed", {"to_stage": "P_ENCODING"}, attempt=1)
            return {"run_token": f"{job_id}:r1", "seq": 0, "status": "queued"}

        self.agent.resume_precache_job.side_effect = resume
        resumed = self.client.post(f"{self.path}/resume")
        self.assertEqual(resumed.status_code, 202, resumed.text)
        self.assertEqual(resumed.json()["status"], "running")
        self.assertEqual(resumed.json()["dataset_id"], "ds")
        self.assertEqual(resumed.json()["processed_count"], 7380)
        self.assertTrue(self.event(4, "job_finished", {"status": "failed"})["duplicate"])
        self.event(3, "precache_progress", {"processed_count": 8000}, attempt=1)
        self.assertTrue(self.event(2, "precache_progress", progress, attempt=1)["duplicate"])
        self.assertEqual(self.latest()["processed_count"], 8000)
        self.event(4, "feature_cache_ready", {
            "feature_cache_id": self.cache, "item_count": 9210, "total_bytes": 20000, "synced_nodes": ["a", "b"],
        }, attempt=1)
        self.event(5, "job_finished", {"status": "succeeded"}, attempt=1)
        self.assertEqual(self.latest()["processed_count"], 9210)
        self.assertEqual(self.repo.feature_caches.get(self.cache)["status"], "ready")
        self.assertEqual(self.client.post(f"{self.path}/resume").status_code, 409)

    def test_reconcile_power_loss_and_missed_completion(self):
        self.event(1, "stage_changed", {"to_stage": "P_ENCODING"})
        self.agent.get_job.side_effect = None
        self.agent.get_job.return_value = {
            "run_token": f"{self.job}:r0", "seq": 1, "status": "paused",
            "processed_count": 502, "total_count": 9210, "error_code": "AGENT_RESTARTED",
        }
        self.assertTrue(self.latest()["can_resume"])
        self.agent.resume_precache_job.side_effect = ServiceError(409, "busy")
        self.assertEqual(self.client.post(f"{self.path}/resume").status_code, 409)
        self.assertEqual(self.latest()["processed_count"], 502)
        self.agent.resume_precache_job.side_effect = None
        self.agent.resume_precache_job.return_value = {"status": "queued", "seq": 0, "run_token": f"{self.job}:r1"}
        resumed = self.client.post(f"{self.path}/resume").json()
        self.assertIsNone(resumed["error_code"])
        self.assertIsNone(resumed["finished_at"])
        self.agent.get_job.return_value = {
            "run_token": f"{self.job}:r1", "seq": 99, "status": "succeeded",
            "cache_result": {"item_count": 9210, "total_bytes": 1234, "synced_nodes": ["a", "b"]},
        }
        self.assertEqual(self.latest()["status"], "succeeded")
        self.assertEqual(self.repo.feature_caches.get(self.cache)["total_bytes"], 1234)

    def test_older_poll_and_callback_do_not_rewind_snapshot(self):
        self.event(1, "stage_changed", {"to_stage": "P_ENCODING"})
        self.agent.get_job.side_effect = None
        snapshot = {
            "status": "running", "current_stage": "P_ENCODING", "run_token": f"{self.job}:r0",
            "seq": 2, "total_count": 9210, "processed_count": 301,
        }
        self.agent.get_job.return_value = snapshot
        self.assertEqual(self.latest()["processed_count"], 301)
        self.event(2, "precache_progress", {"processed_count": 300})
        self.agent.get_job.return_value = {**snapshot, "processed_count": 300}
        self.assertEqual(self.latest()["processed_count"], 301)

    def test_paused_cache_delete_accounts_for_offline_worker(self):
        self.event(1, "job_finished", {"status": "paused", "processed_count": 800})
        self.agent.delete_cache.return_value = {"failed_nodes": {"spark-1": "offline"}, "deleted_nodes": ["spark-0"]}
        result = self.client.delete(f"/api/training/caches/{self.cache}")
        self.assertTrue(result.json()["partial"])
        self.assertEqual(self.agent.delete_cache.call_args.kwargs["target_nodes"], ["spark-0", "spark-1"])
        self.assertEqual(self.repo.feature_caches.get(self.cache)["synced_nodes"], ["spark-1"])

    def test_migrate_failed_job_and_load_partial_counts_once(self):
        self.event(1, "stage_changed", {"to_stage": "P_ENCODING"})
        self.event(2, "job_finished", {"status": "failed", "error_code": "PROGRESS_STALL_TIMEOUT"})
        # Recreate the old table with its narrow status CHECK, retaining the callback log.
        with closing(sqlite3.connect(self.settings.db_path)) as conn:
            conn.executescript("""
                ALTER TABLE precache_jobs RENAME TO current_jobs;
                CREATE TABLE precache_jobs (
                    id TEXT PRIMARY KEY, feature_cache_id TEXT, trainer_image_id TEXT, image_digest TEXT,
                    target_nodes_json TEXT, status TEXT CHECK (status IN ('queued','running','failed','succeeded','cancelled')),
                    current_stage TEXT, progress_pct REAL, error_code TEXT, error_detail TEXT, created_at TEXT,
                    started_at TEXT, finished_at TEXT
                );
                INSERT INTO precache_jobs SELECT id, feature_cache_id, trainer_image_id, image_digest,
                    target_nodes_json, status, current_stage, progress_pct, error_code, error_detail, created_at,
                    started_at, finished_at FROM current_jobs;
                DROP TABLE current_jobs;
                CREATE UNIQUE INDEX precache_jobs_active_cache_uidx ON precache_jobs(feature_cache_id)
                    WHERE status IN ('queued','running');
            """)
        self.repo.initialize()
        self.repo.initialize()
        self.agent.get_job.side_effect = None
        self.agent.get_job.return_value = {
            "status": "failed", "seq": 2, "run_token": f"{self.job}:r0", "processed_count": 7377, "total_count": 9210,
        }
        self.assertEqual(self.latest()["processed_count"], 7377)
        self.assertEqual(self.latest()["error_code"], "PROGRESS_STALL_TIMEOUT")
        self.agent.get_job.assert_called_once_with(self.job)
        self.agent.resume_precache_job.return_value = {"status": "queued", "seq": 0, "run_token": f"{self.job}:r1"}
        self.assertEqual(self.client.post(f"{self.path}/resume").json()["processed_count"], 7377)
        self.event(1, "job_finished", {"status": "paused"}, attempt=1)
        self.assertTrue(self.latest()["can_resume"])
        with closing(sqlite3.connect(self.settings.db_path)) as conn:
            self.assertEqual(conn.execute("PRAGMA foreign_key_check").fetchall(), [])
