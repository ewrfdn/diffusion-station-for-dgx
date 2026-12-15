from __future__ import annotations

import asyncio
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

from test_train_agent import _make_config
from test_precache_shard import _write_archive
from train_agent.master.orchestrator import JobOrchestrator, ManagedJobState
from train_agent.master.precache import EncodingRate
from train_agent.master.watchdog import ClusterWatchdog
from train_agent.models import ContainerStatus, PrecacheJobSpec, PrecacheShardStatus, PrepareDatasetViewResponse
from train_agent.plugins.registry import PluginRegistry


class TestPrecacheLifecycle(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cfg = _make_config(Path(tmp.name))
        self.docker = MagicMock()
        self.orch = JobOrchestrator(self.cfg, PluginRegistry.default(), docker=self.docker)
        self.spec = PrecacheJobSpec(
            job_id="pc", feature_cache_id="fc", cache_type="train_feature",
            backend_id="diffsynth_studio", model_profile_id="minimax_h3_image",
            target_nodes=[self.cfg.node_id], model_id="m", dataset_id="ds",
            resolution_profile={"name": "720p_ar", "mode": "max_pixels", "max_pixels": 921600},
            trainer_image={"id": "i", "image_ref": "test:v1", "expected_digest": "sha256:123"},
            callback_url="http://localhost/unused",
        )
        self.job = ManagedJobState(
            job_id="pc", kind="precache", run_token="pc:r0", status="running",
            current_stage="P_ENCODING", target_nodes=[self.cfg.node_id],
            spec=self.spec.model_dump(), callback_url="", stall_timeout_sec=3600, total_count=4,
            node_containers={self.cfg.node_id: "cid"},
        )
        self.orch._jobs["pc"] = self.job
        self.orch._active_job_id = "pc"

    async def test_real_progress_prevents_timeout_but_stall_still_aborts(self):
        status = ContainerStatus(container_id="cid", container_name="enc", run_token="pc:r0",
                                 state="exited", exit_code=0, classification="succeeded")
        self.orch.local_executor.container_status = AsyncMock(return_value=status)
        self.orch._inspect_shards = AsyncMock(return_value=[PrecacheShardStatus(completed=4)])
        self.job.last_progress_monotonic = time.monotonic() - 3700
        await self.orch._monitor_encoding(self.job, self.spec)
        await ClusterWatchdog(self.orch).check_once()
        self.assertEqual(self.job.status, "running")
        self.job.last_progress_monotonic -= 3700
        await self.orch._monitor_encoding(self.job, self.spec)
        await ClusterWatchdog(self.orch).check_once()
        self.assertEqual(self.job.error_code, "PROGRESS_STALL_TIMEOUT")
        self.assertIn("cache output", self.job.error_detail)

    async def test_pause_waits_until_stopped_then_records_latest_files(self):
        status = ContainerStatus(container_id="cid", container_name="enc", run_token="pc:r0", state="exited")
        self.orch.local_executor.stop_container = AsyncMock(return_value=status)
        self.orch._inspect_shards = AsyncMock(return_value=[PrecacheShardStatus(completed=2)])
        self.assertEqual(self.orch.pause_precache_job("pc").status, "pausing")
        self.assertFalse(await self.orch._monitor_encoding(self.job, self.spec))
        self.assertEqual((self.job.status, self.job.processed_count), ("paused", 2))
        self.orch.local_executor.stop_container.assert_awaited_once()
        self.assertEqual(self.job.node_containers, {})

    async def test_power_loss_releases_cluster_and_resumes_with_unique_token(self):
        self.orch._persist_job(self.job)
        fresh = JobOrchestrator(self.cfg, PluginRegistry.default(), docker=self.docker)
        self.assertEqual(fresh.get_job("pc")["status"], "paused")
        self.assertIsNone(fresh.get_active_run_info())
        self.docker.cleanup_zombies.assert_called_with(set())
        fresh._run_precache_pipeline = AsyncMock()
        job = await fresh.resume_precache_job("pc")
        self.assertEqual(job.run_token, "pc:r1")
        with self.assertRaises(RuntimeError):
            await fresh.resume_precache_job("pc")
        await fresh._tasks["pc"]

    async def test_legacy_failed_job_reuses_only_verified_indices_and_publishes(self):
        self.job.status = "failed"
        self.orch._active_job_id = None
        self.orch._run_preflight_and_align_images = AsyncMock()
        self.orch._emit_event = AsyncMock()
        view = self.cfg.paths.dataset_root / "ds/unpacked/views/diffsynth_studio"
        view.mkdir(parents=True)
        shard = view / "metadata_shard_0.csv"
        shard.write_text("image,prompt,sample_id\na,a,1\nb,b,2\nc,c,3\nd,d,4\n")
        self.orch.local_executor.prepare_dataset_view = AsyncMock(
            return_value=PrepareDatasetViewResponse(dataset_id="ds", sample_count=4)
        )
        cache = self.cfg.paths.cache_root / "fc"
        features = cache / "shard_0/0"
        features.mkdir(parents=True)
        _write_archive(features / "0.pth")
        (features / "1.pth").write_bytes(b"cut off")
        _write_archive(features / "2.pth")
        job_dir = self.cfg.paths.jobs_root / "pc"
        job_dir.mkdir(parents=True)
        (job_dir / "run_spec_rank0.json").write_text(json.dumps(dict(self.spec.model_dump(), node_rank=0, world_size=1)))

        async def start(req):
            self.assertEqual(req.docker_spec.entrypoint, "python")
            data = json.loads(req.docker_spec.staged_files[str(job_dir / "run_spec_rank0.json")])
            self.assertEqual(data["shard_plan"]["valid_indices"], [0, 2])
            self.assertEqual(data["shard_plan"]["invalid_indices"], [1])
            self.assertFalse((cache / ".verified").exists())
            _write_archive(features / "1.pth")
            _write_archive(features / "3.pth")
            _write_archive(cache / "empty_prompt_embed.pt")
            return "cid"

        self.orch.local_executor.start_container = start
        self.orch.local_executor.container_status = AsyncMock(return_value=ContainerStatus(
            container_id="cid", container_name="enc", run_token="pc:r1", state="exited", classification="succeeded"
        ))
        result = await self.orch.resume_precache_job("pc")
        await asyncio.wait_for(self.orch._tasks["pc"], timeout=10)
        self.assertEqual(result.status, "succeeded", result.error_detail)
        self.assertEqual(result.processed_count, 4)
        self.assertTrue((cache / ".verified").is_file())

    def test_rate_uses_slowest_shard_not_previous_run(self):
        rate = EncodingRate(100, 2)
        self.assertEqual(rate.update(100, [35, 30]), (None, None))
        self.assertEqual(rate.update(110, [45, 35]), (1.5, 30))
        self.assertEqual(rate.update(200, [50, 40]), (0.111, 180))
