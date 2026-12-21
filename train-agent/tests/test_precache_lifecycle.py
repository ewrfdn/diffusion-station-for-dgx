from __future__ import annotations

import asyncio
import csv
import json
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import httpx
from test_precache_shard import _write_archive
from test_train_agent import _make_config, _write_tar
from train_agent.master.node_executor import LocalExecutor, RemoteWorkerClient
from train_agent.master.orchestrator import JobOrchestrator, ManagedJobState
from train_agent.master.precache import EncodingRate, validate_cache_identity
from train_agent.master.watchdog import ClusterWatchdog
from train_agent.models import (
    ContainerStatus,
    HardwareTelemetry,
    NodeInventory,
    PrecacheJobSpec,
    PrecacheShardStatus,
    PrepareDatasetViewRequest,
    SyncStatus,
    WorkerHeartbeat,
)
from train_agent.plugins.registry import PluginRegistry
from train_agent.sync import verify_preference_csvs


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
        dataset = self.cfg.paths.dataset_root / "ds"
        (dataset / "shards").mkdir(parents=True)
        _write_tar(dataset / "shards/shard_000.tar", [
            (f"{key}.{ext}", key.encode()) for key in "abcd" for ext in ("jpg", "txt")
        ])
        view = dataset / "unpacked/views/diffsynth_studio"
        view.mkdir(parents=True)
        shard = view / "metadata_shard_0.csv"
        old_csv = "image,prompt,sample_id\r\n" + "".join(f"images/{k}.jpg,{k},{k}\r\n" for k in "abcd")
        shard.write_bytes(old_csv.encode())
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
            self.assertIn(f"{dataset / 'shards'}:/workspace/datasets/shards:ro", req.docker_spec.volumes)
            self.assertIn(f"{self.cfg.paths.cache_root}:/workspace/cache:rw", req.docker_spec.volumes)
            self.assertIn(str(job_dir / "dataset_views.py"), req.docker_spec.staged_files)
            self.assertIn(str(job_dir / "precache_runner.py"), req.docker_spec.staged_files)
            data = json.loads(req.docker_spec.staged_files[str(job_dir / "run_spec_rank0.json")])
            self.assertEqual(data["dataset_dir"], "/workspace/datasets")
            self.assertNotIn("unpacked", json.dumps(data))
            self.assertEqual(data["shard_plan"]["valid_indices"], [0, 2])
            self.assertEqual(data["shard_plan"]["invalid_indices"], [1])
            self.assertFalse((cache / ".verified").exists())
            _write_archive(features / "1.pth")
            _write_archive(features / "3.pth")
            _write_archive(cache / "empty_prompt_embed.pt")
            return "cid"

        self.orch.local_executor.start_container = start
        status = ContainerStatus(
            container_id="cid", container_name="enc", run_token="pc:r1", state="exited",
            exit_code=0, classification="succeeded",
        )
        self.orch.local_executor.container_status = AsyncMock(return_value=status)

        async def stop(cid, req):
            self.orch.local_executor.container_status.assert_awaited_once_with("cid")
            self.assertEqual(self.orch._jobs["pc"].current_stage, "P_VERIFYING")
            self.assertEqual((cid, req.run_token, req.reason), ("cid", "pc:r1", "encoding_complete"))
            self.assertFalse((cache / ".verified").exists())
            return status

        self.orch.local_executor.stop_container = AsyncMock(side_effect=stop)
        result = await self.orch.resume_precache_job("pc")
        await asyncio.wait_for(self.orch._tasks["pc"], timeout=10)
        self.assertEqual(result.status, "succeeded", result.error_detail)
        self.orch.local_executor.stop_container.assert_awaited_once()
        self.assertEqual(result.node_containers, {})
        self.assertEqual(result.processed_count, 4)
        self.assertTrue((cache / ".verified").is_file())
        self.assertEqual(shard.read_bytes(), old_csv.encode())
        self.assertFalse((dataset / "unpacked/images").exists())

    def _two_nodes(self, worker_caption: bytes):
        worker_cfg = _make_config(self.cfg.paths.work_root.parent / "worker", "worker")
        worker = LocalExecutor(worker_cfg, MagicMock(), MagicMock())
        for cfg, caption in [(self.cfg, b"caption"), (worker_cfg, worker_caption)]:
            shards = cfg.paths.dataset_root / "ds/shards"
            shards.mkdir(parents=True)
            _write_tar(shards / "shard_000.tar", [("a.jpg", b"image"), ("a.txt", caption)])
        self.orch.record_worker_heartbeat(WorkerHeartbeat(
            node_id=worker.node_id, rdma_ip="127.0.0.1", rdma_ifname="lo", worker_api_url="http://worker.invalid",
            hardware=HardwareTelemetry(mem_total_gb=128, mem_available_gb=115),
            inventory=NodeInventory(models={"m": ""}, datasets={"ds": ""}),
        ))
        self.spec.target_nodes.append(worker.node_id)
        self.job.target_nodes = self.spec.target_nodes
        self.job.spec = self.spec.model_dump()
        self.job.node_containers.clear()
        self.orch._executor_for = lambda node: worker if node == worker.node_id else self.orch.local_executor
        self.orch._run_preflight_and_align_images = AsyncMock()
        self.orch._emit_event = AsyncMock()
        return worker, worker_cfg

    async def test_nodes_disagree_on_tar_caption_before_encoding(self):
        worker, _ = self._two_nodes(b"changed")
        worker.start_container = AsyncMock()
        await self.orch._run_precache_pipeline(self.job, self.spec)
        self.assertEqual(self.job.status, "failed")
        self.assertIn("CSV", self.job.error_detail)
        self.docker.start.assert_not_called()
        worker.start_container.assert_not_awaited()
        self.assertFalse((self.cfg.paths.cache_root / "fc/.precache.json").exists())

    async def test_paused_dpo_upgrades_only_an_exact_legacy_marker_after_archiving(self):
        dataset = self.cfg.paths.dataset_root / "ds"
        (dataset / "shards").mkdir(parents=True)
        self.spec.dataset_manifest_sha256 = "rev"
        (dataset / "manifest.json").write_text(json.dumps({
            "revision_sha256": "rev", "purpose": "preference", "sample_count": 2,
        }))
        _write_tar(dataset / "shards/data.tar", [
            (f"{i:06d}.{ext}", data) for i in (1, 2) for ext, data in (("png", b"image"), ("txt", b"prompt"))
        ])
        plan = await self.orch.local_executor.plan_dataset_view(
            PrepareDatasetViewRequest(dataset_id="ds", num_shards=1)
        )
        cache = self.cfg.paths.cache_root / "fc"
        (cache / "shard_0/0").mkdir(parents=True)
        feature = cache / "shard_0/0/0.pth"
        _write_archive(feature)
        before = feature.read_bytes()
        marker = cache / ".precache.json"
        csv_file = cache / "metadata_shard_0.csv"
        old = {"cache_key": "key", "nodes": self.spec.target_nodes, "image": self.spec.trainer_image.expected_digest,
               "csv_sha256": plan.csv_sha256}
        for patch in ({"cache_key": "other"}, {"image": "other"}, {"nodes": ["other"]},
                      {"csv_sha256": ["changed"]}, {"dataset_purpose": "sft"}, {"extra": 1}):
            marker.write_text(json.dumps({**old, **patch}))
            with self.subTest(patch=patch), self.assertRaisesRegex(ValueError, "Cache inputs"):
                validate_cache_identity(self.cfg.paths, self.spec, "key", plan)
            self.assertEqual(json.loads(marker.read_text()), {**old, **patch})
            self.assertFalse(csv_file.exists())

        marker.write_text(json.dumps(old))
        (cache / ".verified").write_text("key")
        with self.assertRaisesRegex(ValueError, "Cache inputs"):
            validate_cache_identity(self.cfg.paths, self.spec, "key", plan)
        self.assertEqual(json.loads(marker.read_text()), old)
        (cache / ".verified").unlink()
        csv_file.write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "Cached CSV"):
            validate_cache_identity(self.cfg.paths, self.spec, "key", plan)
        self.assertEqual(json.loads(marker.read_text()), old)
        csv_file.unlink()
        validate_cache_identity(self.cfg.paths, self.spec, "key", plan)
        self.assertEqual(json.loads(marker.read_text()), {**old, "dataset_purpose": "preference"})
        verify_preference_csvs(cache, "key")
        self.assertEqual(feature.read_bytes(), before)
        self.assertFalse((cache / ".verified").exists())

    async def test_dpo_retains_full_csv_by_cache_including_resumed_rows_and_both_ranks(self):
        worker, worker_cfg = self._two_nodes(b"caption")
        master = self.orch.local_executor
        caption = '原词, "quoted"\n换行'
        cache = self.cfg.paths.cache_root / "fc"
        remote = worker_cfg.paths.cache_root / "fc"
        dataset = self.cfg.paths.dataset_root / "ds"
        self.spec.dataset_manifest_sha256 = "dataset-rev"
        (dataset / "manifest.json").write_text(json.dumps({
            "revision_sha256": "dataset-rev", "purpose": "preference", "sample_count": 4,
        }))
        _write_tar(dataset / "shards/shard_000.tar", [
            (f"{i:06d}.{ext}", data) for i in range(1, 5)
            for ext, data in (("png", b"image"), ("txt", caption.encode()))
        ])
        (dataset / "versions").mkdir()
        (dataset / "versions/private.tar").touch()
        cache.mkdir(parents=True)
        plan = await master.plan_dataset_view(PrepareDatasetViewRequest(dataset_id="ds", num_shards=2))
        key = self.orch.registry.get_backend(self.spec.backend_id).compute_cache_key(
            self.spec, self.orch.registry.get_model(self.spec.model_profile_id)
        )
        validate_cache_identity(self.cfg.paths, self.spec, key, plan)
        (cache / "metadata_shard_0.csv").unlink()
        (cache / "shard_0/0").mkdir(parents=True)
        _write_archive(cache / "shard_0/0/0.pth")

        async def start_master(_req):
            _write_archive(cache / "shard_0/0/1.pth")
            _write_archive(cache / "empty_prompt_embed.pt")
            return "cid"

        async def start_worker(_req):
            (remote / "shard_1/0").mkdir(parents=True)
            for i in range(2):
                _write_archive(remote / f"shard_1/0/{i}.pth")
            return "cid"

        async def sync(req):
            if req.scope == "dataset":
                self.assertIn("versions/", req.exclude_patterns)
                shutil.copytree(dataset, worker_cfg.paths.dataset_root / "ds", dirs_exist_ok=True,
                                ignore=shutil.ignore_patterns("versions"))
            elif req.write_verified_marker:
                shutil.copytree(cache, remote, dirs_exist_ok=True, ignore=shutil.ignore_patterns("shard_1"))
                verify_preference_csvs(remote, req.expected_manifest_sha256)
            else:
                shutil.copytree(remote / "shard_1", cache / "shard_1")
            return SyncStatus(sync_id="sync", scope=req.scope, status="succeeded")

        for node, start in ((master, start_master), (worker, start_worker)):
            status = ContainerStatus(container_id="cid", container_name="enc", run_token="pc:r0",
                                     state="exited", exit_code=0, classification="succeeded")
            node.start_container = start
            node.container_status = AsyncMock(return_value=status)
            node.stop_container = AsyncMock(return_value=status)
            node.sync_pull = sync
        await self.orch._run_precache_pipeline(self.job, self.spec)
        self.assertEqual(self.job.status, "succeeded", self.job.error_detail)
        for root in (cache, remote):
            self.assertEqual(json.loads((root / ".precache.json").read_text())["dataset_purpose"], "preference")
            for rank in range(2):
                with (root / f"metadata_shard_{rank}.csv").open(encoding="utf-8", newline="") as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual([r["sample_id"] for r in rows], [f"{rank+1:06d}", f"{rank+3:06d}"])
                self.assertEqual([r["prompt"] for r in rows], [caption, caption])
                for index in range(2):
                    self.assertTrue((root / f"shard_{rank}/0/{index}.pth").is_file())
        (cache / "metadata_shard_1.csv").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "DPO index"):
            verify_preference_csvs(cache, key)
        with self.assertRaisesRegex(ValueError, "Cached CSV"):
            validate_cache_identity(self.cfg.paths, self.spec, key, plan)

    async def test_old_worker_cannot_fall_back_to_host_extraction(self):
        client = RemoteWorkerClient("worker", "http://worker.invalid", "test")
        request = httpx.Request("POST", "http://worker.invalid/worker/v1/datasets/plan-shards")
        client._post = AsyncMock(side_effect=httpx.HTTPStatusError(
            "Not found", request=request, response=httpx.Response(404, request=request)
        ))
        with self.assertRaisesRegex(RuntimeError, "Update train-agent"):
            await client.prepare_dataset_view(PrepareDatasetViewRequest(dataset_id="ds"))
        client._post.assert_awaited_once()
        self.assertEqual(client._post.await_args.args[0], request.url.path)

    async def test_one_sample_skips_empty_worker_shard_but_syncs_cache(self):
        worker, worker_cfg = self._two_nodes(b"caption")
        cache = self.cfg.paths.cache_root / "fc"
        local = self.orch.local_executor

        async def start(_req):
            (cache / "shard_0/0").mkdir(parents=True)
            _write_archive(cache / "shard_0/0/0.pth")
            _write_archive(cache / "empty_prompt_embed.pt")
            return "cid"

        async def pull(req):
            shutil.copytree(cache, worker_cfg.paths.cache_root / "fc")
            return SyncStatus(sync_id="one", scope=req.scope, status="succeeded")

        status = ContainerStatus(container_id="cid", container_name="enc", run_token="pc:r0",
                                 state="exited", exit_code=0, classification="succeeded")
        local.start_container = start
        local.container_status = AsyncMock(return_value=status)
        local.stop_container = AsyncMock(return_value=status)
        local.sync_pull = AsyncMock()
        worker.start_container = AsyncMock()
        worker.sync_pull = AsyncMock(side_effect=pull)
        await self.orch._run_precache_pipeline(self.job, self.spec)
        self.assertEqual(self.job.status, "succeeded", self.job.error_detail)
        local.sync_pull.assert_not_awaited()
        worker.start_container.assert_not_awaited()
        worker.sync_pull.assert_awaited_once()
        self.assertTrue((worker_cfg.paths.cache_root / "fc/shard_0/0/0.pth").is_file())
        for cfg in (self.cfg, worker_cfg):
            self.assertFalse((cfg.paths.dataset_root / "ds/unpacked").exists())

    def test_rate_uses_slowest_shard_not_previous_run(self):
        rate = EncodingRate(100, 2)
        self.assertEqual(rate.update(100, [35, 30]), (None, None))
        self.assertEqual(rate.update(110, [45, 35]), (1.5, 30))
        self.assertEqual(rate.update(200, [50, 40]), (0.111, 180))
