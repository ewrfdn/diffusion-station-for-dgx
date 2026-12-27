"""Training image discovery, strict batch requests, rank specs and in-place recovery."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from pydantic import ValidationError
from test_train_agent import _make_config
from train_agent.docker_runner import DockerRunner
from train_agent.master.api import create_master_app
from train_agent.master.node_executor import RemoteWorkerClient
from train_agent.models import (
    BatchSizeRequest,
    ResumeJobRequest,
    TrainingHyperParams,
    TrainingImageInfo,
    TrainJobSpec,
    WorkerHeartbeat,
)
from train_agent.plugins.backend_base import BackendValidationError
from train_agent.worker.api import create_worker_app

REF = "registry:5000/h3:v2"
DIGEST = "sha256:" + "a" * 64
IMAGE_ID = "sha256:" + "b" * 64
IMAGE = TrainingImageInfo(image_id=IMAGE_ID, image_digest=DIGEST, h3_micro_batch_sizes="1,2")
MULTI = IMAGE.model_copy(update={"h3_micro_batch_sizes": "1,2,4,8"})
QUERY = {
    "backend_id": "diffsynth_studio", "model_profile_id": "minimax_h3_image",
    "image_ref": REF, "expected_digest": DIGEST, "target_nodes": ["spark-0"],
}


def make_spec(name="job", nodes=1, batch=2, accum=4):
    return TrainJobSpec(
        job_id=name, backend_id=QUERY["backend_id"], model_profile_id=QUERY["model_profile_id"],
        target_nodes=["spark-0", "spark-1"][:nodes], dataset_id="ds", train_cache_id="fc",
        model_weights={"model_id": "m"},
        training={"micro_batch_size": batch, "gradient_accumulation_steps": accum},
        runtime={
            "trainer_image": {"id": "im", "image_ref": REF, "expected_digest": DIGEST},
            "callback_url": "http://unused",
        },
    )


class TestTrainingBatches(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cfg = _make_config(self.root)
        self.docker = MagicMock(spec=DockerRunner)
        self.docker.inspect_training_image.return_value = IMAGE
        self.docker.start.return_value = "master"
        app = create_master_app(self.cfg, docker=self.docker, enable_watchdog=False)
        await self.enterAsyncContext(app.router.lifespan_context(app))
        self.client = await self.enterAsyncContext(httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://master",
        ))
        self.orch = app.state.orchestrator
        self.orch._run_preflight_and_align_images = AsyncMock()
        self.orch._monitor_training_until_done = AsyncMock()
        self.orch._emit_event = AsyncMock()
        cache = self.cfg.paths.cache_root / "fc"
        cache.mkdir(parents=True)
        (cache / ".verified").touch()
        model = self.cfg.paths.model_root / "m"
        model.mkdir(parents=True)
        (model / "manifest.json").write_text('{"revision_sha256":"rev"}')
        self.orch.record_worker_heartbeat(WorkerHeartbeat(
            node_id="spark-1", rdma_ip="127.0.0.1", rdma_ifname="lo", worker_api_url="http://worker",
            hardware={}, inventory={"models": {"m": "rev"}, "caches": ["fc"]},
        ))

    def test_strict_integer_ranges_and_legacy_defaults(self):
        old = TrainingHyperParams()
        self.assertEqual((old.micro_batch_size, old.gradient_accumulation_steps), (1, 8))
        for key, limit in (("micro_batch_size", 8), ("gradient_accumulation_steps", 256)):
            self.assertEqual(getattr(TrainingHyperParams(**{key: limit}), key), limit)
            for value in (0, -1, 1.5, 1.0, True, "1", None, limit + 1):
                with self.subTest(key=key, value=value), self.assertRaises(ValidationError):
                    TrainingHyperParams(**{key: value})

    def test_inspect_uses_one_local_observation_and_matches_the_repository(self):
        docker = DockerRunner()
        info = {
            "Id": IMAGE_ID, "RepoDigests": ["other@" + IMAGE_ID, "registry:5000/h3@" + DIGEST],
            "Config": {"Labels": {"org.diffusionstation.h3.micro_batch_sizes": "1,2"}},
        }
        with patch.object(docker, "_run_cmd") as run:
            run.return_value = subprocess.CompletedProcess([], 0, json.dumps([info]))
            self.assertEqual(docker.inspect_training_image(REF), IMAGE)
            run.assert_called_once_with(["image", "inspect", "--", REF], timeout=3)
            run.return_value = subprocess.CompletedProcess([], 0, json.dumps([{"Id": IMAGE_ID}]))
            local = docker.inspect_training_image(REF)
            self.assertEqual(local.image_digest, IMAGE_ID)
            self.assertIsNone(local.h3_micro_batch_sizes)
            run.return_value = subprocess.CompletedProcess([], 1, "")
            self.assertIsNone(docker.inspect_training_image(REF))
            run.side_effect = subprocess.TimeoutExpired("docker", 3)
            self.assertIsNone(docker.inspect_training_image(REF))

    async def test_authenticated_discovery_is_read_only_and_conservative(self):
        path = "/api/v1/training/batch-sizes"
        self.assertEqual((await self.client.post(path, json=QUERY)).status_code, 401)
        self.client.headers["Authorization"] = "Bearer srv-tok"
        response = await self.client.post(path, json=QUERY)
        self.assertEqual(response.json(), {"micro_batch_sizes": [1, 2], "image_digest": DIGEST, "reason": None})
        for change in (
            {"backend_id": "other"}, {"model_profile_id": "other"}, {"expected_digest": "any"},
            {"expected_digest": IMAGE_ID}, {"image_ref": "h3:latest"}, {"target_nodes": ["spark-1"]},
            {"target_nodes": ["spark-0", "spark-0"]}, {"target_nodes": ["spark-0", "unknown"]},
        ):
            response = await self.client.post(path, json={**QUERY, **change})
            self.assertEqual(response.json()["micro_batch_sizes"], [1], change)
            self.assertTrue(response.json()["reason"])
        for label in (None, "1", "2", "1,2,4", "1,2,4,8,16", "1,2,4,8 "):
            self.docker.inspect_training_image.return_value = IMAGE.model_copy(update={"h3_micro_batch_sizes": label})
            self.assertEqual((await self.client.post(path, json=QUERY)).json()["micro_batch_sizes"], [1])
            failed = await self.client.post("/api/v1/train-jobs", json=make_spec().model_dump())
            self.assertEqual(failed.status_code, 400)
            self.assertIn("micro_batch_size=2", failed.json()["detail"])
        self.assertFalse(self.orch._jobs)
        self.docker.pull_image.assert_not_called()
        self.docker.start.assert_not_called()

    async def test_worker_requires_cluster_secret_and_all_nodes_must_agree(self):
        worker = create_worker_app(_make_config(self.root, "worker"), docker=self.docker, enable_heartbeat_loop=False)
        path = "/worker/v1/images/inspect"
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=worker), base_url="http://worker") as client:
            self.assertEqual((await client.post(path, json={"image_ref": REF})).status_code, 401)
            response = await client.post(path, json={"image_ref": REF}, headers={"X-Cluster-Secret": "cls-sec"})
            self.assertEqual(TrainingImageInfo.model_validate(response.json()), IMAGE)
        spec = make_spec(nodes=2)
        query = BatchSizeRequest(**{**QUERY, "target_nodes": spec.target_nodes})
        with patch.object(RemoteWorkerClient, "inspect_training_image", new_callable=AsyncMock) as remote:
            remote.return_value = IMAGE
            self.assertEqual((await self.orch.training_batch_sizes(query)).micro_batch_sizes, [1, 2])
            for value in (None, IMAGE.model_copy(update={"image_id": DIGEST}),
                          IMAGE.model_copy(update={"image_digest": IMAGE_ID}),
                          IMAGE.model_copy(update={"h3_micro_batch_sizes": None})):
                remote.return_value = value
                with self.assertRaisesRegex(BackendValidationError, "spark-1"):
                    await self.orch.submit_train_job(spec)
            remote.side_effect = httpx.ConnectError("unreachable")
            self.assertEqual((await self.orch.training_batch_sizes(query)).micro_batch_sizes, [1])
            self.orch._workers["spark-1"].last_seen_monotonic -= 90
            self.assertIn("offline", (await self.orch.training_batch_sizes(query)).reason)
        self.assertFalse(self.orch._jobs)
        self.docker.pull_image.assert_not_called()

    async def test_h3_batch_sizes_intersect_verified_capabilities_on_all_nodes(self):
        self.client.headers["Authorization"] = "Bearer srv-tok"
        query = {**QUERY, "target_nodes": ["spark-0", "spark-1"]}
        for primary, secondary, expected in (
            (MULTI, MULTI, [1, 2, 4, 8]), (IMAGE, MULTI, [1, 2]), (MULTI, IMAGE, [1, 2]),
        ):
            self.docker.inspect_training_image.return_value = primary
            with patch.object(RemoteWorkerClient, "inspect_training_image", return_value=secondary):
                reply = await self.client.post("/api/v1/training/batch-sizes", json=query)
                self.assertEqual(reply.json(), {"micro_batch_sizes": expected, "image_digest": DIGEST, "reason": None})
                if expected == [1, 2]:
                    for batch in (4, 8):
                        error = rf"micro_batch_size={batch} .*support \[1, 2\]"
                        with self.assertRaisesRegex(BackendValidationError, error):
                            await self.orch.submit_train_job(make_spec(nodes=2, batch=batch))
        self.assertFalse(self.orch._jobs)
        self.docker.start.assert_not_called()

    async def test_h3_checks_known_sample_count_before_dispatch(self):
        self.docker.inspect_training_image.return_value = MULTI
        with patch.object(RemoteWorkerClient, "inspect_training_image", return_value=MULTI):
            for batch in (4, 8):
                spec = make_spec(nodes=2, batch=batch)
                spec.train_cache_item_count = 2 * batch - 1
                with self.assertRaisesRegex(BackendValidationError, "Not enough samples"):
                    await self.orch.submit_train_job(spec)
        self.assertFalse(self.orch._jobs)
        self.docker.start.assert_not_called()

    async def test_multi_image_requires_bf16_sft_even_on_a_capable_image(self):
        self.docker.inspect_training_image.return_value = MULTI
        for batch in (2, 4, 8):
            spec = make_spec(batch=batch)
            spec.model_weights.precision = "fp8"
            with self.assertRaisesRegex(BackendValidationError, "SFT with BF16"):
                await self.orch.submit_train_job(spec)
        self.assertFalse(self.orch._jobs)
        self.docker.start.assert_not_called()

    async def test_rank_specs_and_pinned_launch(self):
        for nodes, batch, accum in (
            (1, 1, 8), (2, 1, 4), (1, 2, 4), (2, 2, 2), (1, 4, 2), (2, 4, 1), (1, 8, 1), (2, 8, 1),
        ):
            spec = make_spec(f"job_{nodes}_{batch}", nodes, batch, accum)
            if batch > 2:
                spec.train_cache_item_count = nodes * batch
            image = MULTI if batch > 2 else IMAGE
            self.docker.inspect_training_image.return_value = image
            with (
                patch.object(RemoteWorkerClient, "inspect_training_image", return_value=image),
                patch.object(RemoteWorkerClient, "start_container", return_value="worker") as start,
            ):
                job = await self.orch.submit_train_job(spec)
                await self.orch._tasks[job.job_id]
            self.assertEqual(job.status, "succeeded", job.error_detail)
            self.assertEqual(job.spec["training"]["micro_batch_size"], batch)
            for rank in range(nodes):
                launch = self.docker.start.call_args.args[0] if not rank else start.call_args.args[0].docker_spec
                self.assertEqual(launch.image_ref, REF if batch == 1 else IMAGE_ID)
                cmd = DockerRunner().build_docker_run_cmd(launch, job.run_token)
                self.assertEqual("--pull=never" in cmd, batch > 1)
                path = self.cfg.paths.jobs_root / job.job_id / f"run_spec_rank{rank}.json"
                data = json.loads(launch.staged_files[str(path)])
                self.assertEqual(data, json.loads(path.read_text("utf-8")))
                self.assertEqual((data["node_rank"], data["world_size"]), (rank, nodes))
                self.assertEqual(data["training"]["micro_batch_size"], batch)
                self.assertEqual(data["training"]["gradient_accumulation_steps"], accum)
                self.assertEqual(data.get("train_cache_item_count"), spec.train_cache_item_count)
                self.assertNotIn("effective_batch_size", data["training"])
            if batch == 1:
                self.docker.inspect_training_image.assert_not_called()

    async def test_recheck_after_preflight_blocks_changed_tag(self):
        self.docker.inspect_training_image.side_effect = [IMAGE, IMAGE.model_copy(update={"image_digest": IMAGE_ID})]
        with self.assertLogs("train_agent.orchestrator", "ERROR"):
            job = await self.orch.submit_train_job(make_spec())
            await self.orch._tasks[job.job_id]
        self.assertEqual(job.status, "failed")
        self.assertIn("digest mismatch", job.error_detail)
        self.docker.start.assert_not_called()

    async def test_recheck_after_preflight_blocks_lost_h3_batch_support(self):
        self.docker.inspect_training_image.side_effect = [MULTI, IMAGE]
        with self.assertLogs("train_agent.orchestrator", "ERROR"):
            job = await self.orch.submit_train_job(make_spec(batch=8))
            await self.orch._tasks[job.job_id]
        self.assertEqual(job.status, "failed")
        self.assertIn("micro_batch_size=8", job.error_detail)
        self.docker.start.assert_not_called()

    async def test_resume_validates_before_cleanup_and_reuses_original_batch(self):
        for batch, image in ((2, IMAGE), (4, MULTI), (8, MULTI)):
            with self.subTest(batch=batch):
                await self._check_resume(batch, image)

    async def _check_resume(self, batch, image):
        spec = make_spec(name=f"resume_{batch}", batch=batch)
        self.docker.inspect_training_image.return_value = image
        job = await self.orch.submit_train_job(spec)
        await self.orch._tasks[job.job_id]
        job.status = "failed"
        out = self.cfg.paths.jobs_root / job.job_id
        snapshot = out / "resume_states" / "step_000010"
        snapshot.mkdir(parents=True)
        (snapshot / "random_states_0.pkl").touch()
        (snapshot.parent / "latest.json").write_text(json.dumps(
            {"step": 10, "state_dir": snapshot.name, "complete_ranks": [0]}
        ))
        metrics = out / "metrics.jsonl"
        metrics.write_text('{"step":11}\n')
        plan = {"world_size": 1, "micro_batch_size": batch, "gradient_accumulation_steps": 4}
        meta = snapshot / "trainer_meta.json"
        for change in (None, {"world_size": 2}, {"micro_batch_size": 1}, {"gradient_accumulation_steps": 3}):
            meta.write_text(json.dumps({"step": 10, **({"batch_plan": {**plan, **change}} if change else {})}))
            with self.assertRaisesRegex(ValueError, "batch plan mismatch"):
                await self.orch.resume_train_job(job.job_id, ResumeJobRequest())
        meta.write_text(json.dumps({"step": 10, "batch_plan": plan}))
        self.docker.inspect_training_image.return_value = IMAGE if batch > 2 else None
        for mode in ("exact_state", "weights_only"):
            with self.assertRaisesRegex(BackendValidationError, f"micro_batch_size={batch}"):
                await self.orch.resume_train_job(job.job_id, ResumeJobRequest(resume_mode=mode))
        self.assertIs(self.orch._jobs[job.job_id], job)
        self.assertIn("11", metrics.read_text())
        self.docker.inspect_training_image.return_value = image
        resumed = await self.orch.resume_train_job(job.job_id, ResumeJobRequest())
        await self.orch._tasks[job.job_id]
        self.assertEqual(resumed.status, "succeeded", resumed.error_detail)
        self.assertEqual(resumed.spec["training"], job.spec["training"])
        self.assertEqual(resumed.spec["resume_from_step"], 10)
        self.assertNotIn("11", metrics.read_text())
