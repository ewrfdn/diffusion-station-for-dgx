"""Agent-only checks for Qwen P2 cache reuse, dual-rank launch and protected restarts."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from test_precache_shard import _write_archive
from test_qwen_precache import DIGEST as P2_DIGEST
from test_qwen_precache import FEATURE, PROFILE, feature_request, prompt_request
from test_train_agent import _make_config
from test_val_cache import FakeTorch
from train_agent.docker_runner import DockerRunner
from train_agent.master.api import create_master_app
from train_agent.master.node_executor import RemoteWorkerClient
from train_agent.master.val_cache import plan_embeddings, publish_manifest
from train_agent.models import (
    ResumeJobRequest,
    TrainingAssetsRequest,
    TrainingImageInfo,
    TrainJobSpec,
    WorkerHeartbeat,
)
from train_agent.plugins.backend_base import BackendValidationError
from train_agent.plugins.backends import precache_runner, val_cache
from train_agent.sync import sha256_file
from train_agent.training_assets import inspect_training_assets
from train_agent.worker.api import create_worker_app

REF = "registry:5000/diffsynth:p3"
DIGEST = "sha256:" + "c" * 64
TRAINER = {"id": "img3", "image_ref": REF, "expected_digest": DIGEST}
IMAGE = TrainingImageInfo(
    image_id="sha256:" + "b" * 64, image_digest=DIGEST, model_profiles=PROFILE,
    profile_tasks={PROFILE: "v1:precache_train,precache_val,train_dit", PROFILE + ".encoder_digest": P2_DIGEST},
)


class QwenTrainingFixtures:
    async def asyncSetUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cfg = _make_config(self.root)
        self.docker = MagicMock(spec=DockerRunner)
        self.docker.inspect_training_image.return_value = IMAGE
        app = create_master_app(self.cfg, docker=self.docker, enable_watchdog=False)
        await self.enterAsyncContext(app.router.lifespan_context(app))
        self.client = await self.enterAsyncContext(httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://master",
            headers={"Authorization": "Bearer srv-tok"},
        ))
        self.orch = app.state.orchestrator
        self.orch._emit_event = AsyncMock()
        self.orch._run_preflight_and_align_images = AsyncMock()
        self.orch._monitor_training_until_done = AsyncMock()
        self.orch.local_executor.start_container = AsyncMock(return_value="master")
        self.model = self.orch.registry.get_model(PROFILE)
        self.backend = self.orch.registry.get_backend("diffsynth_studio")
        self.features, self.key = feature_request()
        self.cache = self.cfg.paths.cache_root / self.features.feature_cache_id
        self.job = self.cfg.paths.jobs_root / "train"
        model = self.cfg.paths.model_root / "model"
        model.mkdir(parents=True)
        (model / "weights").write_bytes(b"abc")
        (model / ".verified").write_text("rev")
        (model / "manifest.json").write_text(json.dumps({
            "model_profile_id": PROFILE, "revision_sha256": "rev",
            "files": [{"rel_path": "weights", "size": 3, "sha256": sha256_file(model / "weights")}],
        }))
        # A P2 cache made on one Spark is also usable by two independent training ranks.
        rows = self.cache / "shard_0" / "0"
        rows.mkdir(parents=True)
        for dest in (rows / "0.pth", rows / "1.pth", self.cache / "empty_prompt_embed.pt"):
            source = self.root / "tmp"
            _write_archive(source)
            precache_runner.publish(source, dest, self.key)
        (self.cache / ".verified").write_text(self.key)
        (self.cache / ".precache.json").write_text(json.dumps({
            "cache_key": self.key, "model_profile_id": PROFILE, "feature_version": FEATURE,
            "nodes": ["spark-0"], "csv_sha256": ["1" * 64], "image": P2_DIGEST,
        }))
        self.orch.record_worker_heartbeat(WorkerHeartbeat(
            node_id="spark-1", rdma_ip="127.0.0.1", rdma_ifname="lo", worker_api_url="http://worker",
            hardware={}, inventory={"models": {"model": "rev"}, "caches": [self.cache.name]},
        ))

    def spec(self, **overrides):
        args = {
            "job_id": "train", "backend_id": "diffsynth_studio", "model_profile_id": PROFILE,
            "model_revision_sha256": "rev", "cache_schema_version": "v1", "train_cache_key": self.key,
            "train_cache_id": self.cache.name, "dataset_id": "ds", "dataset_manifest_sha256": "ds_rev",
            "feature_version": FEATURE, "train_cache_item_count": 2, "resolution_profile": self.features.resolution_profile,
            "target_nodes": ["spark-0"], "model_weights": {"model_id": "model"},
            "runtime": {"trainer_image": TRAINER, "callback_url": "http://unused"},
            "lora": {"rank": 8, "alpha": 12, "target_modules": ["attn.to_q"]},
        }
        return TrainJobSpec(**{**args, **overrides})

    def prompts(self):
        spec, key = prompt_request()
        root = self.cfg.paths.val_cache_root
        directory = root / spec.feature_cache_id
        _, missing = plan_embeddings(root, spec)

        def encode(inputs):
            return [dict(p, prompt_embeds=p["text"], prompt_embeds_mask=None, edit_image_pad_mask=[False])
                    for p in inputs["prompts"]]

        with patch.dict(sys.modules, {"torch": FakeTorch, "val_precache": SimpleNamespace(
                _encode_prompts_with_diffsynth=encode)}):
            val_cache.encode_missing({
                **spec.model_dump(), "prompts": [p.model_dump() for p in missing], "val_cache_dir": str(directory),
            })
        publish_manifest(directory, spec, key, plan_embeddings(root, spec)[0])
        return spec

    async def complete(self, state):
        await self.orch._tasks[state.job_id]
        self.assertEqual(state.status, "succeeded", state.error_detail)
        return json.loads((self.job / "run_spec_rank0.json").read_text(encoding="utf-8"))


class QwenTraining(QwenTrainingFixtures, unittest.IsolatedAsyncioTestCase):
    async def test_b1_capability_and_legacy_encoder_digest(self):
        query = {
            "backend_id": self.backend.id, "model_profile_id": PROFILE, "target_nodes": ["spark-0"],
            "image_ref": REF, "expected_digest": DIGEST,
        }
        sizes = "/api/v1/training/batch-sizes"
        self.assertEqual((await self.client.post(sizes, json=query)).json(), {
            "reason": None, "micro_batch_sizes": [1], "image_digest": DIGEST, "encoder_image_digest": P2_DIGEST,
        })
        probe = await self.client.post("/api/v1/images/check-precache", json={**query, "task": "precache_val"})
        self.assertEqual(probe.json()["encoder_image_digest"], P2_DIGEST)
        old = IMAGE.model_copy(update={"profile_tasks": {PROFILE: "v1:precache_train,precache_val"}})
        with (
            patch.object(RemoteWorkerClient, "inspect_training_image", return_value=old),
            self.assertRaisesRegex(BackendValidationError, "spark-1"),
        ):
            await self.orch.submit_train_job(self.spec(target_nodes=["spark-0", "spark-1"]))
        prompts = self.prompts().model_copy(update={"reuse_only": True})
        prompts.trainer_image = self.spec().runtime.trainer_image
        state = await self.orch.submit_precache_job(prompts)
        await self.orch._tasks[state.job_id]
        self.assertEqual(state.status, "succeeded", state.error_detail)
        self.orch._run_preflight_and_align_images.assert_not_awaited()
        for labels in ({PROFILE: "v1:precache_train,precache_val"}, {},
                       {PROFILE: "v1:train_dit", PROFILE + ".encoder_digest": "sha256:" + "d" * 64},
                       {PROFILE: "v1:train_dit", PROFILE + ".encoder_digest": "unverified"}):
            self.docker.inspect_training_image.return_value = IMAGE.model_copy(update={"profile_tasks": labels})
            self.assertTrue((await self.client.post(sizes, json=query)).json()["reason"])
            with self.assertRaisesRegex(BackendValidationError, "unavailable"):
                await self.orch.submit_train_job(self.spec())
        self.orch.local_executor.start_container.assert_not_awaited()

    async def test_qwen_defaults_and_rejected_overrides(self):
        job = self.spec(lora={"rank": 16}).with_profile_defaults(self.model)
        self.backend.validate_train(job, self.model, IMAGE)
        self.assertIn("model_default", self.backend.options_schema()["properties"]["timestep_weighting"]["enum"])
        self.assertEqual(job.lora.target_modules, self.model.lora.target_modules)
        self.assertEqual((job.lora.rank, job.lora.alpha, job.lora.extra_exclude), (16, 32, []))
        self.assertEqual((job.training.timestep_weighting, job.training.learning_rate), ("model_default", 1e-4))
        self.assertEqual((job.validation.width, job.validation.height, job.validation.steps), (1024, 1024, 40))
        for update in (
            {"training": {"micro_batch_size": 2}}, {"training": {"timestep_weighting": "pdd_balanced"}},
            {"lora": {"target_modules": []}}, {"lora": {"target_modules": ["attn.qkv_proj"]}},
            {"lora": {"extra_exclude": ["adaln_proj"]}}, {"lora": {"layer_range": [0, 3]}},
            {"model_weights": {"model_id": "model", "precision": "fp8"}},
            {"model_weights": {"model_id": "model", "training_adapter": "h3"}},
            {"validation": {"val_cache_id": "vc2_test", "cfg_scale": 2}},
            {"validation": {"val_cache_id": "vc2_test", "parallel_generation": True}},
            {"target_nodes": ["spark-0", "spark-1"], "train_cache_item_count": 1},
            {"dataset_manifest_sha256": "another"}, {"feature_version": None}, {"train_cache_key": "wrong"},
        ):
            with self.subTest(update=update), self.assertRaises(BackendValidationError):
                self.backend.validate_train(self.spec(**update).with_profile_defaults(self.model), self.model, IMAGE)

    async def test_dual_rank_repair_then_launch_with_master_only_p2_validation(self):
        prompts = self.prompts()
        job = self.spec(target_nodes=["spark-0", "spark-1"], validation={"val_cache_id": prompts.feature_cache_id})
        report = inspect_training_assets(self.cfg.paths, TrainingAssetsRequest.from_job(job))
        bad = report.model_copy(update={"cache_fingerprint": "old"})
        with (
            patch.object(RemoteWorkerClient, "inspect_training_image", return_value=IMAGE),
            patch.object(RemoteWorkerClient, "inspect_training_assets", side_effect=[bad, report]) as check,
            patch.object(RemoteWorkerClient, "sync_pull", return_value=SimpleNamespace(status="succeeded")) as sync,
            patch.object(RemoteWorkerClient, "start_container", return_value="worker") as start,
        ):
            run = await self.complete(await self.orch.submit_train_job(job))
        self.assertEqual(check.await_count, 2)
        self.assertEqual(sync.await_args.args[0].scope, "cache_shard")
        self.assertEqual((run["feature_version"], run["world_size"], run["train_cache_item_count"]), (FEATURE, 2, 2))
        self.assertEqual(run["validation"]["steps"], 40)
        self.assertEqual(self.orch._run_preflight_and_align_images.await_args.kwargs["min_mem_gb"], 64)
        master = self.orch.local_executor.start_container.await_args.args[0].docker_spec
        worker = start.await_args.args[0].docker_spec
        self.assertEqual((master.image_ref, worker.image_ref), (IMAGE.image_id, IMAGE.image_id))
        self.assertIn("/workspace/output/val_cache.py", master.command)
        self.assertTrue(any("/workspace/val-cache:ro" in v for v in master.volumes))
        self.assertFalse(any("val-cache" in v for v in worker.volumes))
        rank1 = json.loads((self.job / "run_spec_rank1.json").read_text(encoding="utf-8"))
        self.assertEqual(rank1["node_rank"], 1)
        self.assertEqual(run["lora"], rank1["lora"])

    async def test_worker_endpoint_rejects_corruption_and_stale_marker(self):
        cfg = _make_config(self.root, "worker")
        worker = create_worker_app(cfg, docker=self.docker, enable_heartbeat_loop=False)
        query = TrainingAssetsRequest.from_job(self.spec()).model_dump()
        path = "/worker/v1/training/inspect-assets"
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=worker), base_url="http://worker") as client:
            self.assertEqual((await client.post(path, json=query)).status_code, 401)
            client.headers["X-Cluster-Secret"] = "cls-sec"
            self.assertTrue((await client.post(path, json=query)).json()["cache_fingerprint"])
            (self.cache / ".verified").write_text("old")
            self.assertIn("key", (await client.post(path, json=query)).json()["cache_error"])
            (self.cache / ".verified").write_text(self.key)
            (self.cache / "shard_0/0/1.pth").write_bytes(b"bad")
            (self.cfg.paths.model_root / "model/weights").write_bytes(b"xyz")
            failed = (await client.post(path, json=query)).json()
            self.assertIn("corrupt", failed["cache_error"])
            self.assertIn("SHA256", failed["model_error"])

    async def test_p2_condition_requires_trusted_alias_and_master_emits_validation_sample(self):
        prompts = self.prompts()
        job = self.spec(validation={"val_cache_id": prompts.feature_cache_id})
        self.docker.inspect_training_image.return_value = IMAGE.model_copy(update={
            "profile_tasks": {PROFILE: "v1:train_dit"},
        })
        with self.assertRaisesRegex(BackendValidationError, "encoder"):
            await self.orch.submit_train_job(job)
        self.assertFalse(self.orch._jobs)
        self.docker.inspect_training_image.return_value = IMAGE
        # A rank-zero image written using the existing offline sample manifest.
        directory = self.job / "samples" / "step_000002"
        directory.mkdir(parents=True)
        target = directory / "prompt_00.png"
        target.write_bytes(b"image")
        (directory / "manifest.json").write_text(json.dumps({
            "step": 2, "created_at": "time", "images": [{
                "prompt_index": 0, "seed": 42, "steps": 40, "cfg_scale": 1.0,
                "image_path": "/workspace/output/samples/step_000002/prompt_00.png",
            }],
        }))
        del self.orch._monitor_training_until_done
        self.orch.local_executor.container_status = AsyncMock(return_value=SimpleNamespace(
            state="exited", classification="succeeded",
        ))
        await self.complete(await self.orch.submit_train_job(job))
        events = [call.args[2] for call in self.orch._emit_event.await_args_list
                  if len(call.args) > 2 and call.args[1] == "validation_samples"]
        self.assertEqual(len(events), 1)
        image = events[0]["images"][0]
        self.assertEqual((image["steps"], image["image_path"], image["file_sha256"]), (40, str(target), sha256_file(target)))

    async def test_failed_worker_resync_stops_both_ranks_before_launch(self):
        job = self.spec(target_nodes=["spark-0", "spark-1"])
        report = inspect_training_assets(self.cfg.paths, TrainingAssetsRequest.from_job(job))
        stale = report.model_copy(update={"model_error": "stale"})
        with (
            patch.object(RemoteWorkerClient, "inspect_training_image", return_value=IMAGE),
            patch.object(RemoteWorkerClient, "inspect_training_assets", return_value=stale),
            patch.object(RemoteWorkerClient, "sync_pull", return_value=SimpleNamespace(status="succeeded")) as sync,
            patch.object(RemoteWorkerClient, "start_container", return_value="worker") as start,
        ):
            state = await self.orch.submit_train_job(job)
            await self.orch._tasks[state.job_id]
        self.assertEqual(state.status, "failed")
        self.assertIn("still differ", state.error_detail)
        self.assertEqual(sync.await_args.args[0].scope, "model")
        self.orch.local_executor.start_container.assert_not_awaited()
        start.assert_not_awaited()

    def write_checkpoint(self, name, **changes):
        metadata = {
            "model_profile_id": PROFILE, "model_revision_sha256": "rev",
            "format_version": self.model.capabilities.checkpoint_format, "lora_rank": "8", "lora_alpha": "12.0",
        }
        header = json.dumps({
            "__metadata__": {**metadata, **changes},
            "blocks.0.attn.to_q.lora_A.default.weight": {"shape": [8, 4]},
            "blocks.0.attn.to_q.lora_B.default.weight": {"shape": [4, 8]},
        }).encode()
        path = self.root / (name + ".safetensors")
        path.write_bytes(len(header).to_bytes(8, "little") + header + name.encode())
        return str(path), sha256_file(path)

    async def test_explicit_hot_start_replaces_original_parent_on_all_ranks(self):
        a, sha_a = self.write_checkpoint("A")
        b, sha_b = self.write_checkpoint("B")
        wrong, sha_wrong = self.write_checkpoint("wrong", model_profile_id="minimax_h3_image")
        job = self.spec(init_checkpoint_id="A", init_checkpoint_source_path=a, init_checkpoint_sha256=sha_a,
                        target_nodes=["spark-0", "spark-1"])
        report = inspect_training_assets(self.cfg.paths, TrainingAssetsRequest.from_job(job))
        with (
            patch.object(RemoteWorkerClient, "inspect_training_image", return_value=IMAGE),
            patch.object(RemoteWorkerClient, "inspect_training_assets", return_value=report),
            patch.object(RemoteWorkerClient, "sync_pull", return_value=SimpleNamespace(status="succeeded")),
            patch.object(RemoteWorkerClient, "start_container", return_value="worker"),
        ):
            run = await self.complete(await self.orch.submit_train_job(job))
            self.assertEqual(run["init_checkpoint_sha256"], sha_a)
            for path, sha in ((wrong, sha_wrong), (b, sha_a)):
                with self.assertRaises(ValueError):
                    await self.orch.resume_train_job("train", ResumeJobRequest(
                        resume_mode="weights_only", weights_fallback_checkpoint_id="B",
                        weights_fallback_checkpoint_path=path, weights_fallback_checkpoint_sha256=sha,
                    ))
            self.assertEqual(sha256_file(self.job / "init/init_lora.safetensors"), sha_a)
            run = await self.complete(await self.orch.resume_train_job("train", ResumeJobRequest(
                resume_mode="weights_only", weights_fallback_checkpoint_id="B",
                weights_fallback_checkpoint_path=b, weights_fallback_checkpoint_sha256=sha_b,
            )))
        rank1 = json.loads((self.job / "run_spec_rank1.json").read_text(encoding="utf-8"))
        self.assertEqual(sha256_file(self.job / "init/init_lora.safetensors"), sha_b)
        for rank in (run, rank1):
            self.assertEqual(rank["init_checkpoint_sha256"], sha_b)
            self.assertEqual(rank["init_checkpoint_id"], "B")
            self.assertEqual(rank["init_lora_path"], "/workspace/output/init/init_lora.safetensors")
            self.assertEqual(rank["resume_mode"], "weights_only")

    async def test_hot_start_cannot_silently_restart_without_selected_weights(self):
        await self.complete(await self.orch.submit_train_job(self.spec()))
        with self.assertRaisesRegex(ValueError, "checkpoint ID"):
            await self.orch.resume_train_job("train", ResumeJobRequest(resume_mode="weights_only"))
        path, sha = self.write_checkpoint("B")
        req = ResumeJobRequest(resume_mode="weights_only", weights_fallback_checkpoint_id="B",
                               weights_fallback_checkpoint_path=path, weights_fallback_checkpoint_sha256=sha)
        locks = self.job / ".published-checkpoints"
        locks.mkdir()
        marker = locks / "1.lock"
        marker.touch()
        with self.assertRaisesRegex(RuntimeError, "published"):
            await self.orch.resume_train_job("train", req)
        marker.unlink()
        run = await self.complete(await self.orch.resume_train_job("train", req))
        self.assertEqual(run["init_checkpoint_id"], "B")
        self.assertEqual(sha256_file(self.job / "init/init_lora.safetensors"), sha)

    async def test_exact_resume_verifies_all_hashes_and_preserves_tail_on_failure(self):
        spec = self.spec().with_profile_defaults(self.model)
        run = await self.complete(await self.orch.submit_train_job(spec))
        folder = self.job / "resume_states/step_000001"
        folder.mkdir(parents=True)
        metrics = self.job / "metrics.jsonl"
        metrics.write_text('{"step":1}\n{"step":2}\n')
        for filename in ("lora_model_0.safetensors", "optimizer.bin", "custom_checkpoint_0.pkl", "random_states_0.pkl"):
            (folder / filename).write_bytes(b"state")
        meta = {
            "step": 1, "epoch_index": 0, "micro_batch_in_epoch": 2,
            "model_identity": spec.model_identity(self.model), "training_config": run["training"],
            "batch_plan": {"world_size": 1, "micro_batch_size": 1, "gradient_accumulation_steps": 8,
                           "actual_accumulation_steps": 2, "steps_per_epoch": 1,
                           "samples": 2, "epochs": 2, "seed": 42},
        }
        (folder / "trainer_meta.json").write_text(json.dumps(meta))
        latest = {
            "step": 1, "state_dir": folder.name, "complete_ranks": [0],
            "files": [{"rel_path": f.name, "size": f.stat().st_size, "sha256": sha256_file(f)} for f in folder.iterdir()],
        }
        (folder.parent / "latest.json").write_text(json.dumps(latest))
        req = ResumeJobRequest(expected_resume_step=1)
        for update, detail in (({"training_config": {}}, "configuration"), ({"micro_batch_in_epoch": 1}, "cursor")):
            (folder / "trainer_meta.json").write_text(json.dumps({**meta, **update}))
            with self.assertRaisesRegex(ValueError, detail):
                await self.orch.resume_train_job("train", req)
        (folder / "trainer_meta.json").write_text(json.dumps(meta))
        (folder / "optimizer.bin").write_bytes(b"bogus")
        with self.assertRaisesRegex(ValueError, "checksum"):
            await self.orch.resume_train_job("train", req)
        self.assertIn('"step":2', metrics.read_text())
        (folder / "optimizer.bin").write_bytes(b"state")
        run = await self.complete(await self.orch.resume_train_job("train", req))
        self.assertEqual(run["resume_from_step"], 1)
        self.assertEqual(run["resume_state_dir"], "/workspace/output/resume_states/step_000001")
        self.assertNotIn('"step":2', metrics.read_text())
