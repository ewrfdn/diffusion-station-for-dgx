"""Transport-level tests: real Server, SQLite and both Agent apps, simulated Docker and rsync."""
import asyncio
import json
import shutil
import struct
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from PIL import Image

from server.tests.test_evaluations import API, EvaluationFixture, sha

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "train-agent" / "src"))

from train_agent import __version__ as agent_version
from train_agent.config import AgentConfig, AuthConfig, NetworkConfig, PathsConfig
from train_agent.generation_inputs import inputs_dir, run_dir, state_dir, write_json
from train_agent.master.api import create_master_app
from train_agent.models import (
    ContainerStatus,
    EvalJobSpec,
    SyncStatus,
    TrainingImageInfo,
    TrainJobSpec,
    WorkerHeartbeat,
)
from train_agent.worker.api import create_worker_app


class TestParallelGeneration(EvaluationFixture):
    def setUp(self):
        super().setUp()
        self.cache(self.sid)
        self.cache_id = self.complete_cache()["feature_cache_id"]
        (self.model / ".verified").write_text("rev")
        train_cache = self.root / "cache" / "fc_old"
        train_cache.mkdir(parents=True, exist_ok=True)
        (train_cache / ".verified").write_text("train")
        auth = AuthConfig(server_token="test", cluster_secret="test")
        self.master = AgentConfig(
            node_id="spark-0", role="master", auth=auth,
            paths=PathsConfig(model_root=self.model.parent, work_root=self.root, state_dir=self.root / "state",
                              lora_assets_root=self.settings.lora_assets_root),
        )
        self.worker = AgentConfig(
            node_id="spark-1", role="worker", auth=auth, network=NetworkConfig(master_url="http://master"),
            paths=PathsConfig(work_root=self.root.parent / "worker", state_dir=self.root.parent / "worker-state"),
        )

    def test_dual_evaluation(self):
        self._dual_evaluation()

    def _image_cache(self, *, single=False):
        from server.tests.test_shared_images import png
        from server.tests.test_validation_archive import API as SETS
        from server.tests.test_validation_archive import case, package

        self.agent.get_cluster_status.return_value = {
            "supports_image_validation": True, "supports_training_image_validation": True,
        }
        a, b = "images/a.png", "images/b.png"
        data = package([("1.json", case("edit", [a])), ("2.json", case("reference", [b, a])),
                        *([("3.json", case("reference", [a], seed="9223372036854775807"))] if single else []),
                        (a, png("red")), (b, png("blue"))])
        saved = self.client.post(SETS + "/import", files={"file": ("image.zip", data)})
        self.assertEqual(saved.status_code, 201, saved.text)
        sid = saved.json()["id"]
        response = self.client.post("/api/training/caches/val", json={
            "val_prompt_set_id": sid, "model_id": "m", "width": 256, "height": 256,
        })
        self.assertEqual(response.status_code, 202, response.text)
        return sid, self.complete_cache()["feature_cache_id"]

    def test_dual_image_inputs_with_ordered_references(self):
        from server.tests.test_shared_images import png

        sid, cache_id = self._image_cache()
        results = self._dual_evaluation(val_prompt_set_id=sid, val_cache_id=cache_id)
        self.assertEqual(results["samples"][1]["image_sha256s"], [sha(png("blue")), sha(png("red"))])

    def test_dual_evaluation_with_fixed_seed(self):
        result = self._dual_evaluation(
            val_cache_id=self.cache_id, seed_mode="fixed", seed="9007199254740993", inference_steps=9,
        )
        self.assertEqual([row["seed_text"] for row in result["samples"]], ["9007199254740993"] * 2)

    def test_dual_checkpoint_evaluation(self):
        self._dual_checkpoint(batch=False)

    def test_dual_checkpoint_batch(self):
        self._dual_checkpoint(batch=True)

    def _dual_checkpoint(self, *, batch):
        # Native PEFT weights contain A/B pairs and no published down/up/alpha tensors.
        source = self.master.paths.jobs_root / "train_old/checkpoints/step_000037.safetensors"
        source.parent.mkdir(parents=True)
        header = {
            "__metadata__": {"lora_rank": "8", "lora_alpha": "4.0", "model_profile_id": "minimax_h3_image"},
            "blocks.0.attn.qkv_proj.lora_A.default.weight": {
                "dtype": "F32", "shape": [8, 4], "data_offsets": [0, 128],
            },
            "blocks.0.attn.qkv_proj.lora_B.default.weight": {
                "dtype": "F32", "shape": [4, 8], "data_offsets": [128, 256],
            },
        }
        encoded = json.dumps(header).encode()
        raw = struct.pack("<Q", len(encoded)) + encoded + struct.pack("<64f", *range(64))
        source.write_bytes(raw)
        before = source.stat()
        weights = set(self.root.parent.rglob("*.safetensors"))
        with self.db:
            self.db.execute("""UPDATE train_jobs SET spec_json=json_set(spec_json,'$.lora.rank',8,'$.lora.alpha',4.0)
                               WHERE id='train_old'""")
        checkpoint = self.repo.lora_checkpoints.upsert("train_old", {
            "step": 37, "file_path": str(source), "file_size_bytes": len(raw), "sha256": sha(raw),
        })
        self.agent.get_cluster_status.return_value = {
            "supports_batch_evaluation": True, "supports_checkpoint_evaluation": True,
        }
        self.agent.submit_eval_job.side_effect = lambda spec: {**self.accept(spec), "round_id": spec["round_id"]}
        self.body.pop("lora_asset_id")
        extra = {"type": "batch", "group_type": "DPO", "images_per_prompt": 2, "seed_mode": "random"} if batch else {}
        run = self.post_runs(
            checkpoint_id=checkpoint["id"], val_cache_id=self.cache_id, weights=[0.75],
            width=256, height=256, node_mode="dual", **extra,
        )[0]
        submitted = self.agent.submit_eval_job.call_args.args[0]
        self.assertEqual(submitted["checkpoint"], {"job_id": "train_old", "step": 37, "rank": 8, "alpha": 4.0})
        self.assertEqual(submitted["lora_sha256"], sha(raw))
        self.assertNotIn("lora_asset_id", submitted)
        self.assertNotIn("lora_filename", submitted)
        self.assertIsNone(run["lora_asset_id"])
        self.assertEqual(run["asset_snapshot"]["source_checkpoint_id"], checkpoint["id"])
        spec = EvalJobSpec.model_validate(submitted)
        asyncio.run(self._exercise(spec, native_weights=raw))
        finished = self.client.get(f"{API}/{run['id']}").json()["run"]
        self.assertEqual((finished["status"], finished["generated"]), ("succeeded", 4 if batch else 2))
        self.assertEqual(source.read_bytes(), raw)
        self.assertEqual((source.stat().st_ino, source.stat().st_mtime_ns), (before.st_ino, before.st_mtime_ns))
        self.assertEqual(set(self.root.parent.rglob("*.safetensors")), weights)
        self.assertEqual(self.repo.lora_checkpoints.get(checkpoint["id"])["published_once"], 0)
        self.assertFalse((source.parent.parent / ".published-checkpoints/37.lock").exists())
        self.assertEqual(self.db.execute("SELECT count(*) FROM lora_assets").fetchone()[0], 1)

    def _dual_evaluation(self, **kwargs):
        self.agent.submit_eval_job.side_effect = lambda spec: {
            "status": "queued", "seq": 0, "round_id": spec["round_id"], "run_token": f"{spec['job_id']}:r0",
        }
        run = self.post_runs(weights=[0.75], width=256, height=256, node_mode="dual", **kwargs)[0]
        spec = EvalJobSpec.model_validate(self.agent.submit_eval_job.call_args.args[0])
        asyncio.run(self._exercise(spec))
        item = self.client.get(f"{API}/{run['id']}").json()
        self.assertEqual(item["run"]["status"], "succeeded")
        self.assertEqual([row["generated_image_id"] for row in item["samples"]],
                         [row.generated_image_id for row in spec.images])
        return item

    def test_dual_batch_and_sparse_retry(self):
        self.agent.get_cluster_status.return_value = {"supports_batch_evaluation": True}
        self.agent.submit_eval_job.side_effect = lambda spec: {
            "status": "queued", "seq": 0, "round_id": spec["round_id"],
            "run_token": f"{spec['job_id']}:r{spec.get('retry_count', 0)}",
        }
        run = self.post_runs(type="batch", group_type="DPO", images_per_prompt=4, seed_mode="random",
                             val_cache_id=self.cache_id, weights=[0.75], width=256, height=256, node_mode="dual")[0]
        first = EvalJobSpec.model_validate(self.agent.submit_eval_job.call_args.args[0])
        self.assertEqual((first.type, first.images_per_prompt, len(first.prompts), len(first.images)), ("batch", 4, 2, 8))
        self.assertEqual({item.params["source"]["group_id"] for item in first.images}, {run["group_id"]})
        for slot, item in enumerate(first.images):
            source = item.params["source"]
            self.assertEqual(item.prompt_index, slot)
            self.assertEqual((source["prompt_index"], source["ordinal"]), divmod(slot, 4))
            self.assertEqual(item.params["cache_seed"], str(first.prompts[slot // 4].seed))

        asyncio.run(self._exercise(first, failed=(5, 7)))
        url = f"{API}/{run['id']}"
        partial = self.client.get(url).json()["run"]
        self.assertEqual((partial["status"], partial["generated"], partial["total"]), ("partial", 6, 8))
        self.assertEqual(partial["attempt_generated"], 6)
        self.client.post(url + "/retry").raise_for_status()
        queued = self.client.get(API).json()["items"][0]
        self.assertEqual((queued["generated"], queued["attempt_generated"]), (6, 0))
        self.assertIsNone(queued["started_at"])
        retry = EvalJobSpec.model_validate(self.agent.submit_eval_job.call_args.args[0])
        self.assertEqual(retry.retry_indices, [5, 7])
        self.assertEqual(retry.prompts, first.prompts)
        self.assertNotEqual(retry.round_id, first.round_id)
        self.assertEqual(retry.images, [first.images[i].model_copy(update={"retry_count": 1}) for i in (5, 7)])
        asyncio.run(self._exercise(retry))

        detail = self.client.get(url).json()
        finished = detail["run"]
        self.assertEqual((finished["status"], finished["generated"], finished["total"]), ("succeeded", 8, 8))
        self.assertEqual(finished["attempt_generated"], 2)
        self.assertEqual(self.client.get(API).json()["items"][0]["attempt_generated"], 2)
        self.assertEqual(finished["group_id"], run["group_id"])
        self.assertFalse(detail["samples"])
        self.assertEqual(self.db.execute("SELECT count(*) FROM lora_eval_samples WHERE run_id=?", (run["id"],)).fetchone()[0], 0)
        candidates = self.db.execute("""SELECT g.id,g.retry_count FROM preference_candidates c
            JOIN generated_images g ON g.id=c.generated_image_id WHERE c.group_id=? AND g.file_state='available'""",
                                     (run["group_id"],))
        self.assertEqual(dict(candidates), {i.generated_image_id: int(i.prompt_index in (5, 7)) for i in first.images})

    def test_dual_training(self):
        self._dual_training({"eval_every_steps": 37})

    def test_dual_training_with_two_images_per_node(self):
        self._dual_packed_training(2, [1, 2])

    def test_dual_training_with_four_images_per_node(self):
        self._dual_packed_training(4, [1, 2, 4, 8])

    def test_dual_training_with_eight_images_per_node(self):
        self._dual_packed_training(8, [1, 2, 4, 8])

    def _dual_packed_training(self, batch, supported):
        digest = "sha256:" + "a" * 64
        self.repo.trainer_images.create({
            "backend_id": "diffsynth_studio", "image_ref": "test:batch",
            "image_digest": digest, "is_default": True,
        })
        self.repo.feature_caches.update_status("fc_old", status="ready", item_count=9210)
        self.agent.get_batch_sizes.return_value = {"micro_batch_sizes": supported, "image_digest": digest}
        self._dual_training({"eval_every_steps": 37, "micro_batch_size": batch, "gradient_accumulation_steps": 2})

    def test_training_images_split_between_nodes(self):
        self._image_training(parallel=True)

    def test_training_images_on_master_with_empty_worker_shard(self):
        self._image_training(parallel=False)

    def _image_training(self, *, parallel):
        from server.tests.test_shared_images import png

        _, self.cache_id = self._image_cache(single=True)
        spec = self._dual_training({"eval_every_steps": 37}, parallel=parallel)
        samples = sorted(self.repo.lora_samples.list(spec.job_id), key=lambda s: s["prompt_index"])
        red, blue = png("red"), png("blue")
        self.assertEqual([s["mode"] for s in samples], ["edit", "reference", "reference"])
        self.assertEqual([s["image_sha256s"] for s in samples], [[sha(red)], [sha(blue), sha(red)], [sha(red)]])
        self.assertEqual(samples[2]["seed_text"], "9223372036854775807")
        for index, content in enumerate([blue, red]):
            path = f"/api/images/{samples[1]['generated_image_id']}/inputs/{index}?type=generated"
            self.assertEqual(self.client.get(path).content, content)

    def _dual_training(self, training, *, parallel=True):
        (self.model / "manifest.json").write_text('{"revision_sha256":"rev","files":[]}')
        response = self.client.post("/api/training/jobs", json={
            "display_name": "dual validation", "train_cache_id": "fc_old", "val_cache_id": self.cache_id,
            "target_nodes": ["spark-0", "spark-1"], "training": training,
            "validation": {"enabled": True, "parallel_generation": parallel, "width": 256, "height": 256},
        })
        self.assertEqual(response.status_code, 202, response.text)
        spec = TrainJobSpec.model_validate(self.agent.submit_train_job.call_args.args[0])
        self.assertEqual(spec.training.micro_batch_size, training.get("micro_batch_size", 1))
        self.assertEqual(spec.training.gradient_accumulation_steps, training.get("gradient_accumulation_steps", 8))
        asyncio.run(self._exercise(spec))
        self.assertEqual(len(self.repo.lora_samples.list(spec.job_id)), 3 if spec.validation.image_conditioning else 2)
        self.assertEqual(self.repo.train_jobs.get(spec.job_id)["status"], "succeeded")
        return spec

    async def _exercise(self, spec, failed=(), *, native_weights=None):
        training = isinstance(spec, TrainJobSpec)
        visual = training and spec.validation.image_conditioning is not None
        docker, remote, rsync = MagicMock(), MagicMock(), MagicMock()
        master = create_master_app(self.master, docker=docker, enable_watchdog=False)
        worker = create_worker_app(self.worker, docker=remote, rsync=rsync, enable_heartbeat_loop=False)
        token = f"{spec.job_id}:r{spec.retry_count}"
        expected_status = "partial" if failed else "succeeded"
        started = []
        outputs = []

        def sync(req):
            self.assertEqual(req.scope, "generation_input")
            shutil.copytree(inputs_dir(self.master, token), inputs_dir(self.worker, token))
            return SyncStatus(sync_id="test", scope=req.scope, status="succeeded")

        rsync.pull_sync.side_effect = sync

        def docker_start(config, launch, actual_token):
            self.assertEqual(actual_token, token)
            self.assertTrue(any(":/workspace/generation/rounds:rw" in v for v in launch.volumes))
            if training:
                rank = spec.target_nodes.index(config.node_id)
                run_spec = next(v for k, v in launch.staged_files.items() if Path(k).name == f"run_spec_rank{rank}.json")
                run = json.loads(run_spec)
                self.assertEqual((run["node_rank"], run["world_size"]), (rank, 2))
                self.assertEqual(run["training"]["micro_batch_size"], spec.training.micro_batch_size)
                self.assertEqual(run["training"]["gradient_accumulation_steps"], spec.training.gradient_accumulation_steps)
                if visual:
                    self.assertEqual(run["validation"]["image_conditioning"], spec.validation.image_conditioning)
                    for name in ("image_generation.py", "h3_image_generator.py", "training_loop.py"):
                        self.assertTrue(any(v.endswith(f":/opt/h3_runner/{name}:ro") for v in launch.volumes))
                        self.assertTrue(any(Path(f).name == name for f in launch.staged_files))
                if spec.training.micro_batch_size > 2:
                    self.assertEqual(run["train_cache_item_count"], 9210)
                if spec.training.micro_batch_size > 1:
                    self.assertEqual(launch.image_ref, "sha256:" + "b" * 64)
            started.append(config.node_id)
            return config.node_id

        def status(config):
            done = config.node_id in outputs
            return ContainerStatus(container_id=config.node_id, container_name="render", run_token=token,
                                   state="exited" if done else "running",
                                   classification="succeeded" if done else "running", exit_code=0 if done else None)

        for engine, node in ((docker, self.master), (remote, self.worker)):
            if training and spec.training.micro_batch_size > 1:
                engine.inspect_training_image.return_value = TrainingImageInfo(
                    image_id="sha256:" + "b" * 64, image_digest=spec.runtime.trainer_image.expected_digest,
                    h3_micro_batch_sizes="1,2" if spec.training.micro_batch_size == 2 else "1,2,4,8",
                )
            engine.start.side_effect = lambda launch, actual_token, node=node: docker_start(node, launch, actual_token)
            engine.inspect_status.side_effect = lambda cid, node=node: status(node)
            engine.stop.side_effect = lambda *args, node=node, **kwargs: status(node)
        docker.supports_generation.return_value = True

        class Transport(httpx.AsyncBaseTransport):
            async def handle_async_request(inner, request):
                apps = {"master": master, "worker": worker, "127.0.0.1": self.client.app}
                app = apps[request.url.host]
                return await httpx.ASGITransport(app=app).handle_async_request(request)

        real_client = httpx.AsyncClient
        async with master.router.lifespan_context(master), worker.router.lifespan_context(worker):
            orch = master.state.orchestrator
            orch._run_preflight_and_align_images = AsyncMock()
            version = "0.4.0" if not training and spec.type == "batch" else "0.3.0"
            if visual or not training and spec.prompts[0].mode:
                version = agent_version
            orch.record_worker_heartbeat(WorkerHeartbeat(
                node_id="spark-1", agent_version=agent_version if native_weights is not None else version,
                rdma_ip="127.0.0.1", rdma_ifname="lo",
                worker_api_url="http://worker", inventory={"models": {"m": "rev"}, "caches": ["fc_old"]},
                hardware={"mem_available_gb": 128, "disk_free_gb": 500},
            ))
            with patch("httpx.AsyncClient", side_effect=lambda **kw: real_client(transport=Transport(), **kw)):
                if training:
                    if spec.training.micro_batch_size > 1:
                        # Replay the exact probe sent by the Server through both Agent apps.
                        async with httpx.AsyncClient() as client:
                            result = await client.post(
                                "http://master/api/v1/training/batch-sizes", headers={"Authorization": "Bearer test"},
                                json=self.agent.get_batch_sizes.call_args.args[0],
                            )
                        result.raise_for_status()
                        self.assertEqual(result.json(), {**self.agent.get_batch_sizes.return_value, "reason": None})
                    job = await orch.submit_train_job(spec)
                else:
                    job = await orch.submit_eval_job(spec)
                    self.assertIs(await orch.submit_eval_job(spec), job)
                task = orch._tasks[job.job_id]

                async def wait_for(predicate):
                    async with asyncio.timeout(20):
                        while not predicate():
                            if task.done() and job.status != expected_status:
                                self.fail(f"{job.status} {job.error_detail}")
                            await asyncio.sleep(0.05)

                try:
                    await wait_for(lambda: len(started) == 2)
                    if native_weights is not None:
                        for node, engine in ((self.master, docker), (self.worker, remote)):
                            staged = inputs_dir(node, token) / "asset.safetensors"
                            self.assertEqual(staged.read_bytes(), native_weights)
                            launch = engine.start.call_args.args[0]
                            self.assertTrue(any(v.endswith(":/workspace/asset.safetensors:ro") for v in launch.volumes))
                            payload = next(v for k, v in launch.staged_files.items() if Path(k).name == "run_spec.json")
                            self.assertEqual(json.loads(payload)["checkpoint"], spec.checkpoint.model_dump())
                    master_dir = run_dir(self.master, token)
                    if training:
                        self.assertFalse(any((master_dir / "rounds").iterdir()))
                        write_json(master_dir / "requests" / "step_000037.json",
                                   {"step": 37, "total_steps": 74, "reason": "periodic"})
                        decision = master_dir / "decisions" / "step_000037.json"
                        await wait_for(decision.exists)
                        rid = json.loads(decision.read_text())["round_id"]
                    else:
                        rid = spec.round_id

                    # Deliver the worker's shard first. Retry shards retain their original slots.
                    positions = list(range(3 if visual else 2)) if training else [item.prompt_index for item in spec.images]
                    for config, rank in ((self.worker, 1), (self.master, 0)):
                        directory = run_dir(config, token) / "rounds" / rid
                        plan = json.loads((directory / "plan.json").read_text("utf-8"))
                        expected = positions[rank::2]
                        if visual and not spec.validation.parallel_generation:
                            expected = [] if rank else positions
                        self.assertEqual([s["prompt_index"] for s in plan["images"]], expected)
                        for slot in reversed(plan["images"]):
                            index = slot["prompt_index"]
                            gid = slot["generated_image_id"]
                            prompt_file = directory / "input" / gid / "prompt.pth"
                            self.assertTrue(prompt_file.is_file())
                            payload = json.loads((directory / "input" / gid / "params.json").read_text("utf-8"))
                            if training:
                                self.assertNotIn("cache_seed", payload["params"])
                                if visual:
                                    params = payload["params"]
                                    self.assertEqual(params["mode"], "edit" if not index else "reference")
                                    refs = inputs_dir(config, token) / "cache" / spec.validation.val_cache_id / "inputs"
                                    for digest in params["image_sha256s"]:
                                        self.assertEqual(sha((refs / digest).read_bytes()), digest)
                            else:
                                self.assertEqual(payload["params"], spec.images[positions.index(index)].params)
                                prompt = spec.prompts[index // spec.images_per_prompt]
                                self.assertEqual(prompt_file.read_bytes(), prompt.encoding_key.encode())
                                if prompt.mode:
                                    refs = inputs_dir(config, token) / "cache" / spec.val_cache_id / "inputs"
                                    self.assertEqual(payload["params"]["image_sha256s"], prompt.image_sha256s)
                                    for digest in prompt.image_sha256s:
                                        self.assertEqual(sha((refs / digest).read_bytes()), digest)
                            png = directory / "output" / gid / "image.png"
                            if index in failed:
                                result = {"status": "failed", "error_detail": "simulated renderer failure"}
                            else:
                                Image.new("RGB", (256, 256), (0, rank, index)).save(png)
                                result = {"status": "succeeded", "file_sha256": sha(png.read_bytes()),
                                          "file_size_bytes": png.stat().st_size, "width": 256, "height": 256}
                            write_json(png.with_name("result.json"), {**slot, **result, "round_id": rid, "elapsed_ms": 15})
                            final = self.root / "generated" / gid / "image.png"
                            # Only the durable receipt implies both file publication and SQLite commit.
                            await wait_for((state_dir(self.master, token) / rid / f"{gid}.json").is_file)
                            if index in failed:
                                self.assertFalse(final.exists())
                            else:
                                self.assertEqual(final.read_bytes(), png.read_bytes())
                            self.assertTrue(directory.is_dir())
                        if training:
                            self.assertEqual(len(self.repo.lora_samples.list(job.job_id)), 0 if rank else len(positions))
                        write_json(directory / "round.done.json", {"round_id": rid})
                        outputs.append(config.node_id)
                        await wait_for(lambda directory=directory: not directory.exists())

                    await asyncio.wait_for(task, timeout=12)
                    self.assertEqual(job.status, expected_status, job.error_detail)
                    self.assertEqual(started, ["spark-0", "spark-1"])
                    self.assertIsNone(worker.state.runtime.lease)
                    for node in (self.master, self.worker):
                        self.assertFalse(inputs_dir(node, token).exists())
                finally:
                    if not task.done():
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
