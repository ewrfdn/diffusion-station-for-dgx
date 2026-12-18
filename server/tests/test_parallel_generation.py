"""Transport-level tests: real Server, SQLite and both Agent apps, simulated Docker and rsync."""
import asyncio
import json
import shutil
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from PIL import Image

from server.tests.test_evaluations import API, EvaluationFixture, sha

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "train-agent" / "src"))

from train_agent.config import AgentConfig, AuthConfig, NetworkConfig, PathsConfig
from train_agent.generation_inputs import inputs_dir, run_dir, state_dir, write_json
from train_agent.master.api import create_master_app
from train_agent.models import (
    ContainerStatus,
    EvalJobSpec,
    SyncStatus,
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
        (train_cache / ".verified").write_text("test")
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
        self.agent.submit_eval_job.side_effect = lambda spec: {
            "status": "queued", "seq": 0, "round_id": spec["round_id"], "run_token": f"{spec['job_id']}:r0",
        }
        run = self.post_runs(weights=[0.75], width=256, height=256, node_mode="dual")[0]
        spec = EvalJobSpec.model_validate(self.agent.submit_eval_job.call_args.args[0])
        asyncio.run(self._exercise(spec))
        item = self.client.get(f"{API}/{run['id']}").json()
        self.assertEqual(item["run"]["status"], "succeeded")
        self.assertEqual([row["generated_image_id"] for row in item["samples"]],
                         [row.generated_image_id for row in spec.images])

    def test_dual_training(self):
        (self.model / "manifest.json").write_text('{"revision_sha256":"rev"}')
        response = self.client.post("/api/training/jobs", json={
            "display_name": "dual validation", "train_cache_id": "fc_old", "val_cache_id": self.cache_id,
            "target_nodes": ["spark-0", "spark-1"], "training": {"eval_every_steps": 37},
            "validation": {"enabled": True, "parallel_generation": True, "width": 256, "height": 256},
        })
        response.raise_for_status()
        spec = TrainJobSpec.model_validate(self.agent.submit_train_job.call_args.args[0])
        asyncio.run(self._exercise(spec))
        self.assertEqual(len(self.repo.list_samples(spec.job_id)), 2)
        self.assertEqual(self.repo.get_train_job(spec.job_id)["status"], "succeeded")

    async def _exercise(self, spec):
        training = isinstance(spec, TrainJobSpec)
        docker, remote, rsync = MagicMock(), MagicMock(), MagicMock()
        master = create_master_app(self.master, docker=docker, enable_watchdog=False)
        worker = create_worker_app(self.worker, docker=remote, rsync=rsync, enable_heartbeat_loop=False)
        token = f"{spec.job_id}:r0"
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
            started.append(config.node_id)
            return config.node_id

        def status(config):
            done = config.node_id in outputs
            return ContainerStatus(container_id=config.node_id, container_name="render", run_token=token,
                                   state="exited" if done else "running",
                                   classification="succeeded" if done else "running", exit_code=0 if done else None)

        for engine, node in ((docker, self.master), (remote, self.worker)):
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
            orch.record_worker_heartbeat(WorkerHeartbeat(
                node_id="spark-1", agent_version="0.2.0", rdma_ip="127.0.0.1", rdma_ifname="lo",
                worker_api_url="http://worker", inventory={"models": {"m": "rev"}, "caches": ["fc_old"]},
                hardware={"mem_available_gb": 128, "disk_free_gb": 500},
            ))
            with patch("httpx.AsyncClient", side_effect=lambda **kw: real_client(transport=Transport(), **kw)):
                if training:
                    job = await orch.submit_train_job(spec)
                else:
                    job = await orch.submit_eval_job(spec)
                    self.assertIs(await orch.submit_eval_job(spec), job)
                task = orch._tasks[job.job_id]

                async def wait_for(predicate):
                    async with asyncio.timeout(20):
                        while not predicate():
                            if task.done() and job.status != "succeeded":
                                self.fail(f"{job.status} {job.error_detail}")
                            await asyncio.sleep(0.05)

                try:
                    await wait_for(lambda: len(started) == 2)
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

                    # Deliver the second prompt first, while the other node is still busy.
                    for config, expected in ((self.worker, 1), (self.master, 0)):
                        directory = run_dir(config, token) / "rounds" / rid
                        plan = json.loads((directory / "plan.json").read_text("utf-8"))
                        self.assertEqual(len(plan["images"]), 1)
                        slot = plan["images"][0]
                        self.assertEqual(slot["prompt_index"], expected)
                        gid = slot["generated_image_id"]
                        self.assertTrue((directory / "input" / gid / "prompt.pth").is_file())
                        png = directory / "output" / gid / "image.png"
                        Image.new("RGB", (256, 256), ("green", "blue")[expected]).save(png)
                        write_json(png.with_name("result.json"), {
                            **slot, "round_id": rid, "status": "succeeded", "file_sha256": sha(png.read_bytes()),
                            "file_size_bytes": png.stat().st_size, "width": 256, "height": 256, "elapsed_ms": 15,
                        })
                        final = self.root / "generated" / gid / "image.png"
                        # The server publishes a verified file before committing its
                        # SQLite transaction. Only the durable receipt implies both.
                        await wait_for((state_dir(self.master, token) / rid / f"{gid}.json").is_file)
                        self.assertEqual(final.read_bytes(), png.read_bytes())
                        self.assertTrue(directory.is_dir())
                        if training:
                            self.assertEqual(len(self.repo.list_samples(job.job_id)), 0 if expected else 2)
                        write_json(directory / "round.done.json", {"round_id": rid})
                        outputs.append(config.node_id)
                        await wait_for(lambda directory=directory: not directory.exists())

                    await asyncio.wait_for(task, timeout=12)
                    self.assertEqual(job.status, "succeeded", job.error_detail)
                    self.assertEqual(started, ["spark-0", "spark-1"])
                    self.assertIsNone(worker.state.runtime.lease)
                    for node in (self.master, self.worker):
                        self.assertFalse(inputs_dir(node, token).exists())
                finally:
                    if not task.done():
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
