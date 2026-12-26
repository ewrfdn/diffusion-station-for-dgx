"""Host generation decisions and restart handling, without a GPU or runtime cluster."""
from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from train_agent.config import AgentConfig, PathsConfig
from train_agent.generation_inputs import inputs_dir, run_dir, state_dir, write_json
from train_agent.master.generation import (
    GenerationCoordinator,
    evaluation_nodes,
    snapshot_before_training,
    split_items,
    supports_rounds,
    training_baseline,
)
from train_agent.master.orchestrator import JobOrchestrator, ManagedJobState
from train_agent.master.watchdog import ClusterWatchdog
from train_agent.models import (
    GenerationItem,
    HardwareTelemetry,
    NodeInventory,
    WorkerHeartbeat,
)
from train_agent.plugins.registry import PluginRegistry


def image(index):
    return GenerationItem(generated_image_id=f"gi_{index:032x}", retry_count=0, prompt_index=index,
                          params={"positive_prompt": "test", "seed": str(index)})


class TestHostGeneration(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.config = AgentConfig(role="master", node_id="m", paths=PathsConfig(
            work_root=self.root, state_dir=self.root / "state",
        ))
        self.orch = JobOrchestrator(self.config, PluginRegistry.default(), docker=MagicMock())
        self.job = ManagedJobState(
            job_id="train_test", kind="train", run_token="train_test:r1", status="running",
            current_stage="T_TRAINING", target_nodes=["m", "w"], callback_url="",
            spec={"backend_id": "diffsynth_studio", "validation": {"parallel_generation": True}},
        )
        self.orch._jobs[self.job.job_id] = self.job
        self.orch._active_job_id = self.job.job_id
        self.c = GenerationCoordinator(self.orch, self.job, "vc_example")
        self.work = run_dir(self.config, self.job.run_token)
        self.control = self.work / "requests" / "step_000037.json"
        write_json(self.control, {"step": 37, "total_steps": 74, "reason": "periodic"})
        self.response = {"action": "generate", "round_id": "gr_test", "images": [image(i).model_dump() for i in (1, 5)]}

    async def test_second_cancel_cannot_interrupt_releasing_training_inputs(self):
        token = self.job.run_token
        directory = inputs_dir(self.config, token)
        write_json(directory / "cache/manifest.json", {"inputs": []})
        entered, resume, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def release(run_token):
            self.assertEqual(run_token, token)
            entered.set()
            await resume.wait()
            finished.set()

        self.c._prepared_nodes.add("w")
        with patch.object(self.orch, "_executor_for", return_value=SimpleNamespace(release_generation_inputs=release)):
            task = asyncio.create_task(self.c.release())
            await asyncio.wait_for(entered.wait(), 3)
            task.cancel()
            resume.set()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertTrue(finished.is_set())
        self.assertFalse(directory.exists())
        self.assertTrue(self.control.is_file())

    def test_sparse_and_empty_shards(self):
        nodes = ["m", "a", "b"]
        for count in range(26):
            items = [image(i * 4 + 1) for i in range(count)]
            plan = split_items(items, nodes)
            self.assertEqual(sorted(i.prompt_index for batch in plan.values() for i in batch),
                             [item.prompt_index for item in items])
            sizes = list(map(len, plan.values()))
            self.assertLessEqual(max(sizes) - min(sizes), 1)
        with self.assertRaises(ValueError):
            split_items([image(1), image(1)], nodes)

    async def test_auto_and_strict_modes(self):
        self.assertEqual(evaluation_nodes(self.orch, "auto", 5, 100), ["m"])
        with self.assertRaises(RuntimeError):
            evaluation_nodes(self.orch, "dual", 5, 100)
        hb = WorkerHeartbeat(node_id="w", rdma_ip="127.0.0.1", rdma_ifname="lo", worker_api_url="http://worker",
                             hardware={"mem_available_gb": 120, "disk_free_gb": 800})
        self.orch.record_worker_heartbeat(hb)
        self.assertEqual(evaluation_nodes(self.orch, "auto", 5, 100), ["m"])
        self.orch.record_worker_heartbeat(hb.model_copy(update={"agent_version": "0.2.0"}))
        self.assertEqual(evaluation_nodes(self.orch, "auto", 5, 100), ["m", "w"])
        self.assertEqual(evaluation_nodes(self.orch, "auto", 5, 100, seed_override=True), ["m"])
        with self.assertRaisesRegex(RuntimeError, "Worker >= 0.3"):
            evaluation_nodes(self.orch, "dual", 5, 100, seed_override=True)
        self.orch.record_worker_heartbeat(hb.model_copy(update={"agent_version": "0.3.0"}))
        self.assertEqual(evaluation_nodes(self.orch, "dual", 5, 100, seed_override=True), ["m", "w"])
        self.assertEqual(evaluation_nodes(self.orch, "auto", 8, 100, batch=True), ["m"])
        with self.assertRaisesRegex(RuntimeError, "Worker >= 0.4"):
            evaluation_nodes(self.orch, "dual", 8, 100, batch=True)
        self.orch.record_worker_heartbeat(hb.model_copy(update={"agent_version": "0.4.0"}))
        self.assertEqual(evaluation_nodes(self.orch, "dual", 8, 100, batch=True), ["m", "w"])
        self.assertEqual(evaluation_nodes(self.orch, "dual", 1, 100, batch=True), ["m"])
        with (patch.object(self.orch, "_master_hardware", AsyncMock(return_value=HardwareTelemetry())),
              patch.object(self.orch, "_master_inventory", AsyncMock(return_value=NodeInventory()))):
            status = await self.orch.get_cluster_status()
        self.assertTrue(status["supports_batch_evaluation"])
        self.assertTrue(status["supports_base_evaluation"])
        self.assertTrue(status["supports_image_validation"])
        self.assertTrue(status["supports_training_image_validation"])
        self.assertFalse(supports_rounds("0.7.0", training_images=True))
        self.assertTrue(supports_rounds("0.8.0", training_images=True))
        self.assertEqual(status["nodes"][1]["agent_version"], "0.4.0")
        self.assertEqual(evaluation_nodes(self.orch, "auto", 3, 100, visual=True), ["m"])
        with self.assertRaisesRegex(RuntimeError, "Worker >= 0.7"):
            evaluation_nodes(self.orch, "dual", 3, 100, visual=True)
        self.orch.record_worker_heartbeat(hb.model_copy(update={"agent_version": "0.7.0"}))
        self.assertEqual(evaluation_nodes(self.orch, "dual", 3, 100, visual=True), ["m", "w"])
        self.assertEqual(evaluation_nodes(self.orch, "dual", 1, 100), ["m"])
        self.assertEqual(evaluation_nodes(self.orch, "single", 16, 100), ["m"])
        self.orch._workers["w"].last_seen_monotonic -= 61
        self.assertEqual(evaluation_nodes(self.orch, "auto", 5, 100), ["m"])

    async def test_master_replays_incomplete_preparation_before_go(self):
        worker = SimpleNamespace(register_round=AsyncMock(side_effect=OSError("connection lost")))
        decision = self.work / "decisions" / self.control.name
        with (patch.object(self.orch, "_executor_for", return_value=worker),
              patch("train_agent.master.generation.prepare_round"),
              patch.object(GenerationCoordinator, "_decision", AsyncMock(return_value=self.response))):
            with self.assertRaises(OSError):
                await self.c._handle_request(self.control)
            self.assertFalse(decision.exists())
            resumed = GenerationCoordinator(self.orch, self.job, "vc_example")
            resumed.recover()
            worker.register_round.side_effect = None
            await resumed._handle_request(self.control)
            self.assertEqual(worker.register_round.await_count, 2)
            self.assertEqual(json.loads(decision.read_text())["round_id"], "gr_test")
            await resumed._handle_request(self.control)
            self.assertEqual(worker.register_round.await_count, 2)

    async def test_skip_and_timeout_never_start_inference(self):
        decision = self.work / "decisions" / self.control.name
        with patch.object(self.c, "_decision", AsyncMock(return_value={"action": "skip"})):
            await self.c._handle_request(self.control)
            self.assertEqual(json.loads(decision.read_text())["action"], "skip")
            self.assertFalse((self.work / "rounds").exists())
        decision.unlink()
        with (patch.object(self.c, "_decision", AsyncMock(side_effect=httpx.ConnectError("offline"))),
              patch("train_agent.master.generation.time", SimpleNamespace(monotonic=MagicMock(side_effect=[0, 65, 66])))):
            await self.c._handle_request(self.control)
        self.assertFalse((self.work / "rounds").exists())
        self.assertEqual(json.loads(decision.read_text())["action"], "skip")
        resumed = GenerationCoordinator(self.orch, self.job, "vc_example")
        resumed.recover()
        with patch.object(resumed, "_decision", AsyncMock(return_value={"action": "skip"})) as send:
            await resumed._retry_abandoned()
            self.assertEqual(send.await_args.args[0], "validation-abandon")
            self.assertEqual(send.await_args.args[1]["request_id"], "train_test:r1:s37")

    async def test_recovered_worker_gets_one_heartbeat_window(self):
        self.orch._recovered_at[self.job.run_token] = time.monotonic()
        with patch.object(self.orch, "abort_job", AsyncMock()) as abort:
            await ClusterWatchdog(self.orch).check_once()
            abort.assert_not_called()
            self.orch._recovered_at[self.job.run_token] -= 60
            await ClusterWatchdog(self.orch).check_once()
            abort.assert_awaited_once()

    def test_warm_start_does_not_claim_old_checkpoint(self):
        out = self.config.paths.jobs_root / self.job.job_id
        write_json(out / "checkpoints" / "index.json", [{"step": 37, "sha256": "1" * 64}])
        old_metrics = out / "metrics.jsonl"
        old_metrics.write_bytes(b'{"step":37}\n')
        snapshot_before_training(self.config, self.job, self.orch.registry.get_backend("diffsynth_studio"))
        old = training_baseline(self.config, self.job)
        self.assertEqual(old["offset"], old_metrics.stat().st_size)
        self.assertEqual(old["checkpoints"]["37"]["sha256"], "1" * 64)
        self.assertTrue((state_dir(self.config, self.job.run_token) / "initial/artifacts.json").exists())
