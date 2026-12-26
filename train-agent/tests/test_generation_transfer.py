"""No hardware, external HTTP services or non-test directories are involved."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from train_agent.config import AgentConfig, AuthConfig, PathsConfig
from train_agent.generation_inputs import inputs_dir, run_dir, state_dir, write_json
from train_agent.generation_transfer import (
    MAX_IMAGE_BYTES,
    MAX_PLAN_BYTES,
    GenerationTransfer,
)
from train_agent.master.api import create_master_app
from train_agent.models import (
    MAX_EVAL_PROMPTS,
    MAX_IMAGES_PER_PROMPT,
    ContainerLaunchSpec,
    ContainerStartRequest,
    HeartbeatResponse,
)
from train_agent.worker.api import LocalLease, WorkerRuntime, create_worker_app

PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aRd8AAAAASUVORK5CYII=")
TOKEN = "eval_example:r1"
RID = "round_1"
GID = "gi_" + "a" * 32
SLOT = {"generated_image_id": GID, "prompt_index": 7, "retry_count": 1, "params_sha256": "b" * 64}
RESULT = {
    **SLOT, "round_id": RID, "status": "succeeded", "width": 1, "height": 1, "elapsed_ms": 10,
    "file_sha256": hashlib.sha256(PNG).hexdigest(), "file_size_bytes": len(PNG),
}
PLAN = {"job_id": "eval_example", "run_token": TOKEN, "round_id": RID}
HEADERS = {"X-Cluster-Secret": "test-secret", "X-Node-Id": "worker", "X-Run-Token": TOKEN}


def ack(result):
    return {"committed": True, **{k: result[k] for k in (
        "round_id", "generated_image_id", "retry_count", "status", "file_sha256"
    ) if k in result}}


async def chunks(data=PNG):
    yield data[:5]
    yield data[5:]


async def wait_for(predicate):
    async with asyncio.timeout(4):
        while not predicate():
            await asyncio.sleep(0.01)


class TestGenerationTransfer(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))

        def config(role):
            return AgentConfig(
                role=role, node_id=role, auth=AuthConfig(server_token="test", cluster_secret="test-secret"),
                paths=PathsConfig(state_dir=root / role / "state", work_root=root / role / "work"),
            )

        self.master = config("master")
        self.worker = config("worker")
        self.job = SimpleNamespace(
            job_id=PLAN["job_id"], run_token=TOKEN, target_nodes=["master", "worker"], status="running",
            callback_token="callback", callback_url="http://server/api/internal/training/events",
        )
        self.orch = SimpleNamespace(
            _jobs={self.job.job_id: self.job}, _aborted_tokens=set(), on_generation_committed=AsyncMock(),
        )
        self.transfer = GenerationTransfer(self.master, self.orch)
        self.addAsyncCleanup(self.transfer.close)
        self.private = state_dir(self.master, TOKEN)
        self.local = run_dir(self.master, TOKEN) / "rounds" / RID
        self.incoming = self.master.paths.work_root / "generation" / "incoming" / RID / GID / "image.png"
        self.record = self.private / RID / f"{GID}.json"

    def plan(self, node, items):
        write_json(self.private / (RID + ".json"), {**PLAN, "assignments": {node: items}})

    def test_maximum_batch_plan_fits_read_limit(self):
        largest = {**SLOT, "generated_image_id": "gi_" + "f" * 64,
                   "prompt_index": 2**63 - 1, "retry_count": 2**63 - 1}
        self.plan("master", [largest])
        path = self.private / (RID + ".json")
        extra_slots = MAX_EVAL_PROMPTS * MAX_IMAGES_PER_PROMPT - 1
        self.assertLessEqual(path.stat().st_size + extra_slots * len(json.dumps(largest) + ", "), MAX_PLAN_BYTES)
        with path.open("ab") as stream:
            stream.truncate(MAX_PLAN_BYTES + 1)
        with self.assertRaisesRegex(ValueError, "excessive size"):
            self.transfer._load_plan(TOKEN, RID)

    async def test_authenticated_stream_replay_and_server_contract(self):
        self.plan("worker", [SLOT])
        app = create_master_app(self.master, docker=MagicMock(), enable_watchdog=False)
        requests = []

        def commit(request):
            self.assertEqual(str(request.url), "http://server/api/internal/generation/results")
            self.assertEqual(request.headers["Authorization"], "Bearer callback")
            data = json.loads(request.content)
            self.assertEqual(data, {**PLAN, **{k: v for k, v in RESULT.items() if k != "params_sha256"}})
            self.assertEqual(self.incoming.read_bytes(), PNG)
            requests.append(data)
            return httpx.Response(200, json=ack(data))

        client = httpx.AsyncClient
        async with app.router.lifespan_context(app):
            app.state.orchestrator._jobs[self.job.job_id] = self.job
            app.state.orchestrator.on_generation_committed = self.orch.on_generation_committed
            async with client(transport=httpx.ASGITransport(app=app), base_url="http://master") as api:
                url = f"/internal/v1/generation/rounds/{RID}/images/{GID}/attempts/1"
                headers = {**HEADERS, "Content-Type": "image/png", "X-Generation-Result": json.dumps(RESULT)}
                self.assertEqual((await api.put(url, content=PNG)).status_code, 401)
                for overrides in ({"X-Node-Id": "other"}, {"X-Run-Token": "stale"}):
                    response = await api.put(url, headers={**headers, **overrides}, content=PNG)
                    self.assertEqual(response.status_code, 409)
                with patch("httpx.AsyncClient", side_effect=lambda **kw: client(transport=httpx.MockTransport(commit), **kw)):
                    for _ in range(2):
                        response = await api.put(url, headers=headers, content=chunks())
                        self.assertEqual(response.json(), ack(RESULT))
        self.assertEqual(len(requests), 1)
        self.orch.on_generation_committed.assert_awaited_once_with(self.job.job_id, TOKEN, RESULT)
        self.assertEqual(json.loads(self.record.read_bytes()), RESULT)
        self.assertFalse(self.incoming.exists())

    async def test_reject_wrong_assignment_stale_corrupt_and_conflicting_results(self):
        self.plan("master", [SLOT])
        self.transfer._post_result = AsyncMock(return_value=ack(RESULT))
        for change in (
            {"params_sha256": "0" * 64}, {"retry_count": 0}, {"prompt_index": 8},
            {"file_size_bytes": MAX_IMAGE_BYTES + 1}, {"file_sha256": "d" * 64},
            {"file_size_bytes": len(PNG) - 1}, {"width": 2}, {"generated_image_id": "../id"},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                await self.transfer.receive("master", TOKEN, {**RESULT, **change}, chunks())
        self.orch._aborted_tokens.add(TOKEN)
        with self.assertRaises(ValueError):
            await self.transfer.receive("master", TOKEN, RESULT, chunks())
        self.orch._aborted_tokens.clear()
        self.transfer._post_result.assert_not_called()
        self.assertFalse(self.incoming.exists())
        await self.transfer.receive("master", TOKEN, RESULT, chunks())
        with self.assertRaises(ValueError):
            await self.transfer.receive("master", TOKEN, {**RESULT, "file_sha256": "d" * 64}, chunks())
        self.transfer._post_result.assert_awaited_once()

    async def test_early_preview_late_cleanup_and_deduplication(self):
        self.plan("master", [SLOT])
        source = self.local / "output" / GID
        source.mkdir(parents=True)
        (source / "image.png").write_bytes(PNG)
        write_json(self.local / "plan.json", {"images": []})  # Mounted plan is never authoritative.
        self.transfer._post_result = AsyncMock(return_value=ack(RESULT))
        await self.transfer.scan_local(self.job, RID)
        await asyncio.sleep(0.05)
        self.transfer._post_result.assert_not_called()
        write_json(source / "result.json", RESULT)
        await self.transfer.scan_local(self.job, RID)
        await wait_for(self.record.exists)
        self.assertTrue(source.is_dir())
        other = self.local.parent / "another"
        other.mkdir()
        write_json(self.local / "round.done.json", {"round_id": RID})
        await wait_for(lambda: not self.local.exists())
        self.assertTrue(other.is_dir())
        self.assertTrue(self.record.is_file())
        self.transfer._post_result.assert_awaited_once()

    async def test_no_cleanup_until_matching_commit_then_recover_from_disk(self):
        self.plan("master", [SLOT])
        source = self.local / "output" / GID
        write_json(source / "result.json", RESULT)
        (source / "image.png").write_bytes(PNG)
        write_json(self.local / "round.done.json", {"round_id": RID})
        self.transfer._post_result = AsyncMock(return_value={**ack(RESULT), "retry_count": 2})
        await self.transfer.start()
        await wait_for(lambda: self.transfer._post_result.await_count == 1)
        await self.transfer.close()
        self.assertTrue(source.is_dir())
        self.assertTrue(self.incoming.exists())
        self.assertFalse(self.record.exists())
        restarted = GenerationTransfer(self.master, self.orch)
        self.addAsyncCleanup(restarted.close)
        restarted._post_result = AsyncMock(side_effect=[httpx.ReadTimeout("lost"), ack(RESULT)])
        await restarted.start()
        await wait_for(lambda: not self.local.exists())
        self.assertEqual(restarted._post_result.await_count, 2)
        self.assertFalse(self.incoming.exists())
        self.orch.on_generation_committed.assert_awaited_once()

    async def test_worker_upload_uses_only_private_registration_and_preserves_unconfirmed_files(self):
        self.plan("worker", [SLOT])
        source = run_dir(self.worker, TOKEN) / "rounds" / RID
        failed = {**SLOT, "round_id": RID, "status": "failed", "error_detail": "decode failed"}
        write_json(source / "output" / GID / "result.json", failed)
        write_json(source / "round.done.json", {"round_id": RID})
        write_json(source / "plan.json", {**PLAN, "node_id": "worker", "images": [SLOT]})
        transfer = GenerationTransfer(self.worker)
        self.addAsyncCleanup(transfer.close)
        await transfer.start()
        self.assertFalse(transfer._tasks)
        plan = transfer.register_worker({**PLAN, "node_id": "worker", "images": [SLOT]})
        with self.assertRaises(ValueError):
            transfer.register_worker({**PLAN, "node_id": "worker", "images": []})
        client = httpx.AsyncClient
        calls = []

        def upload(request):
            self.assertEqual(request.headers["X-Cluster-Secret"], "test-secret")
            self.assertEqual(request.headers["X-Run-Token"], TOKEN)
            self.assertEqual(request.headers["X-Node-Id"], "worker")
            self.assertNotIn("Authorization", request.headers)
            if request.method == "PUT":
                self.assertEqual(json.loads(request.content), failed)
            calls.append(request)
            return httpx.Response(200, json={"accepted": True} if len(calls) == 1 else ack(failed))

        with patch("httpx.AsyncClient", side_effect=lambda **kw: client(transport=httpx.MockTransport(upload), **kw)):
            transfer.watch(plan)
            await wait_for(lambda: len(calls) == 1)
            self.assertTrue(source.exists())
            await wait_for(lambda: not source.exists())
        self.assertEqual([r.method for r in calls], ["PUT", "GET"])
        self.assertEqual(json.loads((state_dir(self.worker, TOKEN) / RID / f"{GID}.json").read_bytes()), failed)

    async def test_worker_streams_png_and_cleanup_waits_for_every_local_id(self):
        failed = {**SLOT, "generated_image_id": "gi_" + "c" * 32, "prompt_index": 9}
        self.plan("worker", [SLOT, failed])
        app = create_master_app(self.master, docker=MagicMock(), enable_watchdog=False)
        transfer = GenerationTransfer(self.worker)
        self.addAsyncCleanup(transfer.close)
        plan = transfer.register_worker({**PLAN, "node_id": "worker", "images": [SLOT, failed]})
        source = run_dir(self.worker, TOKEN) / "rounds" / RID
        write_json(source / "output" / GID / "result.json", RESULT)
        (source / "output" / GID / "image.png").write_bytes(PNG)
        client = httpx.AsyncClient
        async with app.router.lifespan_context(app):
            master = app.state.orchestrator
            master._jobs[self.job.job_id] = self.job
            master.on_generation_committed = self.orch.on_generation_committed
            master.generation_transfer._post_result = AsyncMock(side_effect=lambda _, item: ack(item.model_dump()))
            with patch("httpx.AsyncClient", side_effect=lambda **kw: client(transport=httpx.ASGITransport(app=app), **kw)):
                transfer.watch(plan)
                await wait_for(self.record.exists)
                self.assertTrue((source / "output" / GID / "image.png").is_file())
                write_json(source / "output" / failed["generated_image_id"] / "result.json", {
                    **failed, "round_id": RID, "status": "failed", "error_detail": "failed generation",
                })
                write_json(source / "round.done.json", {"round_id": RID})
                await wait_for(lambda: not source.exists())
        self.assertEqual(self.orch.on_generation_committed.await_count, 2)

    async def test_stopped_writer_drops_only_assigned_tensor_copies_and_retains_outputs(self):
        self.plan("master", [SLOT])
        plan = self.transfer._load_plan(TOKEN, RID)
        self.job.status = "cancelled"
        prompt = self.local / "input" / GID / "prompt.pth"
        unknown = self.local / "input" / "other" / "prompt.pth"
        output = self.local / "output" / GID / "image.png"
        for file in (prompt, unknown, output):
            file.parent.mkdir(parents=True)
            file.write_bytes(PNG)
        write_json(prompt.with_name("params.json"), SLOT)
        with (patch("train_agent.generation_transfer._MARKER_GRACE", -1),
              self.assertRaisesRegex(TimeoutError, "output retained")):
            await self.transfer._monitor(plan)
        self.assertFalse(prompt.exists())
        self.assertTrue(prompt.with_name("params.json").is_file())
        self.assertEqual(unknown.read_bytes(), PNG)
        self.assertEqual(output.read_bytes(), PNG)

    async def test_cancel_during_stream_fences_uncommitted_upload(self):
        self.plan("worker", [SLOT])
        self.transfer._post_result = AsyncMock()

        async def cancel_before_last_bytes():
            yield PNG[:8]
            self.orch._aborted_tokens.add(TOKEN)
            yield PNG[8:]

        with self.assertRaisesRegex(ValueError, "Inactive"):
            await self.transfer.receive("worker", TOKEN, RESULT, cancel_before_last_bytes())
        self.transfer._post_result.assert_not_called()
        self.assertFalse(self.record.exists())

    async def test_server_response_lost_after_staging_only_retries_metadata(self):
        self.plan("worker", [SLOT])
        app = create_master_app(self.master, docker=MagicMock(), enable_watchdog=False)
        source = run_dir(self.worker, TOKEN) / "rounds" / RID
        write_json(source / "output" / GID / "result.json", RESULT)
        (source / "output" / GID / "image.png").write_bytes(PNG)
        write_json(source / "round.done.json", {"round_id": RID})
        transfer = GenerationTransfer(self.worker)
        self.addAsyncCleanup(transfer.close)
        plan = transfer.register_worker({**PLAN, "node_id": "worker", "images": [SLOT]})
        requests = []

        async def inspect_request(request):
            requests.append((request.method, request.headers.get("content-type")))

        client = httpx.AsyncClient
        async with app.router.lifespan_context(app):
            master = app.state.orchestrator
            master._jobs[self.job.job_id] = self.job
            master.on_generation_committed = self.orch.on_generation_committed
            master.generation_transfer._post_result = AsyncMock(side_effect=[httpx.ReadTimeout("lost"), ack(RESULT)])

            def connect(**kwargs):
                return client(transport=httpx.ASGITransport(app=app), event_hooks={"request": [inspect_request]}, **kwargs)

            with patch("httpx.AsyncClient", side_effect=connect):
                transfer.watch(plan)
                await wait_for(lambda: not source.exists())
        self.assertEqual(requests, [("PUT", "image/png"), ("GET", None), ("PUT", "application/json")])
        self.orch.on_generation_committed.assert_awaited_once()

    async def test_cleanup_requires_correct_done_marker_receipt_and_unchanged_bytes(self):
        self.plan("master", [SLOT])
        write_json(self.record, RESULT)
        source = self.local / "output" / GID
        write_json(source / "result.json", RESULT)
        (source / "image.png").write_bytes(PNG)
        marker = self.local / "round.done.json"
        plan = self.transfer._load_plan(TOKEN, RID)
        with self.assertRaises(FileNotFoundError):
            self.transfer._clean_round(plan)
        write_json(marker, {"round_id": "wrong"})
        with self.assertRaises(ValueError):
            self.transfer._clean_round(plan)
        write_json(marker, {"round_id": RID})
        (source / "image.png").write_bytes(PNG[:-1] + b"x")
        with self.assertRaises(ValueError):
            self.transfer._clean_round(plan)
        self.assertTrue(source.is_dir())
        (source / "image.png").write_bytes(PNG)
        self.incoming.parent.mkdir(parents=True)
        self.incoming.write_bytes(PNG)
        self.transfer._post_result = AsyncMock()
        await self.transfer.start()
        await wait_for(lambda: not self.local.exists())
        self.transfer._post_result.assert_not_called()
        self.assertFalse(self.incoming.exists())
        self.assertTrue(self.record.exists())

    async def test_abandoned_round_stops_scanning_without_removing_unconfirmed_data(self):
        self.plan("master", [SLOT])
        directory = self.local / "output" / GID
        directory.mkdir(parents=True)
        (directory / "image.png").write_bytes(PNG)
        with patch("train_agent.generation_transfer._WRITER_TIMEOUT", 0):
            await self.transfer.scan_local(self.job, RID)
            await wait_for(lambda: not self.transfer._tasks)
            await self.transfer.scan_local(self.job, RID)
        self.assertFalse(self.transfer._tasks)
        self.assertTrue((directory / "image.png").is_file())
        self.assertFalse(self.record.exists())

    async def test_worker_handles_a_long_master_outage_even_after_generation_ends(self):
        worker = GenerationTransfer(self.worker)
        plan = worker.register_worker({**PLAN, "node_id": "worker", "images": [SLOT]})
        source = run_dir(self.worker, TOKEN) / "rounds" / RID
        write_json(source / "output" / GID / "result.json", RESULT)
        (source / "output" / GID / "image.png").write_bytes(PNG)
        write_json(source / "round.done.json", {"round_id": RID})
        clock = SimpleNamespace(now=0)
        delays = []

        async def wait(delay):
            delays.append(delay)
            clock.now += delay

        async def upload(_plan, _item, _path):
            if clock.now < 180:
                raise httpx.ConnectError("Master unavailable")
            write_json(state_dir(self.worker, TOKEN) / RID / f"{GID}.json", RESULT)

        with (
            patch.object(worker, "_upload", side_effect=upload),
            patch("train_agent.generation_transfer.time", SimpleNamespace(monotonic=lambda: clock.now)),
            patch("asyncio.sleep", side_effect=wait),
        ):
            worker.watch(plan)
            worker.finish_writer(TOKEN)
            await worker._tasks[(TOKEN, RID)]
        self.assertGreaterEqual(clock.now, 180)
        self.assertLessEqual(max(delays), 60)
        self.assertFalse(source.exists())

    async def test_published_success_marker_without_png_is_retained_without_busy_loop(self):
        self.plan("master", [SLOT])
        source = self.local / "output" / GID
        write_json(source / "result.json", RESULT)
        write_json(self.local / "round.done.json", {"round_id": RID})
        self.transfer._post_result = AsyncMock()
        clock = SimpleNamespace(now=0)

        async def advance(delay):
            clock.now += delay
            self.assertLess(clock.now, 120)

        with (
            patch("train_agent.generation_transfer.time", SimpleNamespace(monotonic=lambda: clock.now)),
            patch("asyncio.sleep", side_effect=advance),
        ):
            await self.transfer.scan_local(self.job, RID)
            await self.transfer._tasks[(TOKEN, RID)]
        self.assertIn((TOKEN, RID), self.transfer._deferred)
        self.assertTrue(source.is_dir())
        self.assertFalse(self.record.exists())
        self.transfer._post_result.assert_not_called()

    async def test_slow_docker_start_does_not_block_heartbeat_or_lease_checks(self):
        import threading

        pending = threading.Event()
        release = threading.Event()
        docker = MagicMock()

        def start(*_args):
            pending.set()
            if not release.wait(timeout=3):
                raise TimeoutError("Blocked heartbeat")
            return "cid"

        docker.start.side_effect = start
        worker = WorkerRuntime(self.worker, docker=docker)
        req = ContainerStartRequest(
            run_token=TOKEN, stage="E_GENERATING",
            docker_spec=ContainerLaunchSpec(container_name="test", image_ref="test", pass_infiniband=False),
        )
        task = asyncio.create_task(worker.acquire_and_start_container(req))
        try:
            self.assertTrue(await asyncio.to_thread(pending.wait, 1))
            await asyncio.wait_for(worker.apply_heartbeat_response(HeartbeatResponse()), 1)
            self.assertFalse(await asyncio.wait_for(worker.check_local_lease_expiry(), 1))
        finally:
            release.set()
            self.assertEqual(await task, "cid")

    async def test_empty_training_shard_waits_for_round_done_then_removes_only_its_directory(self):
        self.plan("master", [])
        (self.local / "output").mkdir(parents=True)
        await self.transfer.scan_local(self.job, RID)
        await asyncio.sleep(0.05)
        self.assertTrue(self.local.is_dir())
        write_json(self.local / "round.done.json", {"round_id": RID})
        await wait_for(lambda: not self.local.exists())
        self.assertTrue((self.private / (RID + ".json")).exists())
        self.orch.on_generation_committed.assert_not_called()

    def test_worker_register_and_finish_require_authenticated_inactive_input_lease(self):
        docker = MagicMock()
        app = create_worker_app(self.worker, docker=docker, enable_heartbeat_loop=False)
        path = "/worker/v1/generation/"
        with TestClient(app) as api:
            self.assertEqual(api.post(path + "inputs", json={}).status_code, 401)
            self.assertEqual(api.post(path + "inputs", headers=HEADERS, json={}).status_code, 400)
            with patch("train_agent.worker.api.prepare_round") as prepare:
                data = {**PLAN, "node_id": "worker", "images": [SLOT]}
                self.assertTrue(api.post(path + "rounds", headers=HEADERS, json=data).json()["registered"])
                prepare.assert_called_once_with(self.worker, data)
                self.assertEqual(api.post(path + "rounds", headers=HEADERS, json={**data, "node_id": "other"}).status_code, 400)
            app.state.runtime.lease = LocalLease(TOKEN, "cid", 0)
            directory = inputs_dir(self.worker, TOKEN)
            directory.mkdir(parents=True)
            docker.inspect_status.return_value.state = "running"
            self.assertEqual(api.post(path + "finish", headers=HEADERS, json={"run_token": TOKEN}).status_code, 409)
            self.assertTrue(directory.exists())
            docker.inspect_status.return_value.state = "exited"
            self.assertTrue(api.post(path + "finish", headers=HEADERS, json={"run_token": TOKEN}).json()["released"])
            self.assertFalse(directory.exists())
