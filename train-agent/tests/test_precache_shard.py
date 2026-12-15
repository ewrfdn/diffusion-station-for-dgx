from __future__ import annotations

import asyncio
import sys
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
from fastapi.testclient import TestClient

AGENT_SRC = Path(__file__).resolve().parents[1] / "src"
if str(AGENT_SRC) not in sys.path:
    sys.path.insert(0, str(AGENT_SRC))

from train_agent.config import AgentConfig, AuthConfig, PathsConfig  # noqa: E402
from train_agent.master.node_executor import LocalExecutor, RemoteWorkerClient  # noqa: E402
from train_agent.models import ContainerStopRequest, PrecacheShardRequest  # noqa: E402
from train_agent.precache import inspect_precache_shard  # noqa: E402
from train_agent.worker.api import WorkerRuntime, create_worker_app  # noqa: E402


def _write_archive(path: Path) -> None:
    # torch.save uses a single prefix, which can differ from the final filename after a rename.
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("original/data.pkl", b"opaque pickle")
        archive.writestr("original/data/0", b"tensor storage")
        archive.writestr("original/version", b"3\n")


class TestPrecacheShard(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.config = AgentConfig(
            role="worker",
            node_id="spark-1",
            auth=AuthConfig(cluster_secret="test-secret"),
            paths=PathsConfig(work_root=Path(tmp.name)),
        )
        self.root = self.config.paths.cache_root
        self.req = PrecacheShardRequest(feature_cache_id="fc_720p_ar_abcdef12", rank=0, expected_count=6, verify=True)
        self.cache = self.root / self.req.feature_cache_id
        self.features = self.cache / "shard_0" / "0"

    def test_missing_cache_does_not_create_files(self) -> None:
        status = inspect_precache_shard(self.root, self.req)
        self.assertEqual(status.completed, 0)
        self.assertEqual(status.valid_indices, [])
        self.assertFalse(status.empty_prompt_ready)
        self.assertFalse(self.root.exists())

    def test_verify_sparse_indices_truncation_and_crc_without_loading_pickle(self) -> None:
        self.features.mkdir(parents=True)
        for idx in (5, 1, 2):
            _write_archive(self.features / f"{idx}.pth")
        data = (self.features / "2.pth").read_bytes()
        (self.features / "2.pth").write_bytes(data.replace(b"tensor storage", b"tensor damage!"))
        (self.features / "3.pth").write_bytes(data[:-20])
        with zipfile.ZipFile(self.features / "4.pth", "w") as archive:
            archive.writestr("4/data.pkl", b"missing tensors")
            archive.writestr("4/version", b"3\n")
        _write_archive(self.cache / "empty_prompt_embed.pt")
        status = inspect_precache_shard(self.root, self.req)
        self.assertEqual(status.completed, 2)
        self.assertEqual(status.valid_indices, [1, 5])
        self.assertEqual(status.invalid_indices, [2, 3, 4])
        self.assertTrue(status.empty_prompt_ready)
        self.assertEqual((self.features / "3.pth").read_bytes(), data[:-20])
        (self.cache / "empty_prompt_embed.pt").write_bytes(b"")
        self.assertFalse(inspect_precache_shard(self.root, self.req).empty_prompt_ready)

    def test_polling_does_not_open_archives_and_counts_unexpected_files(self) -> None:
        self.features.mkdir(parents=True)
        for name in ("3.pth", "0.pth.tmp", "1.pth.invalid", "04.pth", "6.pth", "junk.pth"):
            (self.features / name).touch()
        (self.features.parent / "unrelated.pth").touch()
        (self.features / "old").mkdir()
        (self.features / "old" / "0.pth").touch()
        (self.cache / "empty_prompt_embed.pt").touch()
        req = self.req.model_copy(update={"verify": False})
        with patch("zipfile.ZipFile", side_effect=AssertionError("poll opened an archive")):
            status = inspect_precache_shard(self.root, req)
        self.assertEqual(status.completed, 1)
        self.assertIsNone(status.valid_indices)
        self.assertEqual(status.unexpected_count, 5)
        self.assertTrue(status.empty_prompt_ready)
        verified = inspect_precache_shard(self.root, self.req)
        self.assertEqual(verified.completed, 0)
        self.assertEqual(verified.unexpected_count, 5)
        self.assertEqual(verified.invalid_indices, [3])

    def test_worker_rejects_unauthorized_and_out_of_scope_requests(self) -> None:
        app = create_worker_app(self.config, enable_heartbeat_loop=False)
        url = "/worker/v1/precache/inspect-shard"
        with TestClient(app) as client:
            body = self.req.model_dump()
            self.assertEqual(client.post(url, json=body).status_code, 401)
            client.headers["X-Cluster-Secret"] = self.config.auth.cluster_secret
            for update in ({"feature_cache_id": "../cache"}, {"rank": -1}, {"expected_count": -1}):
                self.assertEqual(client.post(url, json={**body, **update}).status_code, 422)
            with patch.object(Path, "is_symlink", return_value=True):
                self.assertEqual(client.post(url, json=body).status_code, 400)

    def test_local_and_remote_scan_same_shard(self) -> None:
        req = self.req.model_copy(update={"rank": 1})
        worker_shard = self.cache / "shard_1" / "0"
        worker_shard.mkdir(parents=True)
        _write_archive(worker_shard / "4.pth")
        _write_archive(self.cache / "empty_prompt_embed.pt")
        local = LocalExecutor(self.config, MagicMock(), MagicMock())
        remote = RemoteWorkerClient(self.config.node_id, "http://worker", self.config.auth.cluster_secret)
        app = create_worker_app(self.config, enable_heartbeat_loop=False)
        expected = asyncio.run(local.inspect_precache_shard(req))
        self.assertEqual(expected.valid_indices, [4])
        self.assertFalse(expected.empty_prompt_ready)
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app))
        with patch("train_agent.master.node_executor.httpx.AsyncClient", return_value=client) as factory:
            self.assertEqual(asyncio.run(remote.inspect_precache_shard(req)), expected)
            self.assertGreater(factory.call_args.kwargs["timeout"], 60.0)

    def test_pause_stop_runs_off_the_event_loop(self) -> None:
        docker = MagicMock()
        docker.stop.side_effect = lambda *_args, **_kwargs: threading.get_ident()
        req = ContainerStopRequest(run_token="test", reason="user_pause")
        for runtime in (LocalExecutor(self.config, docker, MagicMock()), WorkerRuntime(self.config, docker)):
            stop_thread = asyncio.run(runtime.stop_container("cid", req))
            self.assertNotEqual(stop_thread, threading.get_ident())
            docker.stop.assert_called_with("cid", timeout_sec=15, reason="user_pause")
