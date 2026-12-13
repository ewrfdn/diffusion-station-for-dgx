from __future__ import annotations

from abc import ABC, abstractmethod

import httpx

from ..config import AgentConfig
from ..docker_runner import DockerRunner
from ..models import (
    ContainerCleanupRequest,
    ContainerStartRequest,
    ContainerStatus,
    ContainerStopRequest,
    ImagePullRequest,
    ImagePullResponse,
    PreflightRequest,
    PreflightResponse,
    SyncPullRequest,
    SyncStatus,
)
from ..preflight import run_preflight
from ..sync import RsyncManager
from ..telemetry import get_local_image_digest


class NodeExecutor(ABC):
    node_id: str

    @abstractmethod
    async def preflight(self, req: PreflightRequest) -> PreflightResponse: ...

    @abstractmethod
    async def pull_image(self, req: ImagePullRequest) -> ImagePullResponse: ...

    @abstractmethod
    async def sync_pull(self, req: SyncPullRequest) -> SyncStatus: ...

    @abstractmethod
    async def start_container(self, req: ContainerStartRequest) -> str: ...

    @abstractmethod
    async def container_status(self, container_id: str) -> ContainerStatus: ...

    @abstractmethod
    async def stop_container(self, container_id: str, req: ContainerStopRequest) -> ContainerStatus: ...

    @abstractmethod
    async def cleanup_containers(self, req: ContainerCleanupRequest) -> list[str]: ...


class LocalExecutor(NodeExecutor):
    """Executes directly on Spark-0 (Master physical host)."""

    def __init__(self, config: AgentConfig, docker: DockerRunner, rsync: RsyncManager) -> None:
        self.node_id = config.node_id
        self._config = config
        self._docker = docker
        self._rsync = rsync

    async def preflight(self, req: PreflightRequest) -> PreflightResponse:
        return run_preflight(self._config, req)

    async def pull_image(self, req: ImagePullRequest) -> ImagePullResponse:
        ok, err = self._docker.pull_image(req.image_ref)
        if not ok:
            raise RuntimeError(f"Master image pull failed for {req.image_ref}: {err}")
        actual = get_local_image_digest(req.image_ref) or ""
        matched = actual == req.expected_digest or req.expected_digest in ("", "any")
        return ImagePullResponse(image_ref=req.image_ref, actual_digest=actual, matched=matched)

    async def sync_pull(self, req: SyncPullRequest) -> SyncStatus:
        return self._rsync.pull_sync(req)

    async def start_container(self, req: ContainerStartRequest) -> str:
        return self._docker.start(req.docker_spec, req.run_token)

    async def container_status(self, container_id: str) -> ContainerStatus:
        return self._docker.inspect_status(container_id)

    async def stop_container(self, container_id: str, req: ContainerStopRequest) -> ContainerStatus:
        return self._docker.stop(container_id, timeout_sec=req.timeout_sec, reason=req.reason)

    async def cleanup_containers(self, req: ContainerCleanupRequest) -> list[str]:
        return self._docker.cleanup_zombies(set(req.active_run_tokens), target_run_token=req.run_token)


class RemoteWorkerClient(NodeExecutor):
    """HTTP/1.1 JSON client invoking Worker Agent over ConnectX-7 (10.0.0.11:9101)."""

    def __init__(self, node_id: str, worker_api_url: str, cluster_secret: str) -> None:
        self.node_id = node_id
        self._base_url = worker_api_url.rstrip("/")
        self._headers = {
            "X-Cluster-Secret": cluster_secret,
            "X-Node-Id": node_id,
        }

    async def _post(self, path: str, body: dict, timeout: float = 60.0) -> dict:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(f"{self._base_url}{path}", json=body, headers=self._headers)
            resp.raise_for_status()
            return resp.json()

    async def _get(self, path: str, timeout: float = 30.0) -> dict:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.get(f"{self._base_url}{path}", headers=self._headers)
            resp.raise_for_status()
            return resp.json()

    async def preflight(self, req: PreflightRequest) -> PreflightResponse:
        data = await self._post("/worker/v1/preflight", req.model_dump())
        return PreflightResponse.model_validate(data)

    async def pull_image(self, req: ImagePullRequest) -> ImagePullResponse:
        data = await self._post("/worker/v1/images/pull", req.model_dump(), timeout=1800.0)
        return ImagePullResponse.model_validate(data)

    async def sync_pull(self, req: SyncPullRequest) -> SyncStatus:
        data = await self._post("/worker/v1/sync/pull", req.model_dump(), timeout=3600.0)
        return SyncStatus.model_validate(data)

    async def start_container(self, req: ContainerStartRequest) -> str:
        data = await self._post("/worker/v1/containers/start", req.model_dump(), timeout=90.0)
        return str(data["container_id"])

    async def container_status(self, container_id: str) -> ContainerStatus:
        data = await self._get(f"/worker/v1/containers/{container_id}/status")
        return ContainerStatus.model_validate(data)

    async def stop_container(self, container_id: str, req: ContainerStopRequest) -> ContainerStatus:
        data = await self._post(
            f"/worker/v1/containers/{container_id}/stop",
            req.model_dump(),
            timeout=float(req.timeout_sec + 30),
        )
        return ContainerStatus.model_validate(data)

    async def cleanup_containers(self, req: ContainerCleanupRequest) -> list[str]:
        data = await self._post("/worker/v1/containers/cleanup", req.model_dump())
        return list(data.get("removed", []))
