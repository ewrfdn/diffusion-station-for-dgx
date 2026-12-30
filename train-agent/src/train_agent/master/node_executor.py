from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod

import httpx

from ..config import AgentConfig
from ..docker_runner import DockerRunner
from ..models import (
    ContainerCleanupRequest,
    ContainerStartRequest,
    ContainerStatus,
    ContainerStopRequest,
    ImageInspectRequest,
    ImagePullRequest,
    ImagePullResponse,
    NodeCacheDeleteResult,
    NodeImageDeleteResult,
    PrecacheShardRequest,
    PrecacheShardStatus,
    PreflightRequest,
    PreflightResponse,
    PrepareDatasetViewRequest,
    PrepareDatasetViewResponse,
    SyncPullRequest,
    SyncStatus,
    TrainingAssetsRequest,
    TrainingAssetsStatus,
    TrainingImageInfo,
    WorkerImageRemoveRequest,
)
from ..plugins.dataset_views import DatasetViewResult, build_diffsynth_sharded_csv_view
from ..precache import inspect_precache_shard
from ..preflight import run_preflight
from ..sync import RsyncManager, delete_cache_directory, delete_managed_directory
from ..telemetry import get_local_image_digest, resolve_node_local_nccl_env
from ..training_assets import inspect_training_assets


class NodeExecutor(ABC):
    node_id: str

    @abstractmethod
    async def preflight(self, req: PreflightRequest) -> PreflightResponse: ...

    @abstractmethod
    async def inspect_training_image(self, image_ref: str) -> TrainingImageInfo | None: ...

    @abstractmethod
    async def pull_image(self, req: ImagePullRequest) -> ImagePullResponse: ...

    @abstractmethod
    async def sync_pull(self, req: SyncPullRequest) -> SyncStatus: ...

    @abstractmethod
    async def prepare_dataset_view(self, req: PrepareDatasetViewRequest) -> PrepareDatasetViewResponse: ...

    @abstractmethod
    async def inspect_precache_shard(self, req: PrecacheShardRequest) -> PrecacheShardStatus: ...

    @abstractmethod
    async def inspect_training_assets(self, req: TrainingAssetsRequest) -> TrainingAssetsStatus: ...

    @abstractmethod
    async def start_container(self, req: ContainerStartRequest) -> str: ...

    @abstractmethod
    async def container_status(self, container_id: str) -> ContainerStatus: ...

    @abstractmethod
    async def stop_container(self, container_id: str, req: ContainerStopRequest) -> ContainerStatus: ...

    @abstractmethod
    async def cleanup_containers(self, req: ContainerCleanupRequest) -> list[str]: ...

    @abstractmethod
    async def delete_cache(self, cache_id: str, cache_type: str = "train_feature") -> NodeCacheDeleteResult: ...

    @abstractmethod
    async def delete_job_artifacts(self, job_id: str) -> NodeCacheDeleteResult: ...

    @abstractmethod
    async def delete_image(self, image_ref: str, expected_digest: str = "") -> NodeImageDeleteResult: ...


class LocalExecutor(NodeExecutor):
    """Executes directly on Spark-0 (Master physical host)."""

    def __init__(self, config: AgentConfig, docker: DockerRunner, rsync: RsyncManager) -> None:
        self.node_id = config.node_id
        self._config = config
        self._docker = docker
        self._rsync = rsync

    async def preflight(self, req: PreflightRequest) -> PreflightResponse:
        return await asyncio.to_thread(run_preflight, self._config, req)

    async def inspect_training_image(self, image_ref: str) -> TrainingImageInfo | None:
        return await asyncio.to_thread(self._docker.inspect_training_image, image_ref)

    async def pull_image(self, req: ImagePullRequest) -> ImagePullResponse:
        ok, err = await asyncio.to_thread(self._docker.pull_image, req.image_ref)
        if not ok:
            raise RuntimeError(f"Master image pull failed for {req.image_ref}: {err}")
        actual = get_local_image_digest(req.image_ref) or ""
        matched = actual == req.expected_digest or req.expected_digest in ("", "any")
        return ImagePullResponse(image_ref=req.image_ref, actual_digest=actual, matched=matched)

    async def sync_pull(self, req: SyncPullRequest) -> SyncStatus:
        return await asyncio.to_thread(self._rsync.pull_sync, req)

    async def plan_dataset_view(self, req: PrepareDatasetViewRequest) -> DatasetViewResult:
        ds_dir = self._config.paths.dataset_root / req.dataset_id
        return await asyncio.to_thread(build_diffsynth_sharded_csv_view, ds_dir, req.num_shards)

    async def prepare_dataset_view(self, req: PrepareDatasetViewRequest) -> PrepareDatasetViewResponse:
        res = await self.plan_dataset_view(req)
        return PrepareDatasetViewResponse(
            dataset_id=req.dataset_id,
            sample_count=res.sample_count,
            csv_sha256=res.csv_sha256,
        )

    async def inspect_precache_shard(self, req: PrecacheShardRequest) -> PrecacheShardStatus:
        return await asyncio.to_thread(inspect_precache_shard, self._config.paths.cache_root, req)

    async def inspect_training_assets(self, req: TrainingAssetsRequest) -> TrainingAssetsStatus:
        return await asyncio.to_thread(inspect_training_assets, self._config.paths, req)

    async def start_container(self, req: ContainerStartRequest) -> str:
        docker_spec = req.docker_spec
        if docker_spec.pass_infiniband or "NCCL_SOCKET_IFNAME" in docker_spec.env:
            docker_spec = docker_spec.model_copy(
                update={"env": {**docker_spec.env, **resolve_node_local_nccl_env(self._config)}}
            )
        return await asyncio.to_thread(self._docker.start, docker_spec, req.run_token)

    async def container_status(self, container_id: str) -> ContainerStatus:
        return await asyncio.to_thread(self._docker.inspect_status, container_id)

    async def stop_container(self, container_id: str, req: ContainerStopRequest) -> ContainerStatus:
        return await asyncio.to_thread(self._docker.stop, container_id, timeout_sec=req.timeout_sec, reason=req.reason)

    async def cleanup_containers(self, req: ContainerCleanupRequest) -> list[str]:
        return self._docker.cleanup_zombies(set(req.active_run_tokens), target_run_token=req.run_token)

    async def delete_cache(self, cache_id: str, cache_type: str = "train_feature") -> NodeCacheDeleteResult:
        base_root = self._config.paths.val_cache_root if cache_type == "val_prompt" else self._config.paths.cache_root
        try:
            existed, freed = await asyncio.to_thread(delete_cache_directory, base_root, cache_id)
            return NodeCacheDeleteResult(node_id=self.node_id, ok=True, existed=existed, freed_bytes=freed)
        except Exception as exc:  # noqa: BLE001
            return NodeCacheDeleteResult(node_id=self.node_id, ok=False, error=str(exc))

    async def delete_job_artifacts(self, job_id: str) -> NodeCacheDeleteResult:
        try:
            existed, freed = await asyncio.to_thread(
                delete_managed_directory, self._config.paths.jobs_root, job_id, protect_checkpoints=True
            )
            return NodeCacheDeleteResult(node_id=self.node_id, ok=True, existed=existed, freed_bytes=freed)
        except Exception as exc:  # noqa: BLE001
            return NodeCacheDeleteResult(node_id=self.node_id, ok=False, error=str(exc))

    async def delete_image(self, image_ref: str, expected_digest: str = "") -> NodeImageDeleteResult:
        try:
            ok, existed, detail = await asyncio.to_thread(self._docker.remove_image, image_ref, expected_digest)
            return NodeImageDeleteResult(
                node_id=self.node_id,
                ok=ok,
                existed=existed,
                detail=detail if ok else "",
                error=None if ok else detail,
            )
        except Exception as exc:  # noqa: BLE001
            return NodeImageDeleteResult(node_id=self.node_id, ok=False, error=str(exc))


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

    async def inspect_training_image(self, image_ref: str) -> TrainingImageInfo | None:
        req = ImageInspectRequest(image_ref=image_ref)
        data = await self._post("/worker/v1/images/inspect?profiles=true&batch_labels=true", req.model_dump(), timeout=4.0)
        return TrainingImageInfo.model_validate(data) if data is not None else None

    async def pull_image(self, req: ImagePullRequest) -> ImagePullResponse:
        data = await self._post("/worker/v1/images/pull", req.model_dump(), timeout=1800.0)
        return ImagePullResponse.model_validate(data)

    async def verify_generation_inputs(self, body: dict) -> None:
        result = await self._post("/worker/v1/generation/inputs", body, timeout=180.0)
        if not result.get("verified"):
            raise RuntimeError(f"Generation inputs rejected on {self.node_id}")

    async def register_round(self, plan: dict) -> None:
        result = await self._post("/worker/v1/generation/rounds", plan, timeout=90.0)
        if not result.get("registered"):
            raise RuntimeError(f"Generation round rejected on {self.node_id}")

    async def release_generation_inputs(self, run_token: str) -> None:
        await self._post("/worker/v1/generation/finish", {"run_token": run_token})

    async def sync_pull(self, req: SyncPullRequest) -> SyncStatus:
        data = await self._post("/worker/v1/sync/pull", req.model_dump(), timeout=3600.0)
        return SyncStatus.model_validate(data)

    async def prepare_dataset_view(self, req: PrepareDatasetViewRequest) -> PrepareDatasetViewResponse:
        # Older prepare-view handlers extract the full dataset on the host.
        try:
            data = await self._post("/worker/v1/datasets/plan-shards", req.model_dump(), timeout=600.0)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                raise RuntimeError(f"Update train-agent on {self.node_id} to support tar shard planning") from exc
            raise
        return PrepareDatasetViewResponse.model_validate(data)

    async def inspect_precache_shard(self, req: PrecacheShardRequest) -> PrecacheShardStatus:
        data = await self._post(
            "/worker/v1/precache/inspect-shard", req.model_dump(exclude_none=True), timeout=1800.0 if req.verify else 30.0
        )
        return PrecacheShardStatus.model_validate(data)

    async def inspect_training_assets(self, req: TrainingAssetsRequest) -> TrainingAssetsStatus:
        data = await self._post("/worker/v1/training/inspect-assets", req.model_dump(exclude_defaults=True), timeout=1800.0)
        return TrainingAssetsStatus.model_validate(data)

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

    async def delete_cache(self, cache_id: str, cache_type: str = "train_feature") -> NodeCacheDeleteResult:
        try:
            async with httpx.AsyncClient(timeout=90.0) as client:
                resp = await client.delete(
                    f"{self._base_url}/worker/v1/caches/{cache_id}",
                    params={"cache_type": cache_type},
                    headers=self._headers,
                )
                resp.raise_for_status()
                return NodeCacheDeleteResult.model_validate(resp.json())
        except Exception as exc:  # noqa: BLE001
            return NodeCacheDeleteResult(node_id=self.node_id, ok=False, error=str(exc))

    async def delete_job_artifacts(self, job_id: str) -> NodeCacheDeleteResult:
        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                resp = await client.delete(
                    f"{self._base_url}/worker/v1/jobs/{job_id}/artifacts",
                    headers=self._headers,
                )
                resp.raise_for_status()
                return NodeCacheDeleteResult.model_validate(resp.json())
        except Exception as exc:  # noqa: BLE001
            return NodeCacheDeleteResult(node_id=self.node_id, ok=False, error=str(exc))

    async def delete_image(self, image_ref: str, expected_digest: str = "") -> NodeImageDeleteResult:
        try:
            req = WorkerImageRemoveRequest(image_ref=image_ref, expected_digest=expected_digest)
            data = await self._post("/worker/v1/images/remove", req.model_dump(exclude_defaults=True), timeout=140.0)
            return NodeImageDeleteResult.model_validate(data)
        except Exception as exc:  # noqa: BLE001
            return NodeImageDeleteResult(node_id=self.node_id, ok=False, error=str(exc))
