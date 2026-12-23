from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from hmac import compare_digest

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException

from .. import __version__
from ..config import AgentConfig
from ..docker_runner import DockerRunner
from ..generation_inputs import prepare_round, release_inputs, verify_inputs
from ..generation_transfer import GenerationTransfer
from ..models import (
    ActiveTaskState,
    ContainerCleanupRequest,
    ContainerStartRequest,
    ContainerStatus,
    ContainerStopRequest,
    HeartbeatResponse,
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
    WorkerHeartbeat,
    WorkerImageRemoveRequest,
)
from ..plugins.dataset_views import build_diffsynth_sharded_csv_view
from ..precache import inspect_precache_shard
from ..preflight import run_preflight
from ..sync import RsyncManager, delete_cache_directory, delete_managed_directory
from ..telemetry import (
    collect_hardware_telemetry,
    collect_inventory,
    get_local_image_digest,
    resolve_node_local_nccl_env,
)
from ..training_assets import inspect_training_assets

logger = logging.getLogger("train_agent.worker")


def _secret_eq(actual: str, expected: str) -> bool:
    return compare_digest(actual.encode("utf-8"), expected.encode("utf-8"))


@dataclass
class LocalLease:
    run_token: str
    container_id: str | None
    expires_at_monotonic: float


class WorkerRuntime:
    """Holds single-GPU Worker lease and executes local anti-split-brain TTL self-stop."""

    def __init__(
        self,
        config: AgentConfig,
        docker: DockerRunner | None = None,
        rsync: RsyncManager | None = None,
    ) -> None:
        self.config = config
        self.docker = docker or DockerRunner()
        self.rsync = rsync or RsyncManager()
        self.generation_transfer = GenerationTransfer(config)
        self.lease: LocalLease | None = None
        self._lock = asyncio.Lock()

    async def acquire_and_start_container(self, req: ContainerStartRequest) -> str:
        async with self._lock:
            if self.lease is not None:
                # Re-check whether the old container already exited
                if self.lease.container_id:
                    st = await asyncio.to_thread(self.docker.inspect_status, self.lease.container_id)
                    if st.state in ("exited", "missing"):
                        self.lease = None
                if self.lease is not None and self.lease.run_token != req.run_token:
                    raise HTTPException(
                        409,
                        f"Worker holds active GPU lease for {self.lease.run_token}; rejecting {req.run_token}",
                    )

            docker_spec = req.docker_spec
            if docker_spec.pass_infiniband or "NCCL_SOCKET_IFNAME" in docker_spec.env:
                docker_spec = docker_spec.model_copy(
                    update={"env": {**docker_spec.env, **resolve_node_local_nccl_env(self.config)}}
                )
            cid = await asyncio.to_thread(self.docker.start, docker_spec, req.run_token)
            self.lease = LocalLease(
                run_token=req.run_token,
                container_id=cid,
                expires_at_monotonic=time.monotonic() + self.config.limits.worker_lease_ttl_sec,
            )
            return cid

    async def stop_container(self, container_id: str, req: ContainerStopRequest) -> ContainerStatus:
        async with self._lock:
            status = await asyncio.to_thread(
                self.docker.stop, container_id, timeout_sec=req.timeout_sec, reason=req.reason
            )
            if self.lease and (self.lease.container_id == container_id or self.lease.run_token == req.run_token):
                self.generation_transfer.finish_writer(self.lease.run_token)
                self.lease = None
            return status

    async def release_generation_inputs(self, run_token: str) -> None:
        async with self._lock:
            if self.lease and self.lease.run_token == run_token:
                cid = self.lease.container_id
                if not cid or (await asyncio.to_thread(self.docker.inspect_status, cid)).state not in ("exited", "missing"):
                    raise HTTPException(409, "Generation inputs still in use")
            await asyncio.to_thread(release_inputs, self.config, run_token)
            self.generation_transfer.finish_writer(run_token)

    async def apply_heartbeat_response(self, resp: HeartbeatResponse) -> None:
        # No lease exists during a slow docker start. Don't stall the heartbeat on its lock.
        if self.lease is None:
            return
        async with self._lock:
            if self.lease is None:
                return
            directive = resp.lease
            if directive.action == "renew" and directive.run_token == self.lease.run_token:
                ttl = directive.lease_ttl_sec or self.config.limits.worker_lease_ttl_sec
                self.lease.expires_at_monotonic = time.monotonic() + ttl
            elif directive.action == "abort" and (
                directive.run_token is None or directive.run_token == self.lease.run_token
            ):
                logger.warning("Received lease abort for %s; stopping local container", self.lease.run_token)
                if self.lease.container_id:
                    await asyncio.to_thread(
                        self.docker.stop, self.lease.container_id, timeout_sec=10, reason="lease_expired"
                    )
                self.generation_transfer.finish_writer(self.lease.run_token)
                self.lease = None

    async def check_local_lease_expiry(self) -> bool:
        """Stop local container autonomously if Master fails to renew within worker_lease_ttl_sec (45s)."""
        if self.lease is None:
            return False
        async with self._lock:
            if self.lease is None:
                return False
            if time.monotonic() <= self.lease.expires_at_monotonic:
                return False
            logger.error(
                "Local Worker lease expired for %s (>%ss without Master renewal); self-stopping container",
                self.lease.run_token,
                self.config.limits.worker_lease_ttl_sec,
            )
            if self.lease.container_id:
                await asyncio.to_thread(self.docker.stop, self.lease.container_id, timeout_sec=10, reason="lease_expired")
            self.generation_transfer.finish_writer(self.lease.run_token)
            self.lease = None
            return True

    def build_heartbeat(self) -> WorkerHeartbeat:
        active_task: ActiveTaskState | None = None
        lease = self.lease
        if lease is not None:
            state = "running"
            if lease.container_id:
                st = self.docker.inspect_status(lease.container_id)
                if st.state in ("exited", "missing"):
                    state = "exited"
            active_task = ActiveTaskState(
                run_token=lease.run_token,
                container_id=lease.container_id,
                state=state,  # type: ignore[arg-type]
            )
        return WorkerHeartbeat(
            node_id=self.config.node_id,
            agent_version=__version__,
            rdma_ip=self.config.network.rdma_ip,
            rdma_ifname=self.config.network.rdma_ifname,
            worker_api_url=f"http://{self.config.network.worker_listen}",
            rsync_port=self.config.network.rsync_port,
            hardware=collect_hardware_telemetry(self.config),
            inventory=collect_inventory(self.config),
            active_task=active_task,
        )


def create_worker_app(
    config: AgentConfig,
    *,
    docker: DockerRunner | None = None,
    rsync: RsyncManager | None = None,
    enable_heartbeat_loop: bool = True,
) -> FastAPI:
    runtime = WorkerRuntime(config, docker=docker, rsync=rsync)
    generation_lock = asyncio.Lock()

    async def _heartbeat_loop(stop_event: asyncio.Event) -> None:
        headers = {
            "X-Cluster-Secret": config.auth.cluster_secret,
            "X-Node-Id": config.node_id,
        }
        while not stop_event.is_set():
            try:
                hb = await asyncio.to_thread(runtime.build_heartbeat)
                async with httpx.AsyncClient(timeout=10.0) as client:
                    resp = await client.post(
                        f"{config.network.master_url}/internal/v1/nodes/heartbeat",
                        json=hb.model_dump(),
                        headers=headers,
                    )
                    if resp.status_code == 200:
                        await runtime.apply_heartbeat_response(HeartbeatResponse.model_validate(resp.json()))
            except Exception as exc:  # noqa: BLE001
                logger.warning("Worker heartbeat to Master failed: %s", exc)

            await runtime.check_local_lease_expiry()
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=config.limits.heartbeat_interval_sec)
            except TimeoutError:
                continue

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.config = config
        app.state.runtime = runtime
        await runtime.generation_transfer.start()
        stop_event = asyncio.Event()
        task: asyncio.Task[None] | None = None
        if enable_heartbeat_loop:
            task = asyncio.create_task(_heartbeat_loop(stop_event), name="worker-heartbeat")
        try:
            yield
        finally:
            stop_event.set()
            await runtime.generation_transfer.close()
            if task is not None:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

    app = FastAPI(title="DGX Spark Train Agent (Worker)", version=__version__, lifespan=lifespan)

    def require_cluster_secret(x_cluster_secret: str = Header(default="", alias="X-Cluster-Secret")) -> None:
        if not config.auth.cluster_secret or not _secret_eq(x_cluster_secret, config.auth.cluster_secret):
            raise HTTPException(401, "Invalid cluster secret")

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "role": "worker", "node_id": config.node_id}

    @app.post("/worker/v1/preflight", dependencies=[Depends(require_cluster_secret)])
    async def preflight(req: PreflightRequest) -> PreflightResponse:
        return await asyncio.to_thread(run_preflight, config, req)

    @app.post("/worker/v1/images/inspect", dependencies=[Depends(require_cluster_secret)],
              response_model_exclude_unset=True)
    async def inspect_image(
        req: ImageInspectRequest, profiles: bool = False, batch_labels: bool = False
    ) -> TrainingImageInfo | None:
        image = await asyncio.to_thread(runtime.docker.inspect_training_image, req.image_ref)
        if image is not None and not (profiles and batch_labels):
            # Old Masters forbid unknown fields, even when they support profile labels.
            exclude = {"qwen_image_21_micro_batch_sizes"}
            if not profiles:
                exclude.update({"model_profiles", "profile_tasks"})
            return TrainingImageInfo.model_validate(image.model_dump(exclude=exclude))
        return image

    @app.post("/worker/v1/images/pull", dependencies=[Depends(require_cluster_secret)])
    async def pull_image(req: ImagePullRequest) -> ImagePullResponse:
        ok, err = await asyncio.to_thread(runtime.docker.pull_image, req.image_ref)
        if not ok:
            raise HTTPException(502, f"docker pull failed: {err}")
        actual = await asyncio.to_thread(get_local_image_digest, req.image_ref) or ""
        matched = actual == req.expected_digest or req.expected_digest in ("", "any")
        return ImagePullResponse(image_ref=req.image_ref, actual_digest=actual, matched=matched)

    @app.post("/worker/v1/images/remove", dependencies=[Depends(require_cluster_secret)])
    async def remove_image(req: WorkerImageRemoveRequest) -> NodeImageDeleteResult:
        image_ref = req.image_ref.strip()
        if not image_ref:
            raise HTTPException(400, "image_ref must not be empty")
        try:
            ok, existed, detail = await asyncio.to_thread(runtime.docker.remove_image, image_ref, req.expected_digest)
            return NodeImageDeleteResult(
                node_id=config.node_id,
                ok=ok,
                existed=existed,
                detail=detail if ok else "",
                error=None if ok else detail,
            )
        except Exception as exc:  # noqa: BLE001
            return NodeImageDeleteResult(node_id=config.node_id, ok=False, error=str(exc))

    @app.post("/worker/v1/sync/pull", dependencies=[Depends(require_cluster_secret)])
    async def sync_pull(req: SyncPullRequest) -> SyncStatus:
        return await asyncio.to_thread(runtime.rsync.pull_sync, req)

    @app.post("/worker/v1/generation/inputs", dependencies=[Depends(require_cluster_secret)])
    async def verify_generation_inputs(body: dict) -> dict:
        try:
            async with generation_lock:
                await asyncio.to_thread(verify_inputs, config, body)
            return {"verified": True}
        except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
            raise HTTPException(400, "Invalid generation inputs") from exc

    @app.post("/worker/v1/generation/rounds", dependencies=[Depends(require_cluster_secret)])
    async def register_generation_round(body: dict) -> dict:
        try:
            async with generation_lock:
                plan = runtime.generation_transfer.register_worker(body)
                await asyncio.to_thread(prepare_round, config, body)
                runtime.generation_transfer.watch(plan)
            return {"registered": True}
        except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
            raise HTTPException(400, "Invalid generation round") from exc

    @app.post("/worker/v1/generation/finish", dependencies=[Depends(require_cluster_secret)])
    async def finish_generation(body: dict) -> dict:
        if not isinstance(body.get("run_token"), str) or not body["run_token"]:
            raise HTTPException(400, "Missing generation run token")
        try:
            async with generation_lock:
                await runtime.release_generation_inputs(body["run_token"])
            return {"released": True}
        except (OSError, ValueError) as exc:
            raise HTTPException(400, "Cannot release generation inputs") from exc

    @app.post("/worker/v1/datasets/plan-shards", dependencies=[Depends(require_cluster_secret)])
    async def prepare_dataset_view(req: PrepareDatasetViewRequest) -> PrepareDatasetViewResponse:
        ds_dir = config.paths.dataset_root / req.dataset_id
        res = await asyncio.to_thread(build_diffsynth_sharded_csv_view, ds_dir, req.num_shards)
        return PrepareDatasetViewResponse(
            dataset_id=req.dataset_id,
            sample_count=res.sample_count,
            csv_sha256=res.csv_sha256,
        )

    @app.get("/worker/v1/sync/{sync_id}", dependencies=[Depends(require_cluster_secret)])
    async def get_sync_status(sync_id: str) -> SyncStatus:
        status = runtime.rsync.get_status(sync_id)
        if status is None:
            raise HTTPException(404, f"Sync {sync_id} not found")
        return status

    @app.post("/worker/v1/training/inspect-assets", dependencies=[Depends(require_cluster_secret)])
    async def inspect_assets(req: TrainingAssetsRequest) -> TrainingAssetsStatus:
        return await asyncio.to_thread(inspect_training_assets, config.paths, req)

    @app.post("/worker/v1/precache/inspect-shard", dependencies=[Depends(require_cluster_secret)])
    async def inspect_shard(req: PrecacheShardRequest) -> PrecacheShardStatus:
        try:
            return await asyncio.to_thread(inspect_precache_shard, config.paths.cache_root, req)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/worker/v1/containers/start", dependencies=[Depends(require_cluster_secret)])
    async def start_container(req: ContainerStartRequest) -> dict[str, str]:
        cid = await runtime.acquire_and_start_container(req)
        return {"container_id": cid, "run_token": req.run_token}

    @app.get("/worker/v1/containers/{container_id}/status", dependencies=[Depends(require_cluster_secret)])
    async def container_status(container_id: str) -> ContainerStatus:
        return await asyncio.to_thread(runtime.docker.inspect_status, container_id)

    @app.post("/worker/v1/containers/{container_id}/stop", dependencies=[Depends(require_cluster_secret)])
    async def stop_container(container_id: str, req: ContainerStopRequest) -> ContainerStatus:
        return await runtime.stop_container(container_id, req)

    @app.post("/worker/v1/containers/cleanup", dependencies=[Depends(require_cluster_secret)])
    async def cleanup_containers(req: ContainerCleanupRequest) -> dict[str, list[str]]:
        removed = await asyncio.to_thread(
            runtime.docker.cleanup_zombies, set(req.active_run_tokens), target_run_token=req.run_token,
        )
        return {"removed": removed}

    @app.delete("/worker/v1/caches/{cache_id}", dependencies=[Depends(require_cluster_secret)])
    async def delete_cache(cache_id: str, cache_type: str = "train_feature") -> NodeCacheDeleteResult:
        base_root = config.paths.val_cache_root if cache_type == "val_prompt" else config.paths.cache_root
        try:
            existed, freed = await asyncio.to_thread(delete_cache_directory, base_root, cache_id)
            return NodeCacheDeleteResult(node_id=config.node_id, ok=True, existed=existed, freed_bytes=freed)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            return NodeCacheDeleteResult(node_id=config.node_id, ok=False, error=str(exc))

    @app.delete("/worker/v1/jobs/{job_id}/artifacts", dependencies=[Depends(require_cluster_secret)])
    async def delete_job_artifacts(job_id: str) -> NodeCacheDeleteResult:
        try:
            existed, freed = await asyncio.to_thread(
                delete_managed_directory, config.paths.jobs_root, job_id, protect_checkpoints=True
            )
            return NodeCacheDeleteResult(node_id=config.node_id, ok=True, existed=existed, freed_bytes=freed)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            return NodeCacheDeleteResult(node_id=config.node_id, ok=False, error=str(exc))

    return app
