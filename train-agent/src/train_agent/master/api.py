from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from hmac import compare_digest

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import StreamingResponse

from ..config import AgentConfig
from ..docker_runner import DockerRunner
from ..models import (
    EvalJobSpec,
    HeartbeatResponse,
    ImageDeleteRequest,
    PrecacheJobSpec,
    ResumeJobRequest,
    TrainJobSpec,
    WorkerHeartbeat,
)
from ..plugins.backend_base import BackendValidationError
from ..plugins.registry import PluginRegistry
from ..sync import RsyncManager
from .orchestrator import JobOrchestrator
from .watchdog import ClusterWatchdog


def _secret_eq(actual: str, expected: str) -> bool:
    return compare_digest(actual.encode("utf-8"), expected.encode("utf-8"))


def create_master_app(
    config: AgentConfig,
    *,
    registry: PluginRegistry | None = None,
    docker: DockerRunner | None = None,
    rsync: RsyncManager | None = None,
    enable_watchdog: bool = True,
) -> FastAPI:
    plugin_registry = registry or PluginRegistry.default()
    orchestrator = JobOrchestrator(config, plugin_registry, docker=docker, rsync=rsync)
    watchdog = ClusterWatchdog(orchestrator)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.config = config
        app.state.orchestrator = orchestrator
        app.state.registry = plugin_registry
        app.state.watchdog = watchdog
        if enable_watchdog:
            watchdog.start()
        try:
            yield
        finally:
            if enable_watchdog:
                await watchdog.stop()

    app = FastAPI(title="DGX Spark Train Agent (Master)", version="0.1.0", lifespan=lifespan)

    def require_server_token(authorization: str = Header(default="")) -> None:
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() != "bearer" or not _secret_eq(token, config.auth.server_token):
            raise HTTPException(401, "Invalid server bearer token")

    def require_cluster_secret(x_cluster_secret: str = Header(default="", alias="X-Cluster-Secret")) -> None:
        if not _secret_eq(x_cluster_secret, config.auth.cluster_secret):
            raise HTTPException(401, "Invalid cluster secret")

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "role": "master", "node_id": config.node_id}

    # --- Link A: Labeling Server <-> Master Agent ---

    @app.get("/api/v1/cluster/status", dependencies=[Depends(require_server_token)])
    async def cluster_status() -> dict:
        return orchestrator.get_cluster_status()

    @app.get("/api/v1/plugins", dependencies=[Depends(require_server_token)])
    async def plugins_discovery() -> dict:
        return plugin_registry.to_discovery_payload()

    @app.get("/api/v1/models", dependencies=[Depends(require_server_token)])
    async def models_inventory() -> dict:
        return {"items": orchestrator.list_models_inventory()}

    @app.post("/api/v1/images/delete", dependencies=[Depends(require_server_token)])
    async def delete_image(body: ImageDeleteRequest) -> dict:
        try:
            res = await orchestrator.delete_image(body)
            return res.model_dump()
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.delete("/api/v1/caches/{cache_id}", dependencies=[Depends(require_server_token)])
    async def delete_cache(
        cache_id: str,
        cache_type: str = "train_feature",
        target_nodes: str = "",
    ) -> dict:
        nodes = [n.strip() for n in target_nodes.split(",") if n.strip()]
        try:
            res = await orchestrator.delete_cache(cache_id, cache_type=cache_type, target_nodes=nodes)
            return res.model_dump()
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/v1/precache-jobs", status_code=202, dependencies=[Depends(require_server_token)])
    async def create_precache_job(spec: PrecacheJobSpec) -> dict:
        try:
            state = await orchestrator.submit_precache_job(spec)
            return state.to_public_dict()
        except (KeyError, BackendValidationError) as exc:
            raise HTTPException(400, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/v1/eval-jobs", status_code=202, dependencies=[Depends(require_server_token)])
    async def create_eval_job(spec: EvalJobSpec) -> dict:
        try:
            state = await orchestrator.submit_eval_job(spec)
            return state.to_public_dict()
        except (KeyError, BackendValidationError) as exc:
            raise HTTPException(400, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/v1/train-jobs", status_code=202, dependencies=[Depends(require_server_token)])
    async def create_train_job(spec: TrainJobSpec) -> dict:
        try:
            state = await orchestrator.submit_train_job(spec)
            return state.to_public_dict()
        except (KeyError, BackendValidationError) as exc:
            raise HTTPException(400, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/v1/precache-jobs/{job_id}/pause", status_code=202, dependencies=[Depends(require_server_token)])
    async def pause_precache_job(job_id: str) -> dict:
        try:
            return orchestrator.pause_precache_job(job_id).to_public_dict()
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/v1/precache-jobs/{job_id}/resume", status_code=202, dependencies=[Depends(require_server_token)])
    async def resume_precache_job(job_id: str) -> dict:
        try:
            state = await orchestrator.resume_precache_job(job_id)
            return state.to_public_dict()
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/v1/jobs/{job_id}", dependencies=[Depends(require_server_token)])
    async def get_job(job_id: str) -> dict:
        state = await orchestrator.get_job_snapshot(job_id)
        if state is None:
            raise HTTPException(404, f"Job {job_id} not found")
        return state

    @app.delete("/api/v1/jobs/{job_id}", dependencies=[Depends(require_server_token)])
    async def delete_job(job_id: str, target_nodes: str = "") -> dict:
        nodes = [n.strip() for n in target_nodes.split(",") if n.strip()]
        try:
            res = await orchestrator.delete_job(job_id, target_nodes=nodes)
            return res.model_dump()
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/v1/jobs/{job_id}/cancel", dependencies=[Depends(require_server_token)])
    async def cancel_job(job_id: str) -> dict:
        try:
            state = await orchestrator.cancel_job(job_id)
            return state.to_public_dict()
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.post("/api/v1/jobs/{job_id}/resume", status_code=202, dependencies=[Depends(require_server_token)])
    async def resume_job(job_id: str, body: ResumeJobRequest) -> dict:
        try:
            state = await orchestrator.resume_train_job(job_id, body)
            return state.to_public_dict()
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(400, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/v1/jobs/{job_id}/stream", dependencies=[Depends(require_server_token)])
    async def stream_job_events(job_id: str, request: Request) -> StreamingResponse:
        queue = orchestrator.subscribe_sse(job_id)

        async def event_generator():
            try:
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        evt = await asyncio.wait_for(queue.get(), timeout=15.0)
                        yield f"event: {evt['type']}\ndata: {json.dumps(evt, ensure_ascii=False)}\n\n"
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
            finally:
                orchestrator.unsubscribe_sse(job_id, queue)

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    # --- Link B: Worker -> Master Heartbeat & Lease Renewal ---

    @app.post("/internal/v1/nodes/heartbeat", dependencies=[Depends(require_cluster_secret)])
    async def worker_heartbeat(body: WorkerHeartbeat) -> HeartbeatResponse:
        lease = orchestrator.record_worker_heartbeat(body)
        return HeartbeatResponse(lease=lease)

    return app
