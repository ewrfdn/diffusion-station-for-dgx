from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from hmac import compare_digest

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import StreamingResponse

from .. import __version__
from ..config import AgentConfig
from ..docker_runner import DockerRunner
from ..generation_transfer import MAX_RESULT_BYTES, InactiveGeneration
from ..models import (
    BatchSizeRequest,
    EvalJobSpec,
    GenerationImageRequest,
    HeartbeatResponse,
    ImageDeleteRequest,
    PrecacheImageRequest,
    PrecacheJobSpec,
    ResumeJobRequest,
    TrainJobSpec,
    WorkerHeartbeat,
)
from ..plugins.backend_base import BackendValidationError
from ..plugins.registry import PluginRegistry
from ..sync import RsyncManager
from .orchestrator import JobOrchestrator
from .registry_gc import MaintenanceError
from .registry_verify import VerifyRequest, verify_images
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
        orchestrator.resume_generation_monitors()
        await orchestrator.generation_transfer.start()
        if enable_watchdog:
            watchdog.start()
        try:
            yield
        finally:
            if enable_watchdog:
                await watchdog.stop()
            await orchestrator.generation_transfer.close()
            await orchestrator.registry_gc.close()

    app = FastAPI(title="DGX Spark Train Agent (Master)", version=__version__, lifespan=lifespan)

    def require_server_token(authorization: str = Header(default="")) -> None:
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() != "bearer" or not _secret_eq(token, config.auth.server_token):
            raise HTTPException(401, "Invalid server bearer token")

    def require_cluster_secret(x_cluster_secret: str = Header(default="", alias="X-Cluster-Secret")) -> None:
        if not config.auth.cluster_secret or not _secret_eq(x_cluster_secret, config.auth.cluster_secret):
            raise HTTPException(401, "Invalid cluster secret")

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "role": "master", "node_id": config.node_id}

    # --- Link A: Labeling Server <-> Master Agent ---

    @app.get("/api/v1/cluster/status", dependencies=[Depends(require_server_token)])
    async def cluster_status() -> dict:
        return await orchestrator.get_cluster_status()

    @app.get("/api/v1/plugins", dependencies=[Depends(require_server_token)])
    async def plugins_discovery() -> dict:
        return plugin_registry.to_discovery_payload()

    @app.post("/api/v1/training/batch-sizes", dependencies=[Depends(require_server_token)])
    async def batch_sizes(body: BatchSizeRequest) -> dict:
        result = await orchestrator.training_batch_sizes(body)
        return result.model_dump(exclude={"encoder_image_digest"} if result.encoder_image_digest is None else set())

    @app.post("/api/v1/images/check-precache", dependencies=[Depends(require_server_token)])
    async def check_precache_image(body: PrecacheImageRequest) -> dict[str, str]:
        try:
            encoder = await orchestrator.check_precache_image(body)
        except (KeyError, ValueError, RuntimeError, OSError, httpx.HTTPError) as exc:
            raise HTTPException(409, str(exc)) from exc
        result = {"image_digest": body.expected_digest, "model_profile_id": body.model_profile_id, "task": body.task}
        if encoder is not None:
            result["encoder_image_digest"] = encoder
        return result

    @app.post("/api/v1/images/check-generation", dependencies=[Depends(require_server_token)])
    async def check_generation_image(body: GenerationImageRequest) -> dict[str, str]:
        try:
            digest = await orchestrator.check_generation_image(body)
        except (KeyError, ValueError, RuntimeError, OSError, httpx.HTTPError) as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"image_digest": body.expected_digest, "model_profile_id": body.model_profile_id,
                "task": body.task, "encoder_image_digest": digest}

    @app.get("/api/v1/models", dependencies=[Depends(require_server_token)])
    async def models_inventory() -> dict:
        return {"items": await orchestrator.list_models_inventory()}

    def require_nuc() -> None:
        if config.network.registry_mode != "nuc":
            raise HTTPException(409, "当前仓库未启用 NUC 管理")

    @app.post("/api/v1/images/verify", dependencies=[Depends(require_server_token), Depends(require_nuc)])
    async def verify(body: VerifyRequest) -> dict:
        try:
            return await verify_images(orchestrator, body)
        except MaintenanceError as exc:
            raise HTTPException(exc.status, str(exc)) from None

    @app.post("/api/v1/images/gc/{action}", dependencies=[Depends(require_server_token), Depends(require_nuc)])
    async def registry_gc(action: str, request: Request) -> dict:
        # Don't let the framework return credentials as part of a validation error.
        try:
            body = await request.json()
        except ValueError:
            body = None
        keys = {"password"} if action == "preview" else {"preview", "confirm"}
        if (action not in ("preview", "collect") or not isinstance(body, dict) or set(body) != keys
                or not all(isinstance(v, str) and 1 <= len(v) <= 128 for v in body.values())):
            raise HTTPException(400, "仓库维护参数无效")
        try:
            async with orchestrator.registry_maintenance():
                if action == "preview":
                    return await orchestrator.registry_gc.preview(body["password"])
                return await orchestrator.registry_gc.collect(body["preview"], body["confirm"])
        except MaintenanceError as exc:
            raise HTTPException(exc.status, str(exc)) from None
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from None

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
        except BackendValidationError as exc:
            raise HTTPException(422, str(exc)) from exc
        except (KeyError, ValueError, OSError, httpx.HTTPError) as exc:
            raise HTTPException(400, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/v1/train-jobs", status_code=202, dependencies=[Depends(require_server_token)])
    async def create_train_job(spec: TrainJobSpec) -> dict:
        try:
            state = await orchestrator.submit_train_job(spec)
            return state.to_public_dict()
        except (KeyError, FileNotFoundError, ValueError) as exc:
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
                    except TimeoutError:
                        yield ": keepalive\n\n"
            finally:
                orchestrator.unsubscribe_sse(job_id, queue)

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    # --- Link B: Worker -> Master Heartbeat & Lease Renewal ---

    @app.post("/internal/v1/nodes/heartbeat", dependencies=[Depends(require_cluster_secret)])
    async def worker_heartbeat(body: WorkerHeartbeat) -> HeartbeatResponse:
        lease = orchestrator.record_worker_heartbeat(body)
        return HeartbeatResponse(lease=lease)

    delivery_path = "/internal/v1/generation/rounds/{round_id}/images/{generated_image_id}/attempts/{retry_count}"

    @app.get(delivery_path, dependencies=[Depends(require_cluster_secret)])
    @app.put(delivery_path, dependencies=[Depends(require_cluster_secret)])
    async def receive_generation(
        round_id: str, generated_image_id: str, retry_count: int, request: Request,
        x_node_id: str = Header(), x_run_token: str = Header(),
    ) -> dict:
        if not x_node_id or x_node_id == config.node_id or not x_run_token:
            raise HTTPException(403, "Invalid generation sender")
        media_type = request.headers.get("content-type", "").split(";")[0]
        try:
            async with asyncio.timeout(90):
                if request.method == "GET":
                    return await orchestrator.generation_transfer.delivery_state(
                        x_node_id, x_run_token, round_id, generated_image_id, retry_count,
                    )
                stream = None
                if media_type == "image/png":
                    raw = request.headers.get("x-generation-result", "")
                    if len(raw) > MAX_RESULT_BYTES:
                        raise HTTPException(413, "Oversized generation metadata")
                    data = json.loads(raw)
                    stream = request.stream()
                elif media_type == "application/json":
                    body = bytearray()
                    async for chunk in request.stream():
                        if len(body) + len(chunk) > MAX_RESULT_BYTES:
                            raise HTTPException(413, "Oversized generation error")
                        body.extend(chunk)
                    data = json.loads(body)
                else:
                    raise HTTPException(415, "Expected image/png or application/json")
                if (not isinstance(data, dict) or data.get("round_id") != round_id
                        or data.get("generated_image_id") != generated_image_id
                        or data.get("retry_count") != retry_count
                        or (stream is not None and data.get("status") != "succeeded")):
                    raise HTTPException(400, "Generation result does not match request")
                return await orchestrator.generation_transfer.receive(x_node_id, x_run_token, data, stream)
        except InactiveGeneration as exc:
            raise HTTPException(410, "Generation attempt is no longer active") from exc
        except (TypeError, ValueError, FileNotFoundError) as exc:
            raise HTTPException(409, "Invalid or conflicting generation result") from exc
        except (OSError, httpx.HTTPError) as exc:
            raise HTTPException(503, "Generation delivery unavailable") from exc

    return app
