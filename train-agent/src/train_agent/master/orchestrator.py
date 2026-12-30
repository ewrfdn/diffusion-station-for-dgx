from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import shutil
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from .. import __version__
from ..checkpoints import (
    guard_published_checkpoints,
    verify_initial_checkpoint,
    verify_snapshot_files,
)
from ..config import AgentConfig
from ..docker_runner import DockerRunner
from ..generation_transfer import GenerationTransfer
from ..models import (
    BatchSizeRequest,
    BatchSizeResponse,
    CacheDeleteResponse,
    CallbackEvent,
    CallbackEventType,
    ContainerStartRequest,
    ContainerStopRequest,
    EvalJobSpec,
    GenerationImageRequest,
    HardwareTelemetry,
    ImageDeleteRequest,
    ImageDeleteResponse,
    ImagePullRequest,
    JobDeleteResponse,
    LeaseDirective,
    MetricBatchPayload,
    MetricPoint,
    NodeCacheDeleteResult,
    NodeImageDeleteResult,
    NodeInventory,
    NodeMetricsSnapshot,
    PrecacheImageRequest,
    PrecacheJobSpec,
    PrecacheShardRequest,
    PrecacheShardStatus,
    PreflightRequest,
    PrepareDatasetViewRequest,
    ResumeJobRequest,
    SyncPullRequest,
    TrainingAssetsRequest,
    TrainingHyperParams,
    TrainingImageInfo,
    TrainJobSpec,
    WorkerHeartbeat,
    utc_now_iso,
)
from ..plugins.backend_base import (
    BackendValidationError,
    PrecacheContext,
    TrainJobContext,
)
from ..plugins.backends.val_cache import MANIFEST_ID, verify_manifest
from ..plugins.registry import PluginRegistry
from ..registry import delete_from_private_registry
from ..sync import (
    RsyncManager,
    delete_managed_directory,
    evict_lru_caches,
    sha256_file,
    touch_cache_last_used,
    verify_preference_csvs,
)
from ..telemetry import collect_hardware_telemetry, collect_inventory
from ..training_assets import inspect_training_assets
from .evaluation import (
    build_eval_container,
    check_validation_inputs,
    collect_eval_results,
    evaluation_output,
    evaluation_weights,
)
from .generation import (
    GenerationCoordinator,
    evaluation_nodes,
    snapshot_before_training,
    supports_rounds,
    training_baseline,
    uses_training_rounds,
)
from .node_executor import LocalExecutor, NodeExecutor, RemoteWorkerClient
from .precache import (
    EncodingRate,
    shard_size,
    validate_cache_identity,
    validate_precache_inputs,
)
from .preference import prepare_preference, verify_preference_snapshot
from .registry_gc import RegistryGC
from .sample_images import training_sample_payload
from .val_cache import (
    evict_entries,
    plan_embeddings,
    publish_manifest,
    unreferenced_keys,
)

logger = logging.getLogger("train_agent.orchestrator")


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


@dataclass
class WorkerNodeRecord:
    node_id: str
    heartbeat: WorkerHeartbeat
    last_seen_monotonic: float


@dataclass
class ManagedJobState:
    job_id: str
    kind: str  # "precache" | "train" | "eval"
    run_token: str
    status: str  # queued | running | pausing | paused | succeeded | failed | cancelled
    current_stage: str
    target_nodes: list[str]
    spec: dict[str, Any]
    callback_url: str
    callback_token: str = ""
    seq: int = 0
    error_code: str | None = None
    error_detail: str | None = None
    node_containers: dict[str, str] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)
    last_progress_monotonic: float = field(default_factory=time.monotonic)
    stall_timeout_sec: int = 0
    processed_count: int = 0
    total_count: int = 0
    samples_per_sec: float | None = None
    eta_seconds: int | None = None
    cache_result: dict[str, Any] | None = None
    samples: list[dict[str, Any]] = field(default_factory=list)
    # Never persist a local image ID across a restart or reuse it on a retry.
    launch_image_id: str | None = None

    def progress(self) -> dict[str, Any]:
        return {
            "processed_count": self.processed_count,
            "total_count": self.total_count,
            "samples_per_sec": self.samples_per_sec,
            "eta_seconds": self.eta_seconds,
            "progress_pct": round(self.processed_count * 100 / self.total_count, 2) if self.total_count else 0,
        }

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "seq": self.seq,
            **({"cache_result": self.cache_result, **self.progress()} if self.kind == "precache" else {}),
            **({"samples": list(self.samples), **self.progress()} if self.kind == "eval" else {}),
            **({"round_id": self.spec["round_id"]} if self.spec.get("round_id") else {}),
            "kind": self.kind,
            "run_token": self.run_token,
            "status": self.status,
            "current_stage": self.current_stage,
            "target_nodes": self.target_nodes,
            "error_code": self.error_code,
            "error_detail": self.error_detail,
            "node_containers": dict(self.node_containers),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class JobOrchestrator:
    """Decoupled Master orchestrator for precache_jobs and single-stage train_jobs."""

    def __init__(
        self,
        config: AgentConfig,
        registry: PluginRegistry,
        docker: DockerRunner | None = None,
        rsync: RsyncManager | None = None,
    ) -> None:
        self.config = config
        self.registry = registry
        self.docker = docker or DockerRunner()
        self.rsync = rsync or RsyncManager()
        self.local_executor = LocalExecutor(config, self.docker, self.rsync)

        self._workers: dict[str, WorkerNodeRecord] = {}
        self._jobs: dict[str, ManagedJobState] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._active_job_id: str | None = None
        self._recovered_at: dict[str, float] = {}
        self._aborted_tokens: set[str] = set()
        self._sse_subscribers: dict[str, list[asyncio.Queue[dict[str, Any]]]] = {}
        self._cluster_lock = asyncio.Lock()
        self._maintaining_registry = False
        self.registry_gc = RegistryGC(config.network.registry_host)
        self._val_cache_lock = asyncio.Lock()
        self.generation_transfer = GenerationTransfer(config, self)
        self._deleting_manifests: set[str] = set()

        self._state_jobs_dir = config.paths.state_dir / "jobs"
        self._state_jobs_dir.mkdir(parents=True, exist_ok=True)
        self._recover_persisted_state()

    # ------------------------------------------------------------------
    # State persistence & startup self-healing
    # ------------------------------------------------------------------

    def _persist_job(self, job: ManagedJobState) -> None:
        job.updated_at = utc_now_iso()
        _atomic_write_json(
            self._state_jobs_dir / f"{job.job_id}.json",
            {
                **job.to_public_dict(),
                "spec": job.spec,
                "callback_url": job.callback_url,
                "callback_token": job.callback_token,
                "seq": job.seq,
                "stall_timeout_sec": job.stall_timeout_sec,
            },
        )

    def _recover_persisted_state(self) -> None:
        active_tokens: set[str] = set()
        for path in sorted(self._state_jobs_dir.glob("*.json")):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                state = ManagedJobState(
                    job_id=raw["job_id"],
                    kind=raw["kind"],
                    run_token=raw["run_token"],
                    status=raw["status"],
                    current_stage=raw["current_stage"],
                    target_nodes=list(raw.get("target_nodes", [])),
                    spec=raw.get("spec", {}),
                    callback_url=raw.get("callback_url", ""),
                    callback_token=raw.get("callback_token", ""),
                    seq=int(raw.get("seq", 0)),
                    error_code=raw.get("error_code"),
                    error_detail=raw.get("error_detail"),
                    node_containers=dict(raw.get("node_containers", {})),
                    created_at=raw.get("created_at", utc_now_iso()),
                    updated_at=raw.get("updated_at", utc_now_iso()),
                    stall_timeout_sec=int(raw.get("stall_timeout_sec", 0)),
                    processed_count=int(raw.get("processed_count", 0)),
                    total_count=int(raw.get("total_count", 0)),
                    cache_result=raw.get("cache_result"),
                    samples=raw.get("samples", []),
                )
                self._jobs[state.job_id] = state
                if (state.kind == "precache" and state.spec.get("cache_type") == "train_feature"
                        and state.status in ("queued", "running", "pausing")):
                    # No coroutine survives a process/power loss. Fence the old
                    # lease and let a deliberate resume rescan the actual files.
                    state.status = "succeeded" if state.cache_result else "paused"
                    state.node_containers.clear()
                    self._aborted_tokens.add(state.run_token)
                    self._persist_job(state)
                elif (state.kind == "precache" and state.spec.get("encoder_config") is not None
                      and state.status in ("queued", "running")):
                    # An interrupted v2 builder has no live task. A subsequent
                    # request can reuse the entries it published before the stop.
                    self._aborted_tokens.add(state.run_token)
                    state.status = "succeeded" if state.cache_result else "failed"
                    if not state.cache_result:
                        state.error_code = "AGENT_RESTARTED"
                        state.error_detail = "Validation cache build interrupted; retry to reuse completed entries"
                    state.node_containers.clear()
                    state.seq += 1
                    self._persist_job(state)
                elif state.kind == "eval" and state.spec.get("round_id") and state.status in ("queued", "running"):
                    if state.status == "running":
                        active_tokens.add(state.run_token)
                        self._active_job_id = state.job_id
                elif state.kind == "eval" and state.status in ("queued", "running"):
                    # Never re-launch inference automatically following an agent restart.
                    self._recover_eval_samples(state)
                    self._aborted_tokens.add(state.run_token)
                    state.node_containers.clear()
                    state.status = "failed"
                    state.error_code = "AGENT_RESTARTED"
                    state.error_detail = "Evaluation interrupted by agent restart"
                    state.seq += 1
                    self._persist_job(state)
                elif state.status in ("queued", "running"):
                    active_tokens.add(state.run_token)
                    self._active_job_id = state.job_id
            except (OSError, ValueError, KeyError) as exc:
                logger.warning("Skipping corrupt job state file %s: %s", path, exc)

        # Clean up local zombie containers that don't belong to an active run_token
        self.docker.cleanup_zombies(active_tokens)

    def resume_generation_monitors(self) -> None:
        """Reattach to live jobs and replay durable receipts. Never relaunch an active GPU container."""
        for job in sorted(self._jobs.values(), key=lambda j: (j.status != "running", j.created_at)):
            if job.job_id in self._tasks or job.status not in ("running", "queued"):
                continue
            if job.kind == "eval" and job.spec.get("round_id"):
                spec = EvalJobSpec.model_validate(job.spec)
                task = self._run_eval_pipeline(job, spec, recovering=job.status == "running")
            elif (job.kind == "train" and job.status == "running"
                  and (job.node_containers or job.current_stage == "T_UPLOADING")
                  and uses_training_rounds(job)):
                task = self._resume_generation_training(job, TrainJobSpec.model_validate(job.spec))
            else:
                continue
            if job.status == "running":
                self._recovered_at[job.run_token] = time.monotonic()
            self._tasks[job.job_id] = asyncio.create_task(task, name=f"recover-{job.job_id}")

    async def on_generation_committed(self, job_id: str, run_token: str, result: dict) -> None:
        job = self._jobs.get(job_id)
        if not job or job.run_token != run_token or job.status != "running":
            return
        if job.kind == "eval":
            if any(row.get("generated_image_id") == result["generated_image_id"] for row in job.samples):
                return
            row = {k: v for k, v in result.items() if k != "params_sha256"}
            if row["status"] == "succeeded":
                row["image_relpath"] = f"prompt_{row['prompt_index']:02d}.png"
            job.samples.append(row)
            job.samples.sort(key=lambda s: s["prompt_index"])
            job.processed_count = len(job.samples)
            self._persist_job(job)
        job.last_progress_monotonic = time.monotonic()

    # ------------------------------------------------------------------
    # Worker heartbeats & lease directives
    # ------------------------------------------------------------------

    def record_worker_heartbeat(self, hb: WorkerHeartbeat) -> LeaseDirective:
        self._workers[hb.node_id] = WorkerNodeRecord(
            node_id=hb.node_id,
            heartbeat=hb,
            last_seen_monotonic=time.monotonic(),
        )
        active_job = self._jobs.get(self._active_job_id) if self._active_job_id else None

        if hb.active_task is not None:
            reported_token = hb.active_task.run_token
            if reported_token in self._aborted_tokens:
                return LeaseDirective(
                    run_token=reported_token,
                    action="abort",
                    lease_ttl_sec=self.config.limits.worker_lease_ttl_sec,
                )
            if (
                active_job is not None
                and active_job.status in ("running", "pausing")
                and active_job.run_token == reported_token
                and hb.node_id in active_job.target_nodes
            ):
                return LeaseDirective(
                    run_token=reported_token,
                    action="renew",
                    lease_ttl_sec=self.config.limits.worker_lease_ttl_sec,
                )
            # Worker holds a stale container unknown to Master -> tell it to abort immediately
            return LeaseDirective(
                run_token=reported_token,
                action="abort",
                lease_ttl_sec=self.config.limits.worker_lease_ttl_sec,
            )

        if active_job is not None and active_job.status == "running" and hb.node_id in active_job.target_nodes:
            return LeaseDirective(
                run_token=active_job.run_token,
                action="renew",
                lease_ttl_sec=self.config.limits.worker_lease_ttl_sec,
            )
        return LeaseDirective(
            run_token=None,
            action="none",
            lease_ttl_sec=self.config.limits.worker_lease_ttl_sec,
        )

    def get_worker_last_seen(self, node_id: str) -> float | None:
        rec = self._workers.get(node_id)
        if rec:
            return rec.last_seen_monotonic
        # The registry starts empty. Allow one heartbeat window to rejoin on recovery.
        active = self._jobs.get(self._active_job_id) if self._active_job_id else None
        return self._recovered_at.get(active.run_token) if active else None

    def get_active_run_info(self) -> tuple[str, str, list[str], float, int] | None:
        if not self._active_job_id:
            return None
        job = self._jobs.get(self._active_job_id)
        if job is None or job.status != "running":
            return None
        return (
            job.job_id,
            job.run_token,
            list(job.target_nodes),
            job.last_progress_monotonic,
            job.stall_timeout_sec,
        )

    def _executor_for(self, node_id: str) -> NodeExecutor:
        if node_id == self.config.node_id:
            return self.local_executor
        rec = self._workers.get(node_id)
        if rec is None:
            raise RuntimeError(f"Worker node {node_id!r} is offline (no heartbeat received)")
        return RemoteWorkerClient(
            node_id=node_id,
            worker_api_url=rec.heartbeat.worker_api_url,
            cluster_secret=self.config.auth.cluster_secret,
        )

    async def delete_cache(
        self,
        cache_id: str,
        cache_type: str = "train_feature",
        target_nodes: list[str] | None = None,
    ) -> CacheDeleteResponse:
        if cache_type not in ("train_feature", "val_prompt"):
            raise ValueError(f"Unsupported cache_type: {cache_type!r}")

        # Jobs waiting for the GPU lease already depend on their input manifests.
        for active in self._jobs.values():
            if active.status in ("queued", "running", "pausing"):
                spec = active.spec
                used_ids = {
                    spec.get("feature_cache_id"),
                    spec.get("train_cache_id"),
                    spec.get("val_cache_id"),
                    (spec.get("validation") or {}).get("val_cache_id"),
                }
                if cache_id in used_ids:
                    raise RuntimeError(f"Cache {cache_id} is currently in use by active job {active.job_id}")

        if cache_type == "val_prompt" and cache_id.startswith("vc2_"):
            if not MANIFEST_ID.fullmatch(cache_id):
                raise ValueError("Invalid validation manifest ID")
            self._require_available_manifest(cache_id)
            self._deleting_manifests.add(cache_id)
            try:
                async with self._val_cache_lock:
                    root = self.config.paths.val_cache_root
                    if (root / cache_id).is_symlink():
                        raise ValueError("Refusing to delete a linked validation cache")
                    keys = await asyncio.to_thread(unreferenced_keys, root, cache_id)
                    # A concurrent builder may own files before publishing its manifest.
                    for active in self._jobs.values():
                        if active.status in ("queued", "running"):
                            keys.difference_update(p.get("encoding_key") for p in active.spec.get("prompts") or [])
                    result = await self.local_executor.delete_cache(cache_id, cache_type=cache_type)
                    evicted, freed = await asyncio.to_thread(evict_entries, root, keys) if result.ok else ([], 0)
                    result.freed_bytes += freed
                    return CacheDeleteResponse(
                        cache_id=cache_id, cache_type="val_prompt", results=[result], evicted_keys=evicted,
                        deleted_nodes=[result.node_id] if result.ok else [],
                        failed_nodes={} if result.ok else {result.node_id: result.error or "删除失败"},
                        total_freed_bytes=result.freed_bytes,
                    )
            finally:
                self._deleting_manifests.discard(cache_id)

        now = time.monotonic()
        hb_timeout = self.config.limits.heartbeat_timeout_sec
        nodes_to_clean: list[str] = [self.config.node_id]
        if cache_type == "train_feature":
            for nid in sorted(set(self._workers.keys()) | set(target_nodes or [])):
                if nid and nid not in nodes_to_clean:
                    nodes_to_clean.append(nid)

        async def _clean_one(node_id: str) -> NodeCacheDeleteResult:
            if node_id == self.config.node_id:
                return await self.local_executor.delete_cache(cache_id, cache_type=cache_type)
            rec = self._workers.get(node_id)
            if rec is None or (now - rec.last_seen_monotonic) > hb_timeout:
                return NodeCacheDeleteResult(
                    node_id=node_id,
                    ok=False,
                    error="节点当前离线，未能级联删除本地缓存",
                )
            return await self._executor_for(node_id).delete_cache(cache_id, cache_type=cache_type)

        results = list(await asyncio.gather(*(_clean_one(nid) for nid in nodes_to_clean)))
        deleted_nodes = [r.node_id for r in results if r.ok]
        failed_nodes = {r.node_id: (r.error or "删除失败") for r in results if not r.ok}
        total_freed = sum(r.freed_bytes for r in results if r.ok)
        return CacheDeleteResponse(
            cache_id=cache_id,
            cache_type=cache_type,  # type: ignore[arg-type]
            deleted_nodes=deleted_nodes,
            failed_nodes=failed_nodes,
            total_freed_bytes=total_freed,
            results=results,
        )

    async def delete_job(
        self,
        job_id: str,
        target_nodes: list[str] | None = None,
    ) -> JobDeleteResponse:
        if self._active_job_id == job_id:
            active = self._jobs.get(job_id)
            if active is not None and active.status in ("queued", "running", "pausing"):
                raise RuntimeError(f"Job {job_id} is currently active; cancel it before deleting")

        existing = self._jobs.get(job_id)
        if existing is not None and existing.status in ("queued", "running", "pausing"):
            raise RuntimeError(f"Job {job_id} is currently active; cancel it before deleting")

        if re.fullmatch(r"eval_[a-zA-Z0-9_-]{1,80}", job_id) and (not existing or existing.kind == "eval"):
            # Evaluation images belong to the server. Only remove Master's execution record.
            (self._state_jobs_dir / f"{job_id}.json").unlink(missing_ok=True)
            self._jobs.pop(job_id, None)
            self._tasks.pop(job_id, None)
            return JobDeleteResponse(job_id=job_id, deleted_nodes=[self.config.node_id])

        # Check before dispatching to any worker or discarding the persisted job.
        guard_published_checkpoints(self.config.paths.jobs_root / job_id)
        now = time.monotonic()
        hb_timeout = self.config.limits.heartbeat_timeout_sec
        nodes_to_clean: list[str] = [self.config.node_id]
        extra_nodes = set(self._workers.keys()) | set(target_nodes or [])
        if existing is not None:
            extra_nodes |= set(existing.target_nodes)
        for nid in sorted(extra_nodes):
            if nid and nid not in nodes_to_clean:
                nodes_to_clean.append(nid)

        async def _clean_one(node_id: str) -> NodeCacheDeleteResult:
            if node_id == self.config.node_id:
                return await self.local_executor.delete_job_artifacts(job_id)
            rec = self._workers.get(node_id)
            if rec is None or (now - rec.last_seen_monotonic) > hb_timeout:
                return NodeCacheDeleteResult(
                    node_id=node_id,
                    ok=False,
                    error="节点当前离线，未能清理该节点上的任务残留目录",
                )
            return await self._executor_for(node_id).delete_job_artifacts(job_id)

        results = list(await asyncio.gather(*(_clean_one(nid) for nid in nodes_to_clean)))

        # Remove persisted agent state & in-memory entry on Master
        self._jobs.pop(job_id, None)
        state_file = self.config.paths.state_dir / f"{job_id}.json"
        try:
            state_file.unlink(missing_ok=True)
        except OSError:
            pass

        deleted_nodes = [r.node_id for r in results if r.ok]
        failed_nodes = {r.node_id: (r.error or "删除失败") for r in results if not r.ok}
        total_freed = sum(r.freed_bytes for r in results if r.ok)
        return JobDeleteResponse(
            job_id=job_id,
            deleted_nodes=deleted_nodes,
            failed_nodes=failed_nodes,
            total_freed_bytes=total_freed,
            results=results,
        )

    def _check_registry_idle(self) -> None:
        if self._maintaining_registry:
            raise RuntimeError("镜像仓库正在维护，请稍后再试")

    @asynccontextmanager
    async def registry_maintenance(self):
        # NUC stops push/pull for the entire registry, including during previews.
        self._check_registry_idle()
        now = time.monotonic()
        if self._cluster_lock.locked() or any(
            job.status in ("queued", "running", "pausing") for job in self._jobs.values()
        ) or any(
            now - record.last_seen_monotonic <= self.config.limits.heartbeat_timeout_sec
            and record.heartbeat.active_task for record in self._workers.values()
        ):
            raise RuntimeError("集群有任务正在执行或排队，暂不能维护仓库")
        self._maintaining_registry = True
        try:
            async with self._cluster_lock:
                yield
        finally:
            self._maintaining_registry = False

    async def delete_image(self, req: ImageDeleteRequest) -> ImageDeleteResponse:
        if self.config.network.registry_mode != "nuc":
            return await self._delete_image(req)
        async with self.registry_maintenance():
            return await self._delete_image(req)

    async def _delete_image(self, req: ImageDeleteRequest) -> ImageDeleteResponse:
        image_ref = req.image_ref.strip()
        if not image_ref or image_ref.startswith("-"):
            raise ValueError("image_ref must not be empty")

        for active in self._jobs.values():
            if active.status in ("queued", "running", "pausing", "paused"):
                active_img = (
                    (active.spec.get("trainer_image") or {}).get("image_ref")
                    or ((active.spec.get("runtime") or {}).get("trainer_image") or {}).get("image_ref")
                )
                if active_img == image_ref:
                    raise RuntimeError(f"Image {image_ref} is currently used by active job {active.job_id}")

        registry_deleted = False
        registry_status = "skipped_shared_digest" if not req.delete_from_registry else "skipped"
        registry_error: str | None = None
        resolved_digest = req.image_digest.strip()
        nuc = self.config.network.registry_mode == "nuc"
        registry_job_id = None
        if nuc:
            if not re.fullmatch(r"sha256:[0-9a-f]{64}", resolved_digest):
                raise ValueError("删除镜像前必须提供有效的 SHA256 摘要")
            if "@" in image_ref or ":" not in image_ref.rsplit("/", 1)[-1] or image_ref.endswith(":latest"):
                raise ValueError("只能清理明确的非 latest 版本标签")
            for node_id in sorted({self.config.node_id, *self._workers, *req.target_nodes}):
                if node_id != self.config.node_id:
                    rec = self._workers.get(node_id)
                    if not rec or time.monotonic() - rec.last_seen_monotonic > self.config.limits.heartbeat_timeout_sec:
                        raise RuntimeError(f"节点 {node_id} 离线，尚未删除镜像")
                try:
                    local = await self._executor_for(node_id).inspect_training_image(image_ref)
                except (httpx.HTTPError, OSError, RuntimeError):
                    raise RuntimeError(f"无法核对节点 {node_id} 的镜像，尚未删除") from None
                if local and local.image_digest != resolved_digest:
                    raise RuntimeError(f"节点 {node_id} 的镜像摘要与登记版本不同，尚未删除")

        if req.delete_from_registry:
            outcome = await delete_from_private_registry(
                image_ref=image_ref,
                expected_digest=resolved_digest,
                configured_registry_host=self.config.network.registry_host,
                mode=self.config.network.registry_mode,
            )
            registry_job_id = outcome.job_id
            registry_deleted = outcome.deleted
            registry_status = outcome.status
            registry_error = outcome.error
            if outcome.resolved_digest:
                resolved_digest = outcome.resolved_digest
            if not outcome.deleted and outcome.status not in ("skipped_external",):
                return ImageDeleteResponse(
                    image_ref=image_ref,
                    image_digest=resolved_digest,
                    registry_deleted=False,
                    registry_status=registry_status,
                    registry_error=registry_error,
                    registry_job_id=registry_job_id,
                )

        now = time.monotonic()
        hb_timeout = self.config.limits.heartbeat_timeout_sec
        nodes_to_clean: list[str] = [self.config.node_id]
        for nid in sorted(set(self._workers.keys()) | set(req.target_nodes or [])):
            if nid and nid not in nodes_to_clean:
                nodes_to_clean.append(nid)

        async def _clean_one(node_id: str) -> NodeImageDeleteResult:
            if node_id == self.config.node_id:
                return await self.local_executor.delete_image(image_ref, resolved_digest if nuc else "")
            rec = self._workers.get(node_id)
            if rec is None or (now - rec.last_seen_monotonic) > hb_timeout:
                return NodeImageDeleteResult(
                    node_id=node_id,
                    ok=False,
                    error="节点当前离线，未能清理该节点上的本地镜像缓存",
                )
            return await self._executor_for(node_id).delete_image(image_ref, resolved_digest if nuc else "")

        results = list(await asyncio.gather(*(_clean_one(nid) for nid in nodes_to_clean)))
        deleted_nodes = [r.node_id for r in results if r.ok]
        failed_nodes = {r.node_id: (r.error or "删除失败") for r in results if not r.ok}

        gc_ran = False
        gc_detail = ""
        gc_status = "skipped"
        if nuc and registry_status in ("deleted", "already_absent"):
            gc_status = "confirmation_required"
        elif not nuc and req.delete_from_registry and req.run_gc and registry_status == "deleted":
            active = self._jobs.get(self._active_job_id) if self._active_job_id else None
            if active is None or active.status not in ("queued", "running"):
                gc_ran, gc_detail = await asyncio.to_thread(self.docker.run_registry_gc)
                gc_status = "completed" if gc_ran else "failed"

        return ImageDeleteResponse(
            image_ref=image_ref,
            image_digest=resolved_digest,
            registry_deleted=registry_deleted,
            registry_status=registry_status,
            registry_error=registry_error,
            registry_job_id=registry_job_id,
            gc_ran=gc_ran,
            gc_status=gc_status,
            gc_error=gc_detail if gc_status == "failed" else None,
            gc_detail=gc_detail,
            deleted_nodes=deleted_nodes,
            failed_nodes=failed_nodes,
            results=results,
        )

    # ------------------------------------------------------------------
    # Cluster & job status inspection + SSE
    # ------------------------------------------------------------------

    async def _master_hardware(self) -> HardwareTelemetry:
        return await asyncio.get_running_loop().run_in_executor(None, collect_hardware_telemetry, self.config)

    async def _master_inventory(self) -> NodeInventory:
        return await asyncio.get_running_loop().run_in_executor(None, collect_inventory, self.config)

    async def get_cluster_status(self) -> dict[str, Any]:
        # Only the host probes run in threads. Read current heartbeats and jobs back on the event loop.
        master_hw, master_inv = await asyncio.gather(self._master_hardware(), self._master_inventory())
        now = time.monotonic()
        nodes: list[dict[str, Any]] = [
            {
                "node_id": self.config.node_id,
                "role": "master",
                "agent_version": __version__,
                "online": True,
                "rdma_ip": self.config.network.rdma_ip,
                "rdma_ifname": self.config.network.rdma_ifname,
                "hardware": master_hw.model_dump(),
                "inventory": master_inv.model_dump(),
            }
        ]
        for node_id, rec in sorted(self._workers.items()):
            online = (now - rec.last_seen_monotonic) <= self.config.limits.heartbeat_timeout_sec
            nodes.append(
                {
                    "node_id": node_id,
                    "role": "worker",
                    "agent_version": rec.heartbeat.agent_version,
                    "online": online,
                    "last_seen_sec_ago": round(now - rec.last_seen_monotonic, 1),
                    "rdma_ip": rec.heartbeat.rdma_ip,
                    "rdma_ifname": rec.heartbeat.rdma_ifname,
                    "hardware": rec.heartbeat.hardware.model_dump(),
                    "inventory": rec.heartbeat.inventory.model_dump(),
                    "active_task": rec.heartbeat.active_task.model_dump() if rec.heartbeat.active_task else None,
                }
            )
        active = self._jobs.get(self._active_job_id) if self._active_job_id else None
        return {
            "master_node_id": self.config.node_id,
            "supports_batch_evaluation": True,
            "supports_image_validation": True,
            "supports_training_image_validation": True,
            "supports_prompt_sizes": True,
            "supports_base_evaluation": True,
            "supports_checkpoint_evaluation": True,
            "registry_host": self.config.network.registry_host,
            "registry_mode": self.config.network.registry_mode,
            "active_job": active.to_public_dict() if active else None,
            "nodes": nodes,
        }

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        job = self._jobs.get(job_id)
        return job.to_public_dict() if job else None

    async def get_job_snapshot(self, job_id: str) -> dict[str, Any] | None:
        job = self._jobs.get(job_id)
        # Older agents persisted the spec but no counts. Read each node's own
        # shard once, without loading tensors or trusting partial merged copies.
        if (job and job.kind == "precache" and job.spec.get("cache_type") == "train_feature"
                and job.status in ("failed", "paused") and not job.total_count):
            try:
                spec = PrecacheJobSpec.model_validate(job.spec)
                manifest = self.config.paths.dataset_root / str(spec.dataset_id) / "manifest.json"
                total = int(json.loads(manifest.read_text(encoding="utf-8"))["sample_count"])
                statuses = await self._inspect_shards(spec, total)
                if self._jobs.get(job_id) is job:
                    job.processed_count = sum(s.completed for s in statuses)
                    job.total_count = total
            except (KeyError, ValueError, OSError, RuntimeError, httpx.HTTPError) as exc:
                logger.info("Cannot inspect previous cache %s yet: %s", job_id, exc)
        return self.get_job(job_id)

    async def list_models_inventory(self) -> list[dict[str, Any]]:
        master_models = (await self._master_inventory()).models
        out: list[dict[str, Any]] = []
        for model_id, rev in sorted(master_models.items()):
            synced = [self.config.node_id]
            for node_id, rec in self._workers.items():
                if rec.heartbeat.inventory.models.get(model_id) == rev:
                    synced.append(node_id)
            out.append({"model_id": model_id, "revision_sha256": rev, "synced_nodes": synced})
        return out

    def subscribe_sse(self, job_id: str) -> asyncio.Queue[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        self._sse_subscribers.setdefault(job_id, []).append(queue)
        return queue

    def unsubscribe_sse(self, job_id: str, queue: asyncio.Queue[dict[str, Any]]) -> None:
        subs = self._sse_subscribers.get(job_id)
        if subs and queue in subs:
            subs.remove(queue)

    async def _emit_event(self, job: ManagedJobState, event_type: CallbackEventType, payload: dict[str, Any]) -> None:
        if event_type == "feature_cache_ready":
            job.cache_result = payload
        job.seq += 1
        event = CallbackEvent(
            seq=job.seq,
            job_id=job.job_id,
            run_token=job.run_token,
            type=event_type,
            payload=payload,
        )
        self._persist_job(job)

        event_dict = event.model_dump()
        for queue in list(self._sse_subscribers.get(job.job_id, [])):
            try:
                queue.put_nowait(event_dict)
            except asyncio.QueueFull:
                pass

        if not job.callback_url:
            return
        headers = {"Content-Type": "application/json"}
        token = job.callback_token or self.config.auth.server_token
        if token:
            headers["Authorization"] = f"Bearer {token}"

        # Retry callback delivery up to 3 times with short backoff
        for attempt in range(3):
            try:
                async with httpx.AsyncClient(timeout=15.0) as client:
                    resp = await client.post(job.callback_url, json=event_dict, headers=headers)
                    if resp.status_code < 400:
                        return
                    logger.warning(
                        "Callback %s seq=%d returned HTTP %d: %s",
                        event_type,
                        job.seq,
                        resp.status_code,
                        resp.text[:200],
                    )
            except httpx.HTTPError as exc:
                logger.warning("Callback %s seq=%d attempt %d failed: %s", event_type, job.seq, attempt + 1, exc)
            await asyncio.sleep(0.5 * (attempt + 1))

    # ------------------------------------------------------------------
    # Public submission / cancel / resume entrypoints
    # ------------------------------------------------------------------

    def _require_available_manifest(self, cache_id: str | None) -> None:
        if cache_id in self._deleting_manifests:
            raise RuntimeError(f"Validation manifest {cache_id} is being deleted")

    async def submit_precache_job(
        self, spec: PrecacheJobSpec, *, previous: ManagedJobState | None = None
    ) -> ManagedJobState:
        model = self.registry.get_model(spec.model_profile_id)
        backend = self.registry.get_backend(spec.backend_id)
        encoder_digest = None
        if model.capabilities.feature_version:
            encoder_digest = await self.check_precache_image(PrecacheImageRequest(
                backend_id=spec.backend_id, model_profile_id=model.id,
                task="precache_val" if spec.cache_type == "val_prompt" else "precache_train",
                target_nodes=spec.target_nodes, image_ref=spec.trainer_image.image_ref,
                expected_digest=spec.trainer_image.expected_digest,
            ))
        backend.validate_precache(spec, model, encoder_digest=encoder_digest)
        if model.id != backend.legacy_profile:
            await asyncio.to_thread(
                validate_precache_inputs, self.config.paths, spec,
                allow_preference="flow_dpo" in model.capabilities.objectives,
            )
        self._require_available_manifest(spec.feature_cache_id)
        if previous is None and spec.job_id in self._jobs:
            raise RuntimeError("Job already exists, resume it instead")
        if len(set(spec.target_nodes)) != len(spec.target_nodes) or spec.target_nodes[0] != self.config.node_id:
            raise RuntimeError("Expected master first, followed by distinct workers")

        for active in self._jobs.values():
            if active.status in ("queued", "running", "pausing") and (
                spec.encoder_config is None or active.job_id not in self._tasks
            ):
                raise RuntimeError(f"Cluster GPU is busy with active job {active.job_id}")

        self._check_registry_idle()
        attempt = 1 + int(previous.run_token.rsplit(":r", 1)[1]) if previous else 0
        state = ManagedJobState(
            job_id=spec.job_id,
            kind="precache",
            run_token=f"{spec.job_id}:r{attempt}",
            status="queued",
            current_stage="P_QUEUED",
            target_nodes=list(spec.target_nodes),
            spec=spec.model_dump(),
            callback_url=spec.callback_url,
            callback_token=spec.callback_token,
            stall_timeout_sec=3600,
            processed_count=previous.processed_count if previous else 0,
            total_count=previous.total_count if previous else 0,
            created_at=previous.created_at if previous else utc_now_iso(),
        )
        self._jobs[spec.job_id] = state
        if spec.encoder_config is None:
            self._active_job_id = spec.job_id
        self._persist_job(state)
        self._tasks[spec.job_id] = asyncio.create_task(
            self._run_precache_pipeline(state, spec),
            name=f"precache-{spec.job_id}",
        )
        return state

    async def submit_eval_job(self, spec: EvalJobSpec) -> ManagedJobState:
        self._require_available_manifest(spec.val_cache_id)
        model = self.registry.get_model(spec.model_profile_id)
        backend = self.registry.get_backend(spec.backend_id)
        if "inference_steps" not in spec.model_fields_set:
            spec = spec.model_copy(update={"inference_steps": model.validation.default_steps})
        if "cfg_scale" not in spec.model_fields_set:
            spec = spec.model_copy(update={"cfg_scale": model.validation.default_cfg})
        backend.validate_eval(spec, model)
        # An HTTP acknowledgement can be lost after dispatch. Do not require the
        # same worker to still be idle or the staged files to still be present.
        existing = self._jobs.get(spec.job_id)
        if (existing and existing.kind == "eval" and spec.round_id
                and existing.spec.get("round_id") == spec.round_id):
            frozen = EvalJobSpec.model_validate(existing.spec)
            if spec.encoder_image_digest is None:
                spec = spec.model_copy(update={"encoder_image_digest": frozen.encoder_image_digest})
            if frozen == spec:
                return existing
        if model.capabilities.feature_version:
            nodes = [self.config.node_id]
            if spec.node_mode == "dual" and len(spec.images) > 1:
                # Other strengths may still be rendering. Resource checks belong
                # to evaluation_nodes() after this queued job acquires the lease.
                worker = next((node for node, record in sorted(self._workers.items())
                               if node != self.config.node_id and time.monotonic() - record.last_seen_monotonic
                               <= self.config.limits.heartbeat_timeout_sec), None)
                if not worker:
                    raise BackendValidationError("Dual generation requires an online worker")
                nodes.append(worker)
            digest = await self.check_generation_image(GenerationImageRequest(
                backend_id=spec.backend_id, model_profile_id=model.id, task=spec.type, target_nodes=nodes,
                image_ref=spec.trainer_image.image_ref, expected_digest=spec.trainer_image.expected_digest,
            ))
            if spec.encoder_image_digest is not None and spec.encoder_image_digest != digest:
                raise BackendValidationError("Requested prompt encoder does not match the generation image")
            spec = spec.model_copy(update={"encoder_image_digest": digest})
            await asyncio.to_thread(check_validation_inputs, self.config, spec)
            self._require_available_manifest(spec.val_cache_id)
        previous = self._jobs.get(spec.job_id)
        if previous is not None:
            if (previous.kind == "eval" and spec.round_id and previous.spec.get("round_id") == spec.round_id
                    and EvalJobSpec.model_validate(previous.spec) == spec):
                return previous
            if previous.kind != "eval" or previous.status not in ("failed", "cancelled", "partial", "succeeded"):
                raise RuntimeError("Evaluation job is still active or job ID is in use")
            prior = EvalJobSpec.model_validate(previous.spec)
            if spec.retry_count <= prior.retry_count:
                raise RuntimeError("Evaluation attempt already exists")
            mutable = {"retry_count", "retry_indices", "callback_url", "callback_token", "round_id", "images"}
            if prior.model_dump(exclude=mutable) != spec.model_dump(exclude=mutable):
                raise RuntimeError("Cannot change generation inputs when retrying an evaluation")
            if prior.round_id:
                previous_images = {item.prompt_index: item for item in prior.images}
                completed = {row.get("generated_image_id") for row in previous.samples if row.get("status") == "succeeded"}
                for item in spec.images:
                    old = previous_images.get(item.prompt_index)
                    if not old or old.generated_image_id != item.generated_image_id or old.params != item.params:
                        raise RuntimeError("Cannot change image identity or parameters on retry")
                    if spec.type == "batch" and item.generated_image_id in completed:
                        raise RuntimeError("Cannot retry a successful batch image")
                if not spec.round_id or spec.round_id == prior.round_id:
                    raise RuntimeError("Evaluation retry requires a fresh round")
        for active in self._jobs.values():
            if active.status in ("queued", "running", "pausing") and active.job_id not in self._tasks:
                raise RuntimeError(f"Cannot evaluate alongside recovered job {active.job_id}")
        self._check_registry_idle()
        state = ManagedJobState(
            job_id=spec.job_id, kind="eval", run_token=f"{spec.job_id}:r{spec.retry_count}",
            status="queued", current_stage="E_QUEUED", target_nodes=[self.config.node_id],
            spec=spec.model_dump(), callback_url=spec.callback_url, callback_token=spec.callback_token,
            stall_timeout_sec=3600, total_count=len(spec.images or spec.retry_indices or spec.prompts),
        )
        self._persist_job(state)
        self._jobs[spec.job_id] = state
        self._tasks[spec.job_id] = asyncio.create_task(
            self._run_eval_pipeline(state, spec), name=f"eval-{spec.job_id}"
        )
        return state

    def _validate_training_nodes(self, nodes: list[str]) -> None:
        if (not 1 <= len(nodes) <= 2 or nodes[0] != self.config.node_id
                or len(set(nodes)) != len(nodes)):
            raise BackendValidationError("Training requires the master first and at most one distinct worker")
        for node in nodes[1:]:
            record = self._workers.get(node)
            if not record or time.monotonic() - record.last_seen_monotonic > self.config.limits.heartbeat_timeout_sec:
                raise BackendValidationError(f"Worker {node} is offline")

    async def training_batch_sizes(
        self, req: BatchSizeRequest, *, flow_dpo: bool = False, mask_dpo: bool = False, require_generation: bool = False
    ) -> BatchSizeResponse:
        """Inspect only selected nodes. Inventory and tags alone cannot authorize multi-image training."""
        flow_dpo = flow_dpo or req.objective == "flow_dpo"
        try:
            self._validate_training_nodes(req.target_nodes)
            model = self.registry.get_model(req.model_profile_id)
            backend = self.registry.get_backend(req.backend_id)
        except (BackendValidationError, KeyError) as exc:
            return BatchSizeResponse(reason=str(exc))
        if backend.id not in model.compatible_backends:
            return BatchSizeResponse(reason="Model and training backend are incompatible")
        if req.image_ref.endswith(":latest") or not re.fullmatch(r"sha256:[0-9a-f]{64}", req.expected_digest):
            return BatchSizeResponse(reason="A pinned training image and full sha256 digest are required")

        async def inspect(node: str) -> TrainingImageInfo | None:
            try:
                return await self._executor_for(node).inspect_training_image(req.image_ref)
            except (httpx.HTTPError, ValueError, OSError, RuntimeError):
                # A worker running an older agent has no image-inspection endpoint.
                return None

        images = await asyncio.gather(*(inspect(node) for node in req.target_nodes))
        master = images[0]
        if master is None:
            return BatchSizeResponse(reason=f"Cannot verify the local training image on {req.target_nodes[0]}")
        sizes = model.capabilities.micro_batch_sizes
        encoder_digest = None
        for node, image in zip(req.target_nodes, images, strict=True):
            if image is None:
                return BatchSizeResponse(reason=f"Cannot verify the local training image on {node}")
            if image.image_digest != req.expected_digest:
                return BatchSizeResponse(image_digest=image.image_digest, reason=f"{node} image digest mismatch")
            if image.image_id != master.image_id:
                return BatchSizeResponse(reason=f"{node} and master have different local training image IDs")
            try:
                backend.validate_image(model, "train_dit", image)
                if require_generation:
                    backend.validate_image(model, "evaluation", image)
                if model.capabilities.feature_version:
                    digest = backend.encoder_digest(model, image)
                    if encoder_digest is not None and digest != encoder_digest:
                        raise BackendValidationError("prompt encoder digest mismatch between nodes")
                    encoder_digest = digest
            except BackendValidationError as exc:
                return BatchSizeResponse(reason=f"{node}: {exc}")
            if flow_dpo:
                if not backend.supports_flow_dpo(model, image, masked=mask_dpo):
                    feature = "Mask DPO (Flow-DPO v3)" if mask_dpo else "Flow-DPO"
                    return BatchSizeResponse(reason=f"{node} needs an image with {feature} support for {model.id}")
            else:
                # A mixed-version Qwen cluster can still train at B1. Preserve its
                # verified image and encoder identity when either node lacks the label.
                supported = backend.micro_batch_sizes(model, image)
                if model.id == backend.legacy_profile and 2 in sizes and 2 not in supported:
                    return BatchSizeResponse(
                        image_digest=image.image_digest,
                        reason=f"{node} image lacks micro_batch_size=2 support for this model and backend",
                    )
                sizes = [size for size in sizes if size in supported]
        return BatchSizeResponse(
            micro_batch_sizes=[1] if flow_dpo else sizes, image_digest=master.image_digest,
            encoder_image_digest=encoder_digest, image=master,
        )

    async def _verify_training_batch(self, spec: TrainJobSpec) -> TrainingImageInfo | None:
        profile = self.registry.get_model(spec.model_profile_id)
        if spec.training.micro_batch_size not in profile.capabilities.micro_batch_sizes:
            raise BackendValidationError(f"Unsupported micro_batch_size={spec.training.micro_batch_size} for {profile.id}")
        if spec.training.micro_batch_size == 1 and spec.preference is None and not profile.capabilities.feature_version:
            # Preserve normal preflight image alignment, including pulling missing single-image trainers.
            return None
        image = spec.runtime.trainer_image
        support = await self.training_batch_sizes(BatchSizeRequest(
            backend_id=spec.backend_id, model_profile_id=spec.model_profile_id, target_nodes=spec.target_nodes,
            image_ref=image.image_ref, expected_digest=image.expected_digest,
        ), flow_dpo=spec.preference is not None,
            mask_dpo=bool(spec.preference and spec.preference.mask_count),
            require_generation=bool(profile.capabilities.feature_version and spec.validation.enabled
                                    and (spec.validation.uses_rounds or spec.validation.cfg_scale > 1)))
        if support.image is None or spec.training.micro_batch_size not in support.micro_batch_sizes:
            if spec.preference is not None:
                raise BackendValidationError(f"Flow-DPO unavailable: {support.reason}")
            if profile.capabilities.feature_version:
                detail = support.reason or f"Unsupported micro_batch_size={spec.training.micro_batch_size}"
                raise BackendValidationError(f"Training unavailable for {profile.id}: {detail}")
            detail = support.reason or f"selected nodes support {support.micro_batch_sizes}"
            raise BackendValidationError(f"micro_batch_size={spec.training.micro_batch_size} unavailable: {detail}")
        return support.image

    def _verify_validation_manifest(self, spec: TrainJobSpec, image: TrainingImageInfo | None = None) -> None:
        model = self.registry.get_model(spec.model_profile_id)
        backend = self.registry.get_backend(spec.backend_id)
        val = spec.validation
        manifest = verify_manifest(self.config.paths.val_cache_root / val.val_cache_id)
        if val.prompt_sizes and not set(val.prompt_sizes) <= {str(p["index"]) for p in manifest["prompts"]}:
            raise BackendValidationError("Validation output dimensions refer to an unknown prompt")
        encoder = manifest["encoder_config"]
        backend.validate_prompt_encoder(model, encoder, cache_schema=spec.cache_schema_version)
        marker = self.config.paths.model_root / spec.model_weights.model_id / ".verified"
        if (manifest["model_id"] != spec.model_weights.model_id
                or encoder.get("model_revision_sha256") != marker.read_text().strip()
                or spec.model_revision_sha256 and encoder["model_revision_sha256"] != spec.model_revision_sha256
                or encoder.get("image_conditioning") != val.image_conditioning):
            raise BackendValidationError("Validation cache does not match the training model or image inputs")
        if model.capabilities.feature_version and image is not None:
            if (encoder.get("text_encoder_precision") != spec.model_weights.text_encoder_precision
                    or encoder.get("image_digest") != backend.encoder_digest(model, image)):
                raise BackendValidationError("Validation cache does not match the training model or encoder")
        elif val.image_conditioning and not model.capabilities.feature_version:
            digest = spec.runtime.trainer_image.expected_digest
            if digest == "any" or encoder.get("image_digest") != digest:
                raise BackendValidationError("Training image validation requires a matching pinned encoder")

    def _verify_training_inputs(self, spec: TrainJobSpec, image: TrainingImageInfo | None = None) -> None:
        """Check the identities supplied by profile-aware servers before any resume cleanup."""
        model = self.registry.get_model(spec.model_profile_id)
        if model.capabilities.feature_version:
            report = inspect_training_assets(
                self.config.paths, TrainingAssetsRequest.from_job(spec), deep=spec.resume_mode != "none" and image is not None
            )
            if report.model_error or report.cache_error:
                raise BackendValidationError(report.model_error or report.cache_error)
            if image is not None:
                verify_initial_checkpoint(spec, model.capabilities.checkpoint_format)
                if spec.validation.enabled:
                    self._verify_validation_manifest(spec, image)
            return
        if spec.model_revision_sha256:
            path = self.config.paths.model_root / spec.model_weights.model_id / "manifest.json"
            manifest = json.loads(path.read_text(encoding="utf-8"))
            if (manifest.get("revision_sha256") != spec.model_revision_sha256
                    or manifest.get("model_profile_id", spec.model_profile_id) != spec.model_profile_id):
                raise BackendValidationError("Training model profile or revision changed")
        if spec.train_cache_key:
            path = self.config.paths.cache_root / spec.train_cache_id / ".verified"
            if path.read_text(encoding="utf-8").strip() != spec.train_cache_key:
                raise BackendValidationError("Training feature cache key mismatch")

    async def submit_train_job(
        self, spec: TrainJobSpec, *, previous: ManagedJobState | None = None
    ) -> ManagedJobState:
        model = self.registry.get_model(spec.model_profile_id)
        backend = self.registry.get_backend(spec.backend_id)
        spec = spec.with_profile_defaults(model)
        image = await self._verify_training_batch(spec)
        backend.validate_train(spec, model, image)
        await asyncio.to_thread(self._verify_training_inputs, spec, image)
        if spec.validation.image_conditioning:
            if not model.capabilities.feature_version:
                await asyncio.to_thread(self._verify_validation_manifest, spec)
            if not await asyncio.to_thread(self.docker.supports_generation, spec.runtime.trainer_image.image_ref):
                raise BackendValidationError("Training image validation requires a generation v1 trainer")
        if spec.validation.parallel_generation and not spec.validation.enabled:
            raise RuntimeError("Parallel validation requires validation inputs")
        job_dir = self.config.paths.jobs_root / spec.job_id
        if spec.resume_mode == "exact_state":
            if model.capabilities.feature_version and spec.resume_from_step is None:
                raise BackendValidationError("Exact resume requires the server's snapshot step")
            latest = await asyncio.to_thread(
                self.validate_resume_state_completeness,
                job_dir, len(spec.target_nodes), training=spec.training, identity=spec.model_identity(model),
                allow_legacy=spec.model_profile_id == backend.legacy_profile,
                item_count=spec.batch_plan_samples,
            )
            step = int(latest["step"])
            if spec.resume_from_step is not None and spec.resume_from_step != step:
                raise BackendValidationError("The requested step does not match the latest resume snapshot")
            spec.resume_from_step = step
        else:
            guard_published_checkpoints(job_dir)
        # Recheck mutable cluster state after the asynchronous file and image probes.
        self._check_registry_idle()
        self._require_available_manifest(spec.validation.val_cache_id)
        self._validate_training_nodes(spec.target_nodes)
        if spec.validation.image_conditioning:
            for node in spec.target_nodes[1:]:
                worker = self._workers.get(node)
                if not worker or not supports_rounds(worker.heartbeat.agent_version, training_images=True):
                    raise BackendValidationError("Training image validation requires Worker >= 0.8")
        if self._jobs.get(spec.job_id) is not previous:
            raise RuntimeError("Job already exists or changed, resume it using its saved configuration")

        for active in self._jobs.values():
            if active.status in ("queued", "running", "pausing"):
                raise RuntimeError(f"Cluster GPU is busy with active job {active.job_id}")

        if (previous is not None and spec.resume_mode == "exact_state" and spec.preference is None
                and not model.capabilities.feature_version):
            self.cleanup_resume_tail_files(job_dir, step)

        state = ManagedJobState(
            job_id=spec.job_id,
            kind="train",
            run_token=f"{spec.job_id}:r{spec.retry_count}",
            status="queued",
            current_stage="T_QUEUED",
            target_nodes=list(spec.target_nodes),
            spec=spec.model_dump(),
            callback_url=spec.runtime.callback_url,
            callback_token=spec.runtime.callback_token,
            stall_timeout_sec=spec.runtime.progress_stall_timeout_seconds,
        )
        self._jobs[spec.job_id] = state
        self._active_job_id = spec.job_id
        self._persist_job(state)
        self._tasks[spec.job_id] = asyncio.create_task(
            self._run_train_pipeline(state, spec),
            name=f"train-{spec.job_id}",
        )
        return state

    async def cancel_job(self, job_id: str) -> ManagedJobState:
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(f"Unknown job_id: {job_id}")
        await self.abort_job(
            job_id,
            error_code="USER_CANCELLED",
            error_detail="Cancelled by user via WebUI/API",
            stop_reason="user_cancel",
            terminal_status="cancelled",
        )
        return job

    def _feature_job(self, job_id: str) -> ManagedJobState:
        job = self._jobs.get(job_id)
        if job is None or job.kind != "precache" or job.spec.get("cache_type") != "train_feature":
            raise KeyError(f"Unknown training feature job: {job_id}")
        return job

    def pause_precache_job(self, job_id: str) -> ManagedJobState:
        job = self._feature_job(job_id)
        if job.status in ("pausing", "paused"):
            return job
        if job.status != "running" or job.current_stage != "P_ENCODING":
            raise RuntimeError("Only active feature encoding can be paused")
        job.status = "pausing"
        self._persist_job(job)
        return job

    async def resume_precache_job(self, job_id: str) -> ManagedJobState:
        job = self._feature_job(job_id)
        if job.status not in ("paused", "failed"):
            raise RuntimeError("Only paused or failed feature jobs can resume")
        spec = PrecacheJobSpec.model_validate(job.spec)
        return await self.submit_precache_job(spec, previous=job)

    async def resume_train_job(self, job_id: str, req: ResumeJobRequest) -> ManagedJobState:
        prev = self._jobs.get(job_id)
        if prev is None or prev.kind != "train":
            raise KeyError(f"Unknown train job_id: {job_id}")
        if prev.status in ("queued", "running"):
            raise RuntimeError(f"Job {job_id} is still active")

        spec = TrainJobSpec.model_validate(prev.spec)
        spec.resume_from_step = None
        if req.resume_mode == "exact_state":
            spec.resume_mode = "exact_state"
            if spec.preference is not None and req.expected_resume_step is None:
                raise ValueError("Flow-DPO exact resume requires the server's snapshot step")
            spec.resume_from_step = req.expected_resume_step
        else:
            if (spec.feature_version or spec.preference is not None or req.weights_fallback_checkpoint_id is not None
                    or req.weights_fallback_checkpoint_sha256 is not None):
                if not (req.weights_fallback_checkpoint_id and req.weights_fallback_checkpoint_sha256
                        and req.weights_fallback_checkpoint_path):
                    if spec.preference is not None:
                        raise ValueError("weights_only requires a selected Policy checkpoint and digest")
                    raise ValueError("weights_only requires a selected checkpoint ID, path and digest")
                if spec.preference is None and not spec.feature_version:
                    digest = await asyncio.to_thread(sha256_file, Path(req.weights_fallback_checkpoint_path))
                    if digest != req.weights_fallback_checkpoint_sha256:
                        raise ValueError("Selected LoRA checkpoint changed")
                spec.init_checkpoint_id = req.weights_fallback_checkpoint_id
                spec.init_checkpoint_sha256 = req.weights_fallback_checkpoint_sha256
            if req.weights_fallback_checkpoint_path:
                spec.init_checkpoint_source_path = req.weights_fallback_checkpoint_path
            spec.resume_mode = "weights_only"

        if spec.preference is not None:
            # The caller trims its history on acceptance. Validate the original inputs first.
            # submit_train_job checks for concurrent changes again after this read-only probe.
            await asyncio.to_thread(self._check_preference_resume, spec)
        spec.retry_count = int(spec.retry_count) + 1
        return await self.submit_train_job(spec, previous=prev)

    def _check_preference_resume(self, spec: TrainJobSpec) -> None:
        folder = self.config.paths.jobs_root / spec.job_id
        if spec.resume_mode == "exact_state":
            latest = self.validate_resume_state_completeness(folder, len(spec.target_nodes), training=spec.training)
            if latest["step"] != spec.resume_from_step:
                raise ValueError("Flow-DPO snapshot step differs from the server")
            verify_preference_snapshot(folder / "resume_states" / latest["state_dir"], latest)
        elif sha256_file(Path(spec.init_checkpoint_source_path)) != spec.init_checkpoint_sha256:
            raise ValueError("Flow-DPO Policy checkpoint changed")
        prepare_preference(self.config.paths, spec, self._stage_init_artifact)

    async def abort_job(
        self,
        job_id: str,
        *,
        error_code: str,
        error_detail: str,
        stop_reason: str,
        terminal_status: str = "failed",
    ) -> None:
        job = self._jobs.get(job_id)
        if job is None or job.status in ("succeeded", "partial", "failed", "cancelled", "paused"):
            return
        task = self._tasks.get(job_id)
        queued_pipeline = job.kind == "eval" or job.spec.get("encoder_config") is not None
        if (queued_pipeline and job.status == "running" and task is not None
                and not task.done() and task is not asyncio.current_task()):
            # Stop from inside the GPU critical section. Never release the lock to
            # the next queued job while this container is still stopping.
            if job.run_token not in self._aborted_tokens and not task.cancelling():
                job.error_code, job.error_detail = error_code, error_detail
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            return
        self._aborted_tokens.add(job.run_token)
        if not queued_pipeline:
            job.status = terminal_status
        job.error_code = error_code
        job.error_detail = error_detail
        job.eta_seconds = job.samples_per_sec = None
        self._persist_job(job)

        # Stop running containers across all participating nodes concurrently
        stop_coros = []
        for node_id, cid in list(job.node_containers.items()):
            try:
                executor = self._executor_for(node_id)
                stop_coros.append(
                    executor.stop_container(
                        cid,
                        ContainerStopRequest(run_token=job.run_token, timeout_sec=15, reason=stop_reason),
                    )
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not issue stop to %s/%s: %s", node_id, cid, exc)
        if stop_coros:
            await asyncio.gather(*stop_coros, return_exceptions=True)

        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()

        if job.kind == "eval":
            await asyncio.to_thread(self._recover_eval_samples, job)
        if queued_pipeline:
            job.status = terminal_status

        if self._active_job_id == job_id:
            self._active_job_id = None

        await self._emit_event(
            job,
            "job_finished",
            {
                "status": terminal_status,
                "error_code": error_code,
                "error_detail": error_detail,
                **(job.progress() if job.kind == "precache" else {}),
                **({"samples": job.samples} if job.kind == "eval" else {}),
                **({"round_id": job.spec["round_id"]} if job.spec.get("round_id") else {}),
            },
        )

    # ------------------------------------------------------------------
    # Helper utilities for P0-2 / P0-3 / Preflight
    # ------------------------------------------------------------------

    def _stage_init_artifact(
        self,
        *,
        job_id: str,
        source_path: Path,
        dest_filename: str,
        label: str,
        expected_sha256: str | None = None,
        extra_meta: dict[str, Any] | None = None,
        copy_only: bool = False,
    ) -> Path:
        """Hard-link/copy an initialization artifact into jobs/<job_id>/init/ and merge manifest.json."""
        if not source_path.is_file():
            raise FileNotFoundError(f"{label} file missing on Spark-0: {source_path}")
        actual_sha = sha256_file(source_path)
        if expected_sha256 and actual_sha != expected_sha256:
            raise ValueError(f"{label} SHA256 mismatch: expected {expected_sha256}, got {actual_sha}")

        init_dir = self.config.paths.jobs_root / job_id / "init"
        init_dir.mkdir(parents=True, exist_ok=True)
        dest = init_dir / dest_filename
        if dest.exists():
            dest.unlink()
        if copy_only:
            shutil.copy2(source_path, dest)
            if sha256_file(dest) != actual_sha:
                raise ValueError(f"{label} changed while staging")
        else:
            try:
                os.link(source_path, dest)
            except OSError:
                shutil.copy2(source_path, dest)

        manifest_path = init_dir / "manifest.json"
        existing: dict[str, Any] = {}
        if manifest_path.is_file():
            try:
                loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    existing = loaded
            except (OSError, ValueError):
                existing = {}

        files_by_rel: dict[str, dict[str, Any]] = {}
        for item in existing.get("files") or []:
            if isinstance(item, dict) and item.get("rel_path"):
                files_by_rel[str(item["rel_path"])] = dict(item)
        files_by_rel[dest_filename] = {
            "rel_path": dest_filename,
            "size": dest.stat().st_size,
            "sha256": actual_sha,
        }
        merged_files = [files_by_rel[k] for k in sorted(files_by_rel.keys())]
        rev_sha = (
            actual_sha
            if len(merged_files) == 1
            else hashlib.sha256(
                json.dumps(merged_files, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
        )
        manifest = {
            **existing,
            **(extra_meta or {}),
            "revision_sha256": rev_sha,
            "files": merged_files,
        }
        _atomic_write_json(manifest_path, manifest)
        return dest

    def materialize_init_checkpoint(
        self,
        *,
        job_id: str,
        source_path: Path,
        checkpoint_id: str,
        expected_sha256: str | None = None,
    ) -> Path:
        """Copy/hard-link parent checkpoint into jobs/<job_id>/init/init_lora.safetensors (P0-3)."""
        return self._stage_init_artifact(
            job_id=job_id,
            source_path=source_path,
            dest_filename="init_lora.safetensors",
            label=f"Init checkpoint {checkpoint_id}",
            expected_sha256=expected_sha256,
            extra_meta={"source_checkpoint_id": checkpoint_id},
        )

    def materialize_training_adapter(
        self,
        *,
        job_id: str,
        source_path: Path,
    ) -> Path:
        """Copy/hard-link frozen de-distillation training adapter into jobs/<job_id>/init/training_adapter.safetensors."""
        return self._stage_init_artifact(
            job_id=job_id,
            source_path=source_path,
            dest_filename="training_adapter.safetensors",
            label="Training adapter",
            extra_meta={"training_adapter_source": str(source_path)},
        )

    @staticmethod
    def validate_resume_state_completeness(
        job_dir: Path, expected_world_size: int, *, training: TrainingHyperParams | None = None,
        identity: dict | None = None, allow_legacy: bool = True, item_count: int | None = None,
    ) -> dict[str, Any]:
        """Verify latest.json exists, lists all participating ranks, and all declared files are intact (P0-2)."""
        latest_path = job_dir / "resume_states" / "latest.json"
        if not latest_path.is_file():
            raise FileNotFoundError(f"No resume_states/latest.json found in {job_dir}")
        latest = json.loads(latest_path.read_text(encoding="utf-8"))
        if item_count is not None and (
            latest_path.is_symlink() or latest_path.parent.is_symlink() or not isinstance(latest, dict)
            or type(latest.get("step")) is not int or latest["step"] <= 0
            or latest.get("state_dir") != f"step_{latest['step']:06d}"
            or not isinstance(latest.get("complete_ranks"), list)
            or any(type(rank) is not int for rank in latest["complete_ranks"])
        ):
            raise ValueError("Invalid versioned resume manifest")
        complete_ranks = sorted(int(r) for r in latest.get("complete_ranks", []))
        expected_ranks = list(range(expected_world_size))
        if complete_ranks != expected_ranks:
            raise ValueError(
                f"Incomplete resume snapshot: complete_ranks={complete_ranks}, expected={expected_ranks}"
            )
        step_dir = job_dir / "resume_states" / str(latest["state_dir"])
        if not step_dir.is_dir():
            raise FileNotFoundError(f"Resume snapshot dir missing: {step_dir}")
        step = int(latest["step"])
        protected = guard_published_checkpoints(job_dir, resume_step=step)
        if protected or training is not None or identity is not None:
            # Older pinned trainers silently restart at step zero without trainer_meta.json.
            # Verify their actual counter before trimming anything from a protected job.
            try:
                meta = json.loads((step_dir / "trainer_meta.json").read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise RuntimeError("Cannot verify trainer step in resume snapshot") from exc
            if not isinstance(meta, dict) or meta.get("step") != step or latest["state_dir"] != f"step_{step:06d}":
                raise RuntimeError("Trainer step mismatch in resume snapshot")
            if (identity is not None and ("model_identity" in meta or not allow_legacy)
                    and meta.get("model_identity") != identity):
                raise BackendValidationError("Resume snapshot model, cache or LoRA configuration changed")
            # Legacy single-image snapshots predate batch plans.
            if training is not None and (
                "batch_plan" in meta or training.micro_batch_size != 1 or training.objective == "flow_dpo" or not allow_legacy
            ):
                expected = {
                    "world_size": expected_world_size,
                    "micro_batch_size": training.micro_batch_size,
                    "gradient_accumulation_steps": training.gradient_accumulation_steps,
                }
                if item_count is not None:
                    expected.update(samples=item_count, epochs=training.epochs, seed=training.seed)
                    config = training.model_dump(
                        exclude={"objective", "dpo_beta", "dpo_mode"} if training.objective == "sft" else set()
                    )
                    if config != meta.get("training_config"):
                        raise BackendValidationError("Resume training configuration changed")
                plan = meta.get("batch_plan")
                if not isinstance(plan, dict) or any(
                    type(plan.get(key)) is not int or plan[key] != value for key, value in expected.items()
                ):
                    raise ValueError("Resume batch plan mismatch. Start a new job from a checkpoint to change batching.")
                if item_count is not None:
                    batches = item_count // (expected_world_size * training.micro_batch_size)
                    actual_k = min(batches, training.gradient_accumulation_steps)
                    steps = batches // actual_k if actual_k else 0
                    if training.micro_batch_size > 1 or "effective_batch_size" in plan:
                        effective = expected_world_size * training.micro_batch_size * actual_k
                        if type(plan.get("effective_batch_size")) is not int or plan["effective_batch_size"] != effective:
                            raise ValueError("Resume effective batch size mismatch")
                    epoch, cursor = meta.get("epoch_index"), meta.get("micro_batch_in_epoch")
                    if (not steps or plan.get("actual_accumulation_steps") != actual_k
                            or plan.get("steps_per_epoch") != steps or type(epoch) is not int or type(cursor) is not int
                            or not 0 <= epoch < training.epochs or not 0 < cursor <= steps * actual_k
                            or cursor % actual_k or step != epoch * steps + cursor // actual_k):
                        raise ValueError("Resume batch cursor is inconsistent with the saved optimizer step")
        for rank in expected_ranks:
            rng_file = step_dir / f"random_states_{rank}.pkl"
            if not rng_file.is_file():
                raise FileNotFoundError(f"Missing rank-{rank} RNG state file in snapshot: {rng_file}")
        if item_count is not None:
            verify_snapshot_files(step_dir, latest)
        return latest

    def cleanup_resume_tail_files(self, job_dir: Path, resume_step: int) -> None:
        """Trim step > resume_step crash remnants before in-place exact_state resume."""
        guard_published_checkpoints(job_dir, resume_step=resume_step)
        metrics_path = job_dir / "metrics.jsonl"
        if metrics_path.is_file():
            raw_lines = [line for line in metrics_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            kept_lines: list[str] = []
            dropped_metrics = 0
            for line in raw_lines:
                try:
                    rec = json.loads(line)
                    if int(rec.get("step", 0)) <= resume_step:
                        kept_lines.append(line)
                    else:
                        dropped_metrics += 1
                except ValueError:
                    dropped_metrics += 1
                    continue
            # Only rewrite when tail rows exist, and replace atomically so root-owned container files
            # inside a sakana-owned job_dir never trigger in-place PermissionError.
            if dropped_metrics > 0:
                tmp_metrics = metrics_path.with_suffix(".jsonl.tmp")
                tmp_metrics.write_text("\n".join(kept_lines) + ("\n" if kept_lines else ""), encoding="utf-8")
                os.replace(tmp_metrics, metrics_path)

        ckpt_index = job_dir / "checkpoints" / "index.json"
        if ckpt_index.is_file():
            try:
                items = json.loads(ckpt_index.read_text(encoding="utf-8"))
                kept = []
                dropped_ckpts = 0
                for item in items:
                    if int(item.get("step", 0)) <= resume_step:
                        kept.append(item)
                    else:
                        dropped_ckpts += 1
                        # Never let a stale index entry point at a different step's weight.
                        name = f"step_{int(item['step']):06d}.safetensors"
                        if item.get("file_name") != name:
                            raise RuntimeError("Checkpoint filename does not match the indexed step")
                        stale = job_dir / "checkpoints" / name
                        try:
                            stale.unlink(missing_ok=True)
                        except PermissionError:
                            pass
                if dropped_ckpts > 0:
                    _atomic_write_json(ckpt_index, kept)
            except (OSError, ValueError):
                pass

        samples_dir = job_dir / "samples"
        if samples_dir.is_dir():
            for child in samples_dir.iterdir():
                if child.is_dir() and child.name.startswith("step_"):
                    suffix = child.name.split("_", 1)[1]
                    if suffix.isdigit() and int(suffix) > resume_step:
                        try:
                            delete_managed_directory(samples_dir, child.name)
                        except OSError:
                            shutil.rmtree(child, ignore_errors=True)

    async def _run_preflight_and_align_images(
        self,
        *,
        job: ManagedJobState,
        image_ref: str,
        expected_digest: str,
        min_mem_gb: float,
        require_rdma: bool,
    ) -> None:
        job.launch_image_id = None
        for node_id in job.target_nodes:
            executor = self._executor_for(node_id)
            req = PreflightRequest(
                run_token=job.run_token,
                required_image_ref=image_ref,
                expected_image_digest=expected_digest,
                min_available_mem_gb=min_mem_gb,
                min_disk_free_gb=self.config.limits.min_disk_free_gb,
                require_rdma=require_rdma,
                master_rdma_ip=self.config.network.rdma_ip,
            )
            res = await executor.preflight(req)
            if res.needs_image_pull:
                pull_res = await executor.pull_image(
                    ImagePullRequest(image_ref=image_ref, expected_digest=expected_digest)
                )
                if not pull_res.matched:
                    raise RuntimeError(
                        f"Node {node_id} image digest mismatch after pull: "
                        f"expected {expected_digest}, got {pull_res.actual_digest}"
                    )
                res = await executor.preflight(req)
            if not res.ok:
                failed = [f"{c.name}: {c.detail}" for c in res.checks if not c.ok]
                raise RuntimeError(f"Preflight failed on {node_id}: {'; '.join(failed)}")
        # The pull, if needed, has finished. A probe before this point would
        # break automatic deployment on nodes without the single-image trainer.
        job.launch_image_id = await self._inspect_launch_image(job, image_ref, expected_digest)

    async def check_precache_image(self, req: PrecacheImageRequest) -> str | None:
        """Read-only capability check for cache hits and new jobs, before the Server persists either."""
        self._validate_training_nodes(req.target_nodes)
        if req.task == "precache_val" and len(req.target_nodes) != 1:
            raise BackendValidationError("Validation prompts must be encoded on the master")
        if req.image_ref.endswith(":latest") or not re.fullmatch(r"sha256:[0-9a-f]{64}", req.expected_digest):
            raise BackendValidationError("Precache requires a pinned training image")
        try:
            image = await self._inspect_profile_image(
                req.model_profile_id, req.backend_id, req.task, req.target_nodes, req.image_ref, req.expected_digest
            )
        except (httpx.HTTPError, OSError) as exc:
            raise BackendValidationError(f"Cannot inspect precache image on all selected nodes: {exc}") from exc
        profile = self.registry.get_model(req.model_profile_id)
        if req.task == "precache_val" and profile.capabilities.feature_version:
            return self.registry.get_backend(req.backend_id).encoder_digest(profile, image)
        return None

    async def check_generation_image(self, req: GenerationImageRequest) -> str:
        """Probe the selected immutable image on all requested renderers, without starting a job."""
        self._validate_training_nodes(req.target_nodes)
        if req.image_ref.endswith(":latest") or not re.fullmatch(r"sha256:[0-9a-f]{64}", req.expected_digest):
            raise BackendValidationError("Generation requires a pinned image digest")
        image = await self._inspect_profile_image(
            req.model_profile_id, req.backend_id, req.task, req.target_nodes, req.image_ref, req.expected_digest,
            require_generation=True,
        )
        model = self.registry.get_model(req.model_profile_id)
        return self.registry.get_backend(req.backend_id).encoder_digest(model, image)

    async def _inspect_launch_image(self, job: ManagedJobState, image_ref: str, expected_digest: str) -> str:
        if job.kind == "precache":
            task = "precache_train" if job.spec["cache_type"] == "train_feature" else "precache_val"
        else:
            task = "train_dit" if job.kind == "train" else job.spec["type"]
        profile = self.registry.get_model(job.spec["model_profile_id"])
        image = await self._inspect_profile_image(
            profile.id, job.spec["backend_id"], task, job.target_nodes, image_ref, expected_digest,
            require_generation=bool(profile.capabilities.feature_version and job.kind == "eval"),
        )
        if job.kind == "eval" and profile.capabilities.feature_version:
            backend = self.registry.get_backend(job.spec["backend_id"])
            if backend.encoder_digest(profile, image) != job.spec.get("encoder_image_digest"):
                raise BackendValidationError("Generation encoder changed since submission")
        return image.image_id

    async def _inspect_profile_image(
        self, model_profile_id: str, backend_id: str, task: str, nodes: list[str], image_ref: str, expected_digest: str,
        *, require_generation: bool = False,
    ) -> TrainingImageInfo:
        profile = self.registry.get_model(model_profile_id)
        backend = self.registry.get_backend(backend_id)
        backend.validate_task(profile, task)
        if profile.id != backend.legacy_profile and not re.fullmatch(r"sha256:[0-9a-f]{64}", expected_digest):
            raise BackendValidationError(f"{profile.id} requires a pinned image digest")

        master = None
        for node in nodes:
            try:
                image = await self._executor_for(node).inspect_training_image(image_ref)
            except httpx.HTTPStatusError as exc:
                # Pre-inspection H3 workers already verified the same digest at
                # preflight. Launch the immutable Master ID, never an unchecked tag.
                if (exc.response.status_code == 404 and master and profile.id == backend.legacy_profile
                        and re.fullmatch(r"sha256:[0-9a-f]{64}", expected_digest)):
                    continue
                raise
            if image is None:
                raise BackendValidationError(f"Cannot inspect {image_ref} on {node}")
            if expected_digest not in ("any", "", image.image_digest):
                raise BackendValidationError(f"{node} image digest mismatch for {image_ref}")
            if master and image.image_id != master.image_id:
                raise BackendValidationError(f"{node} and master have different local image IDs")
            try:
                backend.validate_image(profile, task, image)
                if require_generation:
                    if task == "train_dit":
                        # The P3 trainer supports only local, unguided validation.
                        backend.validate_image(profile, "evaluation", image)
                    if master and backend.encoder_digest(profile, master) != backend.encoder_digest(profile, image):
                        raise BackendValidationError("Generation encoder differs between nodes")
            except BackendValidationError as exc:
                raise BackendValidationError(f"{node}: {exc}") from exc
            if master is None:
                master = image
        if master is None:
            raise BackendValidationError("Image inspection requires at least one node")
        return master

    async def _recheck_launch_image(self, job: ManagedJobState, image_ref: str, expected_digest: str) -> None:
        if job.launch_image_id and job.launch_image_id != await self._inspect_launch_image(job, image_ref, expected_digest):
            raise BackendValidationError(f"Image changed during synchronization: {image_ref}")

    async def _transition_stage(self, job: ManagedJobState, to_stage: str, reason: str = "") -> None:
        prev = job.current_stage
        job.current_stage = to_stage
        job.last_progress_monotonic = time.monotonic()
        await self._emit_event(job, "stage_changed", {"from_stage": prev, "to_stage": to_stage, "reason": reason})

    # ------------------------------------------------------------------
    # Precache pipeline (train_feature dual-node / val_prompt Master-only)
    # ------------------------------------------------------------------

    async def _inspect_shards(
        self, spec: PrecacheJobSpec, total: int, *, verify: bool = False, merged: bool = False
    ) -> list[PrecacheShardStatus]:
        nodes = spec.target_nodes
        cache_key = None
        if verify and spec.feature_version:
            backend = self.registry.get_backend(spec.backend_id)
            cache_key = backend.compute_cache_key(spec, self.registry.get_model(spec.model_profile_id))
        checks = [
            (node, PrecacheShardRequest(
                feature_cache_id=spec.feature_cache_id, rank=rank, cache_key=cache_key,
                expected_count=shard_size(total, len(nodes), rank), verify=verify,
            ))
            for rank, owner in enumerate(nodes)
            for node in (nodes if merged else [owner])
        ]
        executors = [self._executor_for(node) for node, _ in checks]
        results = await asyncio.gather(*(
            ex.inspect_precache_shard(req) for ex, (_, req) in zip(executors, checks)
        ))
        for (node, req), status in zip(checks, results):
            if status.unexpected_count:
                raise RuntimeError(f"Unexpected .pth files in {node}/shard_{req.rank}, refusing to mix caches")
            if merged and (status.completed != req.expected_count or (req.rank == 0 and not status.empty_prompt_ready)):
                raise RuntimeError(f"Incomplete merged cache on {node}/shard_{req.rank}")
        return list(results)

    async def _stop_encoders(self, job: ManagedJobState, reason: str) -> None:
        async def stop(node: str, cid: str) -> None:
            result = await self._executor_for(node).stop_container(
                cid, ContainerStopRequest(run_token=job.run_token, timeout_sec=15, reason=reason)
            )
            if result.state not in ("exited", "missing"):
                raise RuntimeError(f"Unable to stop encoder on {node}")

        await asyncio.gather(*(stop(n, cid) for n, cid in job.node_containers.items()))
        job.node_containers.clear()

    async def _pause_encoding(self, job: ManagedJobState, spec: PrecacheJobSpec) -> None:
        await self._stop_encoders(job, reason="user_pause")
        shards = await self._inspect_shards(spec, job.total_count, verify=True)
        job.processed_count = sum(s.completed for s in shards)
        job.samples_per_sec = job.eta_seconds = None
        job.status = "paused"
        await self._emit_event(job, "job_finished", {"status": "paused", **job.progress()})

    async def _monitor_encoding(self, job: ManagedJobState, spec: PrecacheJobSpec) -> bool:
        rate = EncodingRate(job.total_count, len(job.target_nodes))
        last_emit = 0.0
        while True:
            if job.status == "pausing":
                await self._pause_encoding(job, spec)
                return False
            statuses = await asyncio.gather(*(
                self._executor_for(n).container_status(cid) for n, cid in job.node_containers.items()
            ))
            if job.status == "pausing":
                continue
            for (node, _), status in zip(job.node_containers.items(), statuses):
                if status.state in ("exited", "missing") and status.classification != "succeeded":
                    raise RuntimeError(f"Node {node} encoder failed ({status.classification}, "
                                       f"exit={status.exit_code}, oom={status.oom_killed}): {status.tail_logs[-400:]}")
            done = all(st.state == "exited" for st in statuses)
            shards = await self._inspect_shards(spec, job.total_count)
            counts = [s.completed for s in shards]
            now = time.monotonic()
            if sum(counts) > job.processed_count:
                job.last_progress_monotonic = now
            job.processed_count = sum(counts)
            job.samples_per_sec, job.eta_seconds = rate.update(now, counts)
            if done or now - last_emit >= 4:
                await self._emit_event(job, "precache_progress", job.progress())
                last_emit = now
            if job.status == "pausing":
                continue
            if done:
                return True
            await asyncio.sleep(2.0)

    @staticmethod
    def _validate_finished_shards(shards: list[PrecacheShardStatus], total: int) -> None:
        if sum(s.completed for s in shards) != total or not shards[0].empty_prompt_ready:
            raise RuntimeError("Incomplete or corrupt training features or empty prompt after encoding")

    async def _run_precache_pipeline(self, job: ManagedJobState, spec: PrecacheJobSpec) -> None:
        async with self._cluster_lock:
            if job.status in ("failed", "cancelled"):
                return
            self._active_job_id = job.job_id
            job.last_progress_monotonic = time.monotonic()
            job.status = "running"
            self._persist_job(job)
            try:
                model = self.registry.get_model(spec.model_profile_id)
                backend = self.registry.get_backend(spec.backend_id)
                cache_key = backend.compute_cache_key(spec, model)

                # Check the shared store after obtaining the cluster lease. An
                # earlier queued collection may just have encoded the same keys.
                v2 = spec.encoder_config is not None
                entries, missing = [], []
                if v2:
                    marker = self.config.paths.model_root / spec.model_id / ".verified"
                    if not spec.model_revision_sha256 or marker.read_text().strip() != spec.model_revision_sha256:
                        raise ValueError("Model revision changed before prompt encoding")
                    async with self._val_cache_lock:
                        entries, missing = await asyncio.to_thread(plan_embeddings, self.config.paths.val_cache_root, spec)
                    job.total_count = len(spec.prompts or ())
                    hits = {entry["encoding_key"] for entry in entries}
                    job.processed_count = sum(p.encoding_key in hits for p in spec.prompts or ())
                    if missing and spec.reuse_only:
                        raise RuntimeError(f"Cannot reuse {len(missing)} missing or invalid validation embeddings")
                if not v2 or missing:
                    await self._transition_stage(job, "P_PREFLIGHT")
                    await self._run_preflight_and_align_images(
                        job=job,
                        image_ref=spec.trainer_image.image_ref,
                        expected_digest=spec.trainer_image.expected_digest,
                        min_mem_gb=model.memory.precache_peak_gb,
                        require_rdma=len(spec.target_nodes) > 1,
                    )

                job_output_dir = self.config.paths.jobs_root / spec.job_id
                job_output_dir.mkdir(parents=True, exist_ok=True)

                if spec.cache_type == "val_prompt":
                    val_dir = self.config.paths.val_cache_root / spec.feature_cache_id
                    if val_dir.is_symlink():
                        raise RuntimeError("Refusing to build a linked validation cache")
                    if not v2 or missing:
                        await self._transition_stage(job, "P_VAL_ENCODING")
                        if not v2:
                            val_dir.mkdir(parents=True, exist_ok=True)
                        ctx = PrecacheContext(
                            job=spec.model_copy(update={"prompts": missing}) if v2 else spec,
                            model=model,
                            config=self.config,
                            run_token=job.run_token,
                            world_size=1,
                            job_output_dir=job_output_dir,
                            cache_dir=val_dir,
                        )
                        launch_spec = backend.build_val_precache_container(ctx)
                        if job.launch_image_id:
                            launch_spec.image_ref = job.launch_image_id
                        cid = await self.local_executor.start_container(
                            ContainerStartRequest(run_token=job.run_token, stage="P_VAL_ENCODING", docker_spec=launch_spec)
                        )
                        job.node_containers[self.config.node_id] = cid
                        await self._wait_containers_and_enforce(job)
                    if v2:
                        async with self._val_cache_lock:
                            if missing:
                                entries, incomplete = await asyncio.to_thread(plan_embeddings, val_dir.parent, spec)
                                if incomplete:
                                    raise RuntimeError(f"Missing {len(incomplete)} validation embeddings after encoding")
                            total_bytes = publish_manifest(val_dir, spec, cache_key, entries)
                        job.processed_count = job.total_count
                    else:
                        total_bytes = sum(p.stat().st_size for p in val_dir.rglob("*") if p.is_file())
                    await self._transition_stage(job, "P_READY")
                    await self._emit_event(
                        job,
                        "feature_cache_ready",
                        {
                            "feature_cache_id": spec.feature_cache_id,
                            "cache_type": "val_prompt",
                            "cache_key": cache_key,
                            **({"embeddings": entries} if v2 else {}),
                            "resolution_profile": None,
                            "item_count": len(spec.prompts or []),
                            "total_bytes": total_bytes,
                            "synced_nodes": [self.config.node_id],
                            "mount_dir": str(val_dir),
                        },
                    )
                else:
                    assert spec.dataset_id is not None and spec.resolution_profile is not None
                    evict_lru_caches(
                        self.config.paths.cache_root,
                        self.config.limits.cache_lru_low_disk_gb,
                        protected_cache_ids={spec.feature_cache_id} | {
                            j.spec["feature_cache_id"] for j in self._jobs.values()
                            if j.status in ("paused", "failed") and j.spec.get("cache_type") == "train_feature"
                        },
                    )

                    await self._transition_stage(job, "P_SYNC")
                    master_ip = self.config.network.rdma_ip
                    rsync_port = self.config.network.rsync_port
                    for node_id in spec.target_nodes:
                        if node_id == self.config.node_id:
                            continue
                        executor = self._executor_for(node_id)
                        worker_inv = self._workers[node_id].heartbeat.inventory
                        if worker_inv.models.get(spec.model_id) != spec.model_revision_sha256:
                            sync_res = await executor.sync_pull(
                                SyncPullRequest(
                                    run_token=job.run_token,
                                    scope="model",
                                    rsync_source=f"rsync://{master_ip}:{rsync_port}/models/{spec.model_id}",
                                    target_dir=str(self.config.paths.model_root / spec.model_id),
                                    expected_manifest_sha256=spec.model_revision_sha256 or None,
                                    exclude_patterns=[".verified"],
                                )
                            )
                            if sync_res.status != "succeeded":
                                raise RuntimeError(f"Model sync to {node_id} failed: {sync_res.error}")
                        if worker_inv.datasets.get(spec.dataset_id) != (spec.dataset_manifest_sha256 or ""):
                            sync_res = await executor.sync_pull(
                                SyncPullRequest(
                                    run_token=job.run_token,
                                    scope="dataset",
                                    rsync_source=f"rsync://{master_ip}:{rsync_port}/datasets/{spec.dataset_id}",
                                    target_dir=str(self.config.paths.dataset_root / spec.dataset_id),
                                    expected_manifest_sha256=spec.dataset_manifest_sha256 or None,
                                    verify_manifest=True,
                                    write_verified_marker=True,
                                    exclude_patterns=["unpacked/", "versions/", ".verified"],
                                )
                            )
                            if sync_res.status != "succeeded":
                                raise RuntimeError(f"Dataset shard sync to {node_id} failed: {sync_res.error}")

                    # Compare the original CSV order from tar headers and captions only.
                    # Only the encoder containers materialize pending images.
                    cache_dir = self.config.paths.cache_root / spec.feature_cache_id
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    if cache_dir.is_symlink():
                        raise ValueError("Unsafe cache directory")
                    prep_req = PrepareDatasetViewRequest(
                        dataset_id=spec.dataset_id,
                        backend_id=spec.backend_id,
                        num_shards=len(spec.target_nodes),
                    )
                    # Keep the full master plan locally. Only counts and hashes cross the network.
                    plan, *workers = await asyncio.gather(
                        self.local_executor.plan_dataset_view(prep_req),
                        *(self._executor_for(node_id).prepare_dataset_view(prep_req) for node_id in spec.target_nodes[1:])
                    )
                    sample_count = plan.sample_count
                    if not sample_count or any(res.sample_count != sample_count for res in workers):
                        raise RuntimeError("Missing or inconsistent precache sample counts")
                    hashes = plan.csv_sha256
                    if len(hashes) != len(spec.target_nodes) or any(res.csv_sha256 != hashes for res in workers):
                        raise RuntimeError("Inconsistent precache CSV order or captions across nodes")
                    job.total_count = sample_count
                    await self._transition_stage(job, "P_CHECKING")
                    shards = await self._inspect_shards(spec, sample_count, verify=True)
                    job.processed_count = sum(s.completed for s in shards)
                    if not (cache_dir / ".precache.json").exists() and (
                        job.processed_count or any(s.invalid_indices or s.empty_prompt_ready for s in shards)
                    ):
                        # A v1 cache has no identity marker. Only its original
                        # persisted job, with unchanged CSVs, may adopt it.
                        view = self.config.paths.dataset_root / spec.dataset_id / "unpacked" / "views" / spec.backend_id
                        previous_csv = [view / f"metadata_shard_{r}.csv" for r in range(len(hashes))]
                        if job.run_token.endswith(":r0") or any(
                            not p.is_file() or sha256_file(p) != digest for p, digest in zip(previous_csv, hashes)
                        ):
                            raise RuntimeError("Cannot confirm original shard order. Resume the original job.")
                        for rank in range(len(shards)):
                            old = json.loads((job_output_dir / f"run_spec_rank{rank}.json").read_text(encoding="utf-8"))
                            if any(old.get(k) != v for k, v in {
                                "job_id": job.job_id, "feature_cache_id": spec.feature_cache_id,
                                "node_rank": rank, "world_size": len(shards), "dataset_id": spec.dataset_id,
                                "model_id": spec.model_id, "resolution_profile": spec.resolution_profile.model_dump(),
                                "text_encoder_precision": spec.text_encoder_precision,
                            }.items()):
                                raise RuntimeError("Original cache specification does not match")
                    await asyncio.to_thread(validate_cache_identity, self.config.paths, spec, cache_key, plan)
                    del plan
                    await self._recheck_launch_image(job, spec.trainer_image.image_ref, spec.trainer_image.expected_digest)
                    await self._transition_stage(job, "P_ENCODING")
                    await self._emit_event(job, "precache_progress", job.progress())
                    for rank, node_id in enumerate(spec.target_nodes):
                        if job.status == "pausing":
                            break
                        part = shards[rank]
                        expected = shard_size(sample_count, len(shards), rank)
                        if part.completed == expected and (rank != 0 or part.empty_prompt_ready):
                            continue
                        ctx = PrecacheContext(
                            job=spec,
                            model=model,
                            config=self.config,
                            run_token=job.run_token,
                            world_size=len(spec.target_nodes),
                            job_output_dir=job_output_dir,
                            cache_dir=cache_dir,
                            shard_plan={
                                "expected_count": expected,
                                "valid_indices": part.valid_indices,
                                "invalid_indices": part.invalid_indices,
                                "empty_prompt_ready": part.empty_prompt_ready,
                                "csv_sha256": hashes[rank],
                            },
                        )
                        launch_spec = backend.build_train_precache_container(ctx, node_rank=rank)
                        if job.launch_image_id:
                            launch_spec.image_ref = job.launch_image_id
                        executor = self._executor_for(node_id)
                        job.node_containers[node_id] = await executor.start_container(
                            ContainerStartRequest(run_token=job.run_token, stage="P_ENCODING", docker_spec=launch_spec)
                        )
                    if not await self._monitor_encoding(job, spec):
                        return
                    job.samples_per_sec = job.eta_seconds = None
                    await self._transition_stage(job, "P_VERIFYING")
                    # Inspect exit codes first, then release container layers and worker leases.
                    await self._stop_encoders(job, reason="encoding_complete")
                    self._validate_finished_shards(await self._inspect_shards(spec, sample_count, verify=True), sample_count)

                    (cache_dir / "id.txt").write_text(f"{spec.feature_cache_id}\n", encoding="utf-8")

                    # Symmetric read-only Pull merge (P_MERGING): both nodes end with shard_0 + shard_1 + empty_prompt + id.txt + .verified
                    if len(spec.target_nodes) > 1:
                        await self._transition_stage(job, "P_MERGING")
                        worker_node_id = spec.target_nodes[1]
                        worker_rec = self._workers[worker_node_id]
                        worker_exec = self._executor_for(worker_node_id)

                        # An empty worker partition does not launch an encoder or
                        # create shard_1. The worker still needs the master's cache.
                        pulls = {}
                        if shard_size(sample_count, len(spec.target_nodes), 1):
                            pull_shard = SyncPullRequest(
                                run_token=job.run_token,
                                scope="cache_shard",
                                rsync_source=(
                                    f"rsync://{worker_rec.heartbeat.rdma_ip}:{worker_rec.heartbeat.rsync_port}"
                                    f"/cache/{spec.feature_cache_id}/shard_1"
                                ),
                                target_dir=str(cache_dir / "shard_1"),
                                verify_manifest=False,
                                write_verified_marker=False,
                                exclude_patterns=["*.invalid-*"],
                            )
                            pulls[self.config.node_id] = self.local_executor.sync_pull(pull_shard)
                        pulls[worker_node_id] = worker_exec.sync_pull(
                            SyncPullRequest(
                                run_token=job.run_token,
                                scope="cache_shard",
                                rsync_source=f"rsync://{master_ip}:{rsync_port}/cache/{spec.feature_cache_id}",
                                target_dir=str(cache_dir),
                                expected_manifest_sha256=cache_key,
                                verify_manifest=False,
                                write_verified_marker=True,
                                exclude_patterns=["shard_1/", ".verified", ".pending-*/", "*.invalid-*"],
                            )
                        )
                        for node_id, result in zip(pulls, await asyncio.gather(*pulls.values())):
                            if result.status != "succeeded":
                                raise RuntimeError(f"P_MERGING failed on {node_id}: {result.error}")
                        await self._inspect_shards(spec, sample_count, verify=True, merged=True)

                    await asyncio.to_thread(verify_preference_csvs, cache_dir, cache_key)
                    (cache_dir / ".verified").write_text(f"{cache_key}\n", encoding="utf-8")
                    touch_cache_last_used(cache_dir)
                    total_bytes = sum(p.stat().st_size for p in cache_dir.rglob("*") if p.is_file())

                    await self._transition_stage(job, "P_READY")
                    await self._emit_event(
                        job,
                        "feature_cache_ready",
                        {
                            "feature_cache_id": spec.feature_cache_id,
                            "cache_type": "train_feature",
                            "cache_key": cache_key,
                            "resolution_profile": spec.resolution_profile.name,
                            "item_count": sample_count,
                            "total_bytes": total_bytes,
                            "synced_nodes": list(spec.target_nodes),
                            "mount_dir": str(cache_dir),
                        },
                    )

                job.status = "succeeded"
                self._persist_job(job)
                await self._emit_event(job, "job_finished", {
                    "status": "succeeded", "summary": {"cache_key": cache_key}, "cache_result": job.cache_result,
                })
            except asyncio.CancelledError:
                logger.info("Precache job %s cancelled", job.job_id)
                if spec.encoder_config is not None:
                    cancelled = job.error_code == "USER_CANCELLED"
                    await self.abort_job(
                        job.job_id, error_code=job.error_code or "PRECACHE_INTERRUPTED",
                        error_detail=job.error_detail or "Precache interrupted",
                        stop_reason="user_cancel" if cancelled else "stall_timeout",
                        terminal_status="cancelled" if cancelled else "failed",
                    )
            except Exception as exc:
                logger.exception("Precache job %s failed", job.job_id)
                await self.abort_job(
                    job.job_id,
                    error_code="PRECACHE_ERROR",
                    error_detail=str(exc),
                    stop_reason="peer_failed",
                )
            finally:
                if self._active_job_id == job.job_id and self._jobs.get(job.job_id) is job:
                    self._active_job_id = None

    # ------------------------------------------------------------------
    # Pure DiT Training pipeline (single stage per train_job)
    # ------------------------------------------------------------------

    async def _run_train_pipeline(self, job: ManagedJobState, spec: TrainJobSpec) -> None:
        async with self._cluster_lock:
            job.status = "running"
            self._persist_job(job)
            generation = None
            try:
                model = self.registry.get_model(spec.model_profile_id)
                backend = self.registry.get_backend(spec.backend_id)

                await self._transition_stage(job, "T_PREFLIGHT")
                await asyncio.to_thread(self._verify_training_inputs, spec)
                cache_dir = self.config.paths.cache_root / spec.train_cache_id
                if not (cache_dir / ".verified").is_file():
                    raise RuntimeError(f"Training feature cache {spec.train_cache_id} is not ready (.verified missing)")
                marker = cache_dir / ".precache.json"
                if (spec.training.objective == "sft" and marker.is_file()
                        and json.loads(marker.read_text(encoding="utf-8")).get("dataset_purpose") == "preference"):
                    raise RuntimeError("A DPO cache includes rejected images and cannot be used for SFT")
                touch_cache_last_used(cache_dir)

                if spec.validation.enabled and spec.validation.val_cache_id:
                    val_dir = self.config.paths.val_cache_root / spec.validation.val_cache_id
                    if not (val_dir / ".verified").is_file():
                        raise RuntimeError(f"Validation prompt cache {spec.validation.val_cache_id} is not ready on Spark-0")
                    if val_dir.name.startswith("vc2_"):
                        await asyncio.to_thread(self._verify_validation_manifest, spec)

                await self._run_preflight_and_align_images(
                    job=job,
                    image_ref=spec.runtime.trainer_image.image_ref,
                    expected_digest=spec.runtime.trainer_image.expected_digest,
                    min_mem_gb=model.memory.min_available_gb,
                    require_rdma=len(spec.target_nodes) > 1,
                )

                await self._transition_stage(job, "T_SYNC_ASSETS")
                job_output_dir = self.config.paths.jobs_root / spec.job_id
                job_output_dir.mkdir(parents=True, exist_ok=True)
                master_ip = self.config.network.rdma_ip
                rsync_port = self.config.network.rsync_port

                # Ensure every Worker node has both the verified base model and verified train feature cache
                master_model_rev = ""
                model_manifest_path = self.config.paths.model_root / spec.model_weights.model_id / "manifest.json"
                if model_manifest_path.is_file():
                    try:
                        master_model_rev = str(
                            json.loads(model_manifest_path.read_text(encoding="utf-8")).get("revision_sha256") or ""
                        )
                    except (OSError, ValueError):
                        master_model_rev = ""
                cache_verified_val = (cache_dir / ".verified").read_text(encoding="utf-8").strip()

                reports = {}
                if model.capabilities.feature_version:
                    req = TrainingAssetsRequest.from_job(spec)
                    checks = await asyncio.gather(*(
                        self._executor_for(node).inspect_training_assets(req) for node in spec.target_nodes
                    ))
                    reports = dict(zip(spec.target_nodes, checks, strict=True))
                    master_report = reports[self.config.node_id]
                    if (master_report.cache_error or master_report.model_error
                            or not master_report.model_fingerprint or not master_report.cache_fingerprint):
                        raise RuntimeError(master_report.model_error or master_report.cache_error or "Invalid master assets")

                for node_id in spec.target_nodes:
                    if node_id == self.config.node_id:
                        continue
                    executor = self._executor_for(node_id)
                    worker_inv = self._workers[node_id].heartbeat.inventory
                    need_model = not master_model_rev or worker_inv.models.get(spec.model_weights.model_id) != master_model_rev
                    need_cache = spec.train_cache_id not in worker_inv.caches
                    if reports:
                        local = reports[node_id]
                        need_model = local.model_error or local.model_fingerprint != master_report.model_fingerprint
                        need_cache = local.cache_error or local.cache_fingerprint != master_report.cache_fingerprint
                    if need_model:
                        sync_res = await executor.sync_pull(
                            SyncPullRequest(
                                run_token=job.run_token,
                                scope="model",
                                rsync_source=f"rsync://{master_ip}:{rsync_port}/models/{spec.model_weights.model_id}",
                                target_dir=str(self.config.paths.model_root / spec.model_weights.model_id),
                                expected_manifest_sha256=master_model_rev or None,
                                exclude_patterns=[".verified"],
                            )
                        )
                        if sync_res.status != "succeeded":
                            raise RuntimeError(f"Model sync to {node_id} failed: {sync_res.error}")
                    if need_cache:
                        sync_res = await executor.sync_pull(
                            SyncPullRequest(
                                run_token=job.run_token,
                                scope="cache_shard",
                                rsync_source=f"rsync://{master_ip}:{rsync_port}/cache/{spec.train_cache_id}",
                                target_dir=str(cache_dir),
                                expected_manifest_sha256=cache_verified_val or None,
                                verify_manifest=False,
                                write_verified_marker=True,
                                exclude_patterns=[".verified"],
                            )
                        )
                        if sync_res.status != "succeeded":
                            raise RuntimeError(f"Feature cache sync to {node_id} failed: {sync_res.error}")
                    if reports and (need_model or need_cache):
                        refreshed = await executor.inspect_training_assets(req)
                        if refreshed != master_report:
                            raise RuntimeError(f"Training assets on {node_id} still differ after synchronization")

                init_container_path: str | None = None
                training_adapter_container_path: str | None = None
                need_sync_init_dir = False
                preference_index_sha256 = None
                if spec.preference is not None:
                    preference_index_sha256 = await asyncio.to_thread(
                        prepare_preference, self.config.paths, spec, self._stage_init_artifact
                    )
                    need_sync_init_dir = True

                if spec.init_checkpoint_id and spec.init_checkpoint_source_path and spec.resume_mode != "exact_state":
                    self.materialize_init_checkpoint(
                        job_id=spec.job_id,
                        source_path=Path(spec.init_checkpoint_source_path),
                        checkpoint_id=spec.init_checkpoint_id,
                        expected_sha256=spec.init_checkpoint_sha256,
                    )
                    init_container_path = "/workspace/output/init/init_lora.safetensors"
                    need_sync_init_dir = True

                if spec.model_weights.training_adapter:
                    if spec.preference is None or spec.resume_mode == "none":
                        self.materialize_training_adapter(
                            job_id=spec.job_id,
                            source_path=Path(spec.model_weights.training_adapter),
                        )
                    training_adapter_container_path = "/workspace/output/init/training_adapter.safetensors"
                    need_sync_init_dir = True

                if need_sync_init_dir:
                    for node_id in spec.target_nodes:
                        if node_id == self.config.node_id:
                            continue
                        executor = self._executor_for(node_id)
                        sync_res = await executor.sync_pull(
                            SyncPullRequest(
                                run_token=job.run_token,
                                scope="job_init",
                                rsync_source=f"rsync://{master_ip}:{rsync_port}/jobs/{spec.job_id}/init",
                                target_dir=str(job_output_dir / "init"),
                                verify_manifest=True,
                                write_verified_marker=False,
                            )
                        )
                        if sync_res.status != "succeeded":
                            raise RuntimeError(f"Failed syncing job init artifacts to {node_id}: {sync_res.error}")

                resume_container_dir: str | None = None
                if spec.resume_mode == "exact_state":
                    latest_meta = await asyncio.to_thread(
                        self.validate_resume_state_completeness,
                        job_output_dir, len(spec.target_nodes), training=spec.training, identity=spec.model_identity(model),
                        allow_legacy=spec.model_profile_id == backend.legacy_profile,
                        item_count=spec.batch_plan_samples,
                    )
                    if latest_meta["step"] != spec.resume_from_step:
                        raise RuntimeError("Resume snapshot changed since submission")
                    state_dir_name = str(latest_meta["state_dir"])
                    if spec.preference is not None:
                        await asyncio.to_thread(
                            verify_preference_snapshot, job_output_dir / "resume_states" / state_dir_name, latest_meta
                        )
                    resume_container_dir = f"/workspace/output/resume_states/{state_dir_name}"
                    for node_id in spec.target_nodes:
                        if node_id == self.config.node_id:
                            continue
                        executor = self._executor_for(node_id)
                        sync_res = await executor.sync_pull(
                            SyncPullRequest(
                                run_token=job.run_token,
                                scope="resume_state",
                                rsync_source=f"rsync://{master_ip}:{rsync_port}/jobs/{spec.job_id}/resume_states/{state_dir_name}",
                                target_dir=str(job_output_dir / "resume_states" / state_dir_name),
                                delete_extraneous=True,
                                verify_manifest=False,
                                write_verified_marker=False,
                            )
                        )
                        if sync_res.status != "succeeded":
                            raise RuntimeError(f"Failed syncing resume_state to {node_id}: {sync_res.error}")

                if spec.validation.uses_rounds and spec.validation.val_cache_id:
                    if len(job.target_nodes) > 1 and spec.runtime.trainer_image.expected_digest == "any":
                        raise RuntimeError("Parallel validation requires a pinned image digest on both nodes")
                    if not await asyncio.to_thread(self.docker.supports_generation, spec.runtime.trainer_image.image_ref):
                        raise RuntimeError("Parallel validation requires a generation v1 training image")
                    generation = GenerationCoordinator(self, job, spec.validation.val_cache_id)
                    await generation.stage(spec.model_weights.model_id)

                # Assets may have taken a long time to sync. Pin the freshly verified ID on both nodes.
                image = await self._verify_training_batch(spec)
                if image is None:
                    ref = spec.runtime.trainer_image
                    await self._recheck_launch_image(job, ref.image_ref, ref.expected_digest)
                else:
                    if job.launch_image_id and job.launch_image_id != image.image_id:
                        raise BackendValidationError("Training image changed during synchronization")
                    job.launch_image_id = image.image_id
                if (spec.preference is not None or model.capabilities.feature_version) and spec.resume_mode == "exact_state":
                    self.cleanup_resume_tail_files(job_output_dir, spec.resume_from_step)
                # Measure offsets after trimming the failed attempt, including non-parallel DPO restarts.
                if generation or ((spec.preference or model.capabilities.feature_version) and spec.resume_mode != "none"):
                    snapshot_before_training(self.config, job, backend)
                await self._transition_stage(job, "T_TRAINING")
                world_size = len(spec.target_nodes)
                for rank, node_id in enumerate(spec.target_nodes):
                    ctx = TrainJobContext(
                        job=spec,
                        model=model,
                        config=self.config,
                        run_token=job.run_token,
                        job_output_dir=job_output_dir,
                        init_lora_container_path=init_container_path,
                        training_adapter_container_path=training_adapter_container_path,
                        resume_state_container_dir=resume_container_dir,
                        preference_index_sha256=preference_index_sha256,
                    )
                    launch_spec = backend.build_train_container(ctx, node_rank=rank, world_size=world_size)
                    if job.launch_image_id:
                        launch_spec.image_ref = job.launch_image_id
                    executor = self._executor_for(node_id)
                    cid = await executor.start_container(
                        ContainerStartRequest(
                            run_token=job.run_token,
                            stage="T_TRAINING",
                            docker_spec=launch_spec,
                        )
                    )
                    job.node_containers[node_id] = cid
                    if generation:
                        self._persist_job(job)
                self._persist_job(job)

                if generation:
                    await self._monitor_with_generation(job, job_output_dir, backend, generation)
                else:
                    await self._monitor_training_until_done(job, job_output_dir, backend)

                await self._transition_stage(job, "T_PUBLISHING")
                artifacts = backend.collect_artifacts(job_output_dir)
                job.status = "succeeded"
                job.current_stage = "T_SUCCEEDED"
                self._persist_job(job)
                await self._emit_event(
                    job,
                    "job_finished",
                    {
                        "status": "succeeded",
                        "summary": {
                            "checkpoints": len(artifacts.checkpoints),
                            "sample_steps": len(artifacts.samples) if not generation else len(list(generation.state.glob("*.json"))),
                        },
                    },
                )
            except asyncio.CancelledError:
                logger.info("Train job %s cancelled", job.job_id)
            except Exception as exc:
                logger.exception("Train job %s failed", job.job_id)
                await self.abort_job(
                    job.job_id,
                    error_code="TRAIN_ERROR",
                    error_detail=str(exc),
                    stop_reason="peer_failed",
                )
            finally:
                if generation:
                    await generation.release()
                if self._active_job_id == job.job_id:
                    self._active_job_id = None

    async def _monitor_with_generation(self, job, output, backend, coordinator):
        """Validation decisions must not queue behind metrics or call back into the cluster lock."""
        control = asyncio.create_task(coordinator.monitor_validation())
        training = asyncio.create_task(self._monitor_training_until_done(job, output, backend))
        try:
            done, _ = await asyncio.wait((training, control), return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        finally:
            for task in (control, training):
                task.cancel()
            await asyncio.gather(control, training, return_exceptions=True)
        await self._stop_encoders(job, "training_complete")
        await coordinator.drain()

    async def _resume_generation_training(self, job, spec):
        async with self._cluster_lock:
            coordinator = GenerationCoordinator(self, job, spec.validation.val_cache_id)
            try:
                coordinator.recover()
                await self._wait_for_recovered_workers(job)
                backend = self.registry.get_backend(spec.backend_id)
                if job.current_stage == "T_UPLOADING":
                    await coordinator.drain()
                else:
                    await self._monitor_with_generation(job, self.config.paths.jobs_root / job.job_id, backend, coordinator)
                job.status = "succeeded"
                job.current_stage = "T_SUCCEEDED"
                await self._emit_event(job, "job_finished", {"status": "succeeded"})
            except Exception as exc:
                logger.exception("Could not recover generation for %s", job.job_id)
                await self.abort_job(job.job_id, error_code="TRAIN_RECOVERY_ERROR",
                                     error_detail=str(exc), stop_reason="peer_failed")
            finally:
                await coordinator.release()
                if self._active_job_id == job.job_id:
                    self._active_job_id = None

    async def _wait_for_recovered_workers(self, job):
        deadline = time.monotonic() + self.config.limits.heartbeat_timeout_sec
        while any(node != self.config.node_id and node not in self._workers for node in job.target_nodes):
            if time.monotonic() >= deadline:
                raise RuntimeError("Timed out waiting for recovered generation workers")
            await asyncio.sleep(0.5)

    def _recover_eval_samples(self, job: ManagedJobState) -> None:
        """Retain completed rows even if the process stopped before its next poll."""
        if job.spec.get("round_id") or not job.node_containers:
            return
        try:
            spec = EvalJobSpec.model_validate(job.spec)
            if spec.job_id != job.job_id or job.run_token != f"{spec.job_id}:r{spec.retry_count}":
                return
            output = evaluation_output(self.config, spec)
            job.samples.extend(collect_eval_results(output, spec, job.samples))
            job.processed_count = len(job.samples)
        except (KeyError, OSError, TypeError, ValueError, RuntimeError) as exc:
            logger.warning("Cannot read interrupted evaluation %s: %s", job.job_id, exc)

    async def _run_generation_eval(
        self, job: ManagedJobState, spec: EvalJobSpec, coordinator: GenerationCoordinator, *, recovering: bool
    ) -> None:
        assert spec.round_id
        if recovering:
            coordinator.recover()
            await self._wait_for_recovered_workers(job)
            if spec.round_id not in coordinator.pending:
                raise RuntimeError("Interrupted before evaluation dispatch")
        else:
            model = self.registry.get_model(spec.model_profile_id)
            seed_override = any("cache_seed" in image.params for image in spec.images)
            job.target_nodes = evaluation_nodes(
                self, spec.node_mode, len(spec.images), model.memory.min_available_gb,
                seed_override=seed_override, batch=spec.type == "batch", visual=bool(spec.prompts[0].mode),
            )
            await self._transition_stage(job, "E_PREFLIGHT")

            async def prepare():
                if len(job.target_nodes) > 1 and spec.trainer_image.expected_digest == "any":
                    raise RuntimeError("Dual generation requires a pinned image digest")
                # Only a remote renderer needs the checkpoint in the rsync tree.
                stage_weights = not spec.base_only and (spec.checkpoint is None or len(job.target_nodes) > 1)
                container = await asyncio.to_thread(
                    build_eval_container, self.config, spec, model, token=job.run_token, stage_weights=stage_weights,
                )
                await self._run_preflight_and_align_images(
                    job=job, image_ref=spec.trainer_image.image_ref, expected_digest=spec.trainer_image.expected_digest,
                    min_mem_gb=model.memory.min_available_gb, require_rdma=False,
                )
                await coordinator.stage(
                    spec.model_id, revision=spec.model_revision_sha256,
                    asset=evaluation_weights(self.config, spec) if stage_weights else None,
                    asset_sha=spec.lora_sha256 if stage_weights else None, seed_override=seed_override,
                )
                await self._recheck_launch_image(job, spec.trainer_image.image_ref, spec.trainer_image.expected_digest)
                if job.launch_image_id:
                    container.image_ref = job.launch_image_id
                return container

            try:
                launch = await prepare()
            except Exception as exc:
                if spec.node_mode != "auto" or len(job.target_nodes) < 2:
                    raise
                # Only before dispatch: no node has been handed an image ID yet.
                logger.warning("Auto generation falling back to one node during preparation: %s", exc)
                await coordinator.release()
                job.target_nodes = [self.config.node_id]
                launch = await prepare()
            await coordinator.distribute(spec.round_id, spec.images)
            await self._transition_stage(job, "E_GENERATING")
            await coordinator.launch(spec.round_id, lambda _node, _rid: launch)
        await coordinator.watch_renderers()
        if len(job.samples) != job.total_count:
            raise RuntimeError("Evaluation acknowledgement count does not match the assigned images")
        good = sum(s["status"] == "succeeded" for s in job.samples)
        job.status = "succeeded" if good == job.total_count else "partial" if good else "failed"
        job.current_stage = "E_" + job.status.upper()
        if good != job.total_count:
            job.error_code = "EVAL_SAMPLE_ERROR"
            job.error_detail = f"{job.total_count - good} of {job.total_count} images failed"
        await self._emit_event(job, "job_finished", {
            "status": job.status, "samples": job.samples, "round_id": spec.round_id,
            "error_code": job.error_code, "error_detail": job.error_detail,
        })

    async def _run_eval_pipeline(self, job: ManagedJobState, spec: EvalJobSpec, *, recovering: bool = False) -> None:
        async with self._cluster_lock:
            self._active_job_id = job.job_id
            job.status = "running"
            coordinator = None
            try:
                if spec.round_id:
                    coordinator = GenerationCoordinator(self, job, spec.val_cache_id)
                    await self._run_generation_eval(job, spec, coordinator, recovering=recovering)
                    return
                await self._transition_stage(job, "E_PREFLIGHT")
                model = self.registry.get_model(spec.model_profile_id)
                launch = await asyncio.to_thread(build_eval_container, self.config, spec, model)
                await self._run_preflight_and_align_images(
                    job=job, image_ref=spec.trainer_image.image_ref,
                    expected_digest=spec.trainer_image.expected_digest,
                    min_mem_gb=model.memory.min_available_gb, require_rdma=False,
                )
                if job.launch_image_id:
                    launch.image_ref = job.launch_image_id
                await self._transition_stage(job, "E_GENERATING")
                evaluation_output(self.config, spec, require_empty=True)
                cid = await self.local_executor.start_container(
                    ContainerStartRequest(run_token=job.run_token, stage=job.current_stage, docker_spec=launch)
                )
                job.node_containers[self.config.node_id] = cid
                self._persist_job(job)
                while True:
                    status = await self.local_executor.container_status(cid)
                    output = evaluation_output(self.config, spec)
                    for row in await asyncio.to_thread(collect_eval_results, output, spec, job.samples):
                        job.samples.append(row)
                        job.processed_count = len(job.samples)
                        job.last_progress_monotonic = time.monotonic()
                        await self._emit_event(job, "eval_sample", row)
                    if status.state in ("exited", "missing"):
                        if status.classification != "succeeded":
                            raise RuntimeError(f"Evaluation {status.classification}: {status.tail_logs[-600:]}")
                        if job.processed_count != job.total_count:
                            raise RuntimeError("Evaluation finished without reporting every requested prompt")
                        break
                    await asyncio.sleep(1)

                await asyncio.to_thread(self.docker.cleanup_zombies, set(), target_run_token=job.run_token)
                job.node_containers.clear()
                count = sum(s["status"] == "succeeded" for s in job.samples)
                job.status = "succeeded" if count == job.total_count else "partial" if count else "failed"
                job.current_stage = "E_" + job.status.upper()
                if count < job.total_count:
                    job.error_code = "EVAL_SAMPLE_ERROR"
                    job.error_detail = f"{job.total_count - count} of {job.total_count} prompts failed"
                await self._emit_event(job, "job_finished", {
                    "status": job.status, "samples": job.samples,
                    "error_code": job.error_code, "error_detail": job.error_detail,
                })
            except asyncio.CancelledError:
                cancelled = job.error_code == "USER_CANCELLED"
                await self.abort_job(
                    job.job_id, error_code=job.error_code or "EVAL_INTERRUPTED",
                    error_detail=job.error_detail or "Evaluation interrupted",
                    stop_reason="user_cancel" if cancelled else "stall_timeout",
                    terminal_status="cancelled" if cancelled else "failed",
                )
            except Exception as exc:
                logger.exception("Independent evaluation %s failed", job.job_id)
                await self.abort_job(job.job_id, error_code="EVAL_ERROR", error_detail=str(exc), stop_reason="peer_failed")
            finally:
                if coordinator:
                    await coordinator.release()
                if self._active_job_id == job.job_id:
                    self._active_job_id = None

    async def _wait_containers_and_enforce(self, job: ManagedJobState) -> None:
        while True:
            statuses = []
            for node_id, cid in list(job.node_containers.items()):
                status = await self._executor_for(node_id).container_status(cid)
                statuses.append((node_id, status))
                if status.state in ("exited", "missing") and status.classification != "succeeded":
                    raise RuntimeError(
                        f"Node {node_id} container failed ({status.classification}, exit={status.exit_code}, "
                        f"oom={status.oom_killed}): {status.tail_logs[-400:]}"
                    )
            if all(st.state == "exited" and st.classification == "succeeded" for _, st in statuses):
                return
            await asyncio.sleep(2.0)

    async def _monitor_training_until_done(self, job: ManagedJobState, job_output_dir: Path, backend: Any) -> None:
        metrics_file = job_output_dir / "metrics.jsonl"
        baseline = training_baseline(self.config, job)
        metrics_offset = baseline.get("offset", 0)
        seen_ckpt_steps: set[int] = set()
        seen_resume_step: int = -1
        seen_sample_manifests = {int(k): v for k, v in baseline.get("samples", {}).items()}
        pending_points: list[MetricPoint] = []
        last_total_steps = 0
        last_flush = time.monotonic()

        async def emit_samples(manifests: list[dict[str, Any]]) -> None:
            if uses_training_rounds(job):
                # Generation results have their own authenticated ID-based write path.
                return
            for manifest in manifests:
                step = int(manifest["step"])
                # A weights-only restart can overwrite the same step in place.
                created = manifest.get("created_at")
                if step in seen_sample_manifests and seen_sample_manifests[step] == created:
                    continue
                seen_sample_manifests[step] = created
                job.last_progress_monotonic = time.monotonic()
                payload = await asyncio.to_thread(training_sample_payload, job_output_dir, manifest)
                await self._emit_event(job, "validation_samples", payload)

        while True:
            # 1. Read appended metrics.jsonl rows
            if metrics_file.is_file():
                with metrics_file.open("r", encoding="utf-8") as handle:
                    handle.seek(metrics_offset)
                    for line in handle:
                        if not line.strip():
                            continue
                        try:
                            rec = json.loads(line)
                            last_total_steps = int(rec.get("total_steps", last_total_steps))
                            pending_points.append(
                                MetricPoint(
                                    ts=str(rec.get("ts") or utc_now_iso()),
                                    step=int(rec["step"]),
                                    epoch=float(rec["epoch"]),
                                    loss=float(rec["loss"]),
                                    ema_loss=float(rec["ema_loss"]) if rec.get("ema_loss") is not None else None,
                                    dpo=rec.get("dpo"),
                                    lr=float(rec["lr"]),
                                    step_time_sec=rec.get("step_time_sec"),
                                    samples_per_sec=rec.get("samples_per_sec"),
                                )
                            )
                            job.last_progress_monotonic = time.monotonic()
                        except (ValueError, KeyError):
                            continue
                    metrics_offset = handle.tell()

            # Flush batched metrics every 5 steps or 10 seconds
            now = time.monotonic()
            if pending_points and (len(pending_points) >= 5 or (now - last_flush) >= 10.0):
                last_pt = pending_points[-1]
                remaining = max(0, last_total_steps - last_pt.step)
                eta = int(remaining * (last_pt.step_time_sec or 0.0)) if last_pt.step_time_sec else None
                batch_payload = MetricBatchPayload(
                    total_steps=last_total_steps,
                    eta_seconds=eta,
                    points=pending_points,
                    nodes=await self._collect_node_metric_snapshots(job.target_nodes),
                )
                await self._emit_event(job, "metric_batch", batch_payload.model_dump())
                pending_points = []
                last_flush = now

            # 2. Detect newly saved checkpoints, rolling resume_states, and 6-step validation samples
            artifacts = backend.collect_artifacts(job_output_dir)
            for ckpt in artifacts.checkpoints:
                step = int(ckpt["step"])
                if baseline.get("checkpoints", {}).get(str(step)) == ckpt:
                    continue
                if step not in seen_ckpt_steps:
                    seen_ckpt_steps.add(step)
                    job.last_progress_monotonic = time.monotonic()
                    await self._emit_event(job, "checkpoint_saved", ckpt)

            if artifacts.latest_resume_state and artifacts.latest_resume_state != baseline.get("resume"):
                rstep = int(artifacts.latest_resume_state.get("step", -1))
                if rstep > seen_resume_step:
                    seen_resume_step = rstep
                    await self._emit_event(job, "resume_state_saved", artifacts.latest_resume_state)

            await emit_samples(artifacts.samples)

            # 3. Poll all nodes' container states using 4-tier exit attribution
            statuses = []
            for node_id, cid in list(job.node_containers.items()):
                status = await self._executor_for(node_id).container_status(cid)
                statuses.append((node_id, status))
                if status.state in ("exited", "missing") and status.classification != "succeeded":
                    err_code = status.classification.upper()
                    await self.abort_job(
                        job.job_id,
                        error_code=err_code,
                        error_detail=(
                            f"Node {node_id} exited ({status.classification}, exit={status.exit_code}, "
                            f"oom_killed={status.oom_killed}): {status.tail_logs[-600:]}"
                        ),
                        stop_reason="peer_failed",
                    )
                    raise asyncio.CancelledError()

            if all(st.state == "exited" and st.classification == "succeeded" for _, st in statuses):
                # A final manifest can land between the artifact scan and container exit.
                await emit_samples(backend.collect_artifacts(job_output_dir).samples)
                if pending_points:
                    batch_payload = MetricBatchPayload(
                        total_steps=last_total_steps,
                        eta_seconds=0,
                        points=pending_points,
                        nodes=await self._collect_node_metric_snapshots(job.target_nodes),
                    )
                    await self._emit_event(job, "metric_batch", batch_payload.model_dump())
                return

            await asyncio.sleep(2.0)

    async def _collect_node_metric_snapshots(self, target_nodes: list[str]) -> dict[str, NodeMetricsSnapshot]:
        master_hw = await self._master_hardware() if self.config.node_id in target_nodes else None
        out: dict[str, NodeMetricsSnapshot] = {}
        for node_id in target_nodes:
            if node_id == self.config.node_id and master_hw is not None:
                hw = master_hw
            elif node_id in self._workers:
                hw = self._workers[node_id].heartbeat.hardware
            else:
                continue
            out[node_id] = NodeMetricsSnapshot(
                mem_used_gb=round(max(0.0, hw.mem_total_gb - hw.mem_available_gb), 2),
                gpu_util_pct=hw.gpu_util_pct,
                temp_c=hw.gpu_temp_c,
            )
        return out
