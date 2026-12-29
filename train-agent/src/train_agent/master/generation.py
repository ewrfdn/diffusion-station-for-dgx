"""Coordinate server-issued generation rounds without owning their business data."""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import httpx

from ..generation_inputs import (
    ROUND_RE,
    inputs_dir,
    prepare_round,
    release_inputs,
    run_dir,
    run_key,
    stage_inputs,
    state_dir,
    write_json,
)
from ..models import (
    ContainerLaunchSpec,
    ContainerStartRequest,
    ContainerStopRequest,
    GenerationItem,
    SyncPullRequest,
)
from ..plugins.backends.val_cache import digest

if TYPE_CHECKING:
    from .orchestrator import JobOrchestrator, ManagedJobState

logger = logging.getLogger(__name__)


class IndependentRenderer(Protocol):
    """Build the independent renderer for a node's assigned images."""

    def __call__(self, node_id: str, round_id: str) -> ContainerLaunchSpec: ...


def split_items(items: list[GenerationItem], nodes: list[str]) -> dict[str, list[GenerationItem]]:
    if not nodes or len(set(nodes)) != len(nodes):
        raise ValueError("Invalid generation node list")
    if len({image.generated_image_id for image in items}) != len(items):
        raise ValueError("Duplicate image IDs")
    return {node: items[rank::len(nodes)] for rank, node in enumerate(nodes)}


def _minimum_worker_version(seed_override: bool, batch: bool, visual: bool) -> tuple[int, int]:
    if visual:
        return 0, 7
    if batch:
        return 0, 4
    return (0, 3) if seed_override else (0, 2)


def evaluation_nodes(
    orch: JobOrchestrator, mode: str, count: int, min_mem_gb: float, *, seed_override: bool = False,
    batch: bool = False, visual: bool = False,
) -> list[str]:
    config = orch.config
    nodes = [config.node_id]
    if mode == "single" or count <= 1:
        return nodes
    for node, record in sorted(orch._workers.items()):
        hb = record.heartbeat
        if (node == config.node_id or hb.active_task is not None
                or time.monotonic() - record.last_seen_monotonic > config.limits.heartbeat_timeout_sec
                or hb.hardware.mem_available_gb < min_mem_gb
                or hb.hardware.disk_free_gb < config.limits.min_disk_free_gb
                or not supports_rounds(hb.agent_version, seed_override=seed_override, batch=batch, visual=visual)):
            continue
        nodes.append(node)
        break
    if mode == "dual" and len(nodes) == 1:
        version = ".".join(map(str, _minimum_worker_version(seed_override, batch, visual)))
        raise RuntimeError(f"Dual generation requires an online, idle Worker >= {version} with enough memory and disk")
    return nodes


def supports_rounds(version: str, *, seed_override: bool = False, batch: bool = False, visual: bool = False,
                    training_images: bool = False) -> bool:
    try:
        minimum = (0, 8) if training_images else _minimum_worker_version(seed_override, batch, visual)
        return tuple(int(i) for i in version.split(".")[:2]) >= minimum
    except ValueError:
        return False


def snapshot_before_training(config, job, backend) -> dict:
    """Exclude the previous weights-only execution's append-only metrics and artifact index."""
    paths = config.paths.jobs_root / job.job_id
    metrics = paths / "metrics.jsonl"
    old = backend.collect_artifacts(paths)
    baseline = {
        "offset": metrics.stat().st_size if metrics.is_file() else 0,
        "checkpoints": {str(row["step"]): row for row in old.checkpoints},
        "resume": old.latest_resume_state,
    }
    if job.spec.get("preference") or job.spec.get("feature_version"):
        baseline["samples"] = {str(row["step"]): row.get("created_at") for row in old.samples}
    write_json(state_dir(config, job.run_token) / "initial" / "artifacts.json", baseline)
    return baseline


def uses_training_rounds(job) -> bool:
    cfg = job.spec.get("validation", {})
    return bool(cfg.get("parallel_generation") or cfg.get("image_conditioning"))


def training_baseline(config, job) -> dict:
    if not (uses_training_rounds(job)
            or job.spec.get("preference") or job.spec.get("feature_version")):
        return {}
    path = state_dir(config, job.run_token) / "initial" / "artifacts.json"
    return json.loads(path.read_text("utf-8")) if path.is_file() else {}


class GenerationCoordinator:
    """One coordinator per execution token. Round files survive agent restarts."""

    def __init__(self, orch: JobOrchestrator, job: ManagedJobState, cache_id: str):
        self.orch = orch
        self.config = orch.config
        self.job = job
        self.cache_id = cache_id
        self.work = run_dir(self.config, job.run_token)
        self.state = state_dir(self.config, job.run_token)
        self.pending: dict[str, set[str]] = {}
        self._decided: set[str] = set()
        self._prepared_nodes: set[str] = set()
        self._abandoned: dict[str, dict] = {}

    def _current(self) -> None:
        if (self.job.status != "running" or self.orch._jobs.get(self.job.job_id) is not self.job
                or self.job.run_token in self.orch._aborted_tokens):
            raise asyncio.CancelledError

    async def stage(self, model_id: str, *, revision: str | None = None,
                    asset: Path | None = None, asset_sha: str | None = None,
                    seed_override: bool = False) -> None:
        token = self.job.run_token
        config = self.config
        info = await asyncio.to_thread(stage_inputs, config, token, self.cache_id, model_id, asset, asset_sha)
        base = f"rsync://{config.network.rdma_ip}:{config.network.rsync_port}"
        for node in self.job.target_nodes:
            if node == config.node_id:
                continue
            self._current()
            hb = self.orch._workers[node].heartbeat
            if not supports_rounds(
                hb.agent_version, seed_override=seed_override, batch=self.job.spec.get("type") == "batch",
                visual=any(p.get("image_sha256s") for p in self.job.spec.get("prompts") or []),
                training_images=bool(self.job.spec.get("validation", {}).get("image_conditioning")),
            ):
                raise RuntimeError(f"Update the Worker agent on {node} before using parallel generation")
            worker = self.orch._executor_for(node)
            # Training already synchronized its model. Every independent evaluation
            # needs the selected base on the Worker, even without any LoRA file.
            if self.job.kind == "eval" and (not revision or hb.inventory.models.get(model_id) != revision):
                result = await worker.sync_pull(SyncPullRequest(
                    run_token=token, scope="model", rsync_source=f"{base}/models/{model_id}",
                    target_dir=str(config.paths.model_root / model_id), expected_manifest_sha256=revision,
                    exclude_patterns=[".verified"],
                ))
                if result.status != "succeeded":
                    raise RuntimeError(f"Model sync to {node} failed: {result.error}")
            self._prepared_nodes.add(node)
            result = await worker.sync_pull(SyncPullRequest(
                run_token=token, scope="generation_input",
                rsync_source=f"{base}/generation-inputs/{run_key(token)}",
                target_dir=str(inputs_dir(config, token)), write_verified_marker=False, verify_manifest=False,
            ))
            if result.status != "succeeded":
                raise RuntimeError(f"Generation inputs failed to sync to {node}: {result.error}")
            await worker.verify_generation_inputs(info)

    async def distribute(self, rid: str, items: list[GenerationItem]) -> None:
        self._current()
        if not ROUND_RE.fullmatch(rid) or not items:
            raise ValueError("Invalid or empty generation round")
        plans = split_items(items, self.job.target_nodes)
        cfg = self.job.spec.get("validation", {})
        if self.job.kind == "train" and cfg.get("image_conditioning") and not cfg.get("parallel_generation"):
            # Every rank must receive a plan and join the same DDP collectives.
            # Only Master loads the validation VAE in rank-zero-only mode.
            plans = {node: items if node == self.config.node_id else [] for node in self.job.target_nodes}
        common = {"job_id": self.job.job_id, "run_token": self.job.run_token, "round_id": rid,
                  "val_cache_id": self.cache_id}
        assignments = {}
        for node, rows in plans.items():
            assignments[node] = [
                {**row.model_dump(exclude={"params"}), "params_sha256": digest(row.params)} for row in rows
            ]
        # Host-only assignment map. The container cannot change accepted IDs or target nodes.
        private = {**common, "assignments": assignments}
        filepath = self.state / f"{rid}.json"
        if filepath.exists():
            if json.loads(filepath.read_text("utf-8")) != private:
                raise RuntimeError("Conflicting round replay")
        else:
            write_json(filepath, private)
        for node, rows in plans.items():
            plan = {**common, "node_id": node, "images": [
                {**meta, "params": row.params} for meta, row in zip(assignments[node], rows, strict=True)
            ]}
            if self.job.kind == "eval":
                plan["allow_seed_override"] = True
                if self.job.spec.get("type") == "batch":
                    plan["images_per_prompt"] = self.job.spec["images_per_prompt"]
            if node == self.config.node_id:
                await asyncio.to_thread(prepare_round, self.config, plan)
            else:
                await self.orch._executor_for(node).register_round(plan)
        self.pending[rid] = {item.generated_image_id for item in items}

    def recover(self) -> None:
        for path in self.state.glob("*.json"):
            plan = json.loads(path.read_text("utf-8"))
            if plan.get("run_token") == self.job.run_token and "assignments" in plan:
                self.pending[plan["round_id"]] = {
                    item["generated_image_id"] for rows in plan["assignments"].values() for item in rows
                }
        self._prepared_nodes.update(set(self.job.target_nodes) - {self.config.node_id})
        for path in (self.state / "abandon").glob("*.json"):
            body = json.loads(path.read_text("utf-8"))
            self._abandoned[path.stem] = body

    async def scan(self) -> None:
        self._current()
        for rid, missing in list(self.pending.items()):
            await self.orch.generation_transfer.scan_local(self.job, rid)
            for gid in list(missing):
                receipt = self.state / rid / f"{gid}.json"
                if receipt.is_file():
                    if self.job.kind == "eval":
                        await self.orch.on_generation_committed(
                            self.job.job_id, self.job.run_token, json.loads(receipt.read_text("utf-8"))
                        )
                    missing.remove(gid)
            if not missing:
                self.pending.pop(rid)

    async def drain(self) -> None:
        # Keep the round recoverable for the normal job stall window. Do not turn a
        # healthy slow upload into a terminal generation failure after a short timeout.
        self._current()
        self.job.current_stage = "E_UPLOADING" if self.job.kind == "eval" else "T_UPLOADING"
        self.job.last_progress_monotonic = time.monotonic()
        self.orch._persist_job(self.job)
        self.orch.generation_transfer.finish_writer(self.job.run_token)
        while self.pending or self._abandoned:
            await self.scan()
            await self._retry_abandoned()
            if not self.pending and not self._abandoned:
                return
            await asyncio.sleep(0.5)

    async def release(self) -> None:
        self.orch.generation_transfer.finish_writer(self.job.run_token)
        # abort_job can cancel this task a second time while a worker is
        # stopping. Finish releasing both copies before relinquishing the lease.
        cleanup = asyncio.create_task(self._release_inputs())
        try:
            await asyncio.shield(cleanup)
        except asyncio.CancelledError:
            await cleanup
            raise

    async def _release_inputs(self) -> None:
        for node in sorted(self._prepared_nodes):
            try:
                await self.orch._executor_for(node).release_generation_inputs(self.job.run_token)
            except (httpx.HTTPError, RuntimeError, OSError) as exc:
                logger.warning("Worker input cleanup deferred on %s: %s", node, exc)
        try:
            await asyncio.to_thread(release_inputs, self.config, self.job.run_token)
        except OSError as exc:
            logger.warning("Input cleanup deferred: %s", exc)
        self._prepared_nodes.clear()

    async def launch(self, rid: str, renderer: IndependentRenderer) -> None:
        """Start a container on each non-empty independent shard, keeping the cluster lease."""
        for node in self.job.target_nodes:
            self._current()
            req = ContainerStartRequest(run_token=self.job.run_token, stage=self.job.current_stage,
                                        docker_spec=renderer(node, rid))
            cid = await self.orch._executor_for(node).start_container(req)
            self.job.node_containers[node] = cid
            self.orch._persist_job(self.job)

    async def watch_renderers(self) -> None:
        while self.job.node_containers:
            await self.scan()
            for node, cid in list(self.job.node_containers.items()):
                executor = self.orch._executor_for(node)
                status = await executor.container_status(cid)
                if status.state in ("exited", "missing"):
                    if status.classification != "succeeded":
                        raise RuntimeError(f"{node} generation {status.classification}: {status.tail_logs[-600:]}")
                    await executor.stop_container(cid, ContainerStopRequest(
                        run_token=self.job.run_token, timeout_sec=10, reason="generation_complete",
                    ))
                    del self.job.node_containers[node]
                    self.orch._persist_job(self.job)
            if self.job.node_containers:
                await asyncio.sleep(1)
        await self.drain()

    async def _decision(self, operation: str, body: dict) -> dict:
        suffix = "/api/internal/training/events"
        if not self.job.callback_url.endswith(suffix):
            raise ValueError("Validation requires a configured training callback endpoint")
        url = self.job.callback_url.removesuffix("/events") + "/" + operation
        token = self.job.callback_token or self.config.auth.server_token
        async with httpx.AsyncClient(timeout=10) as client:
            response = await client.post(url, headers={"Authorization": f"Bearer {token}"}, json=body)
            response.raise_for_status()
        data = response.json()
        if any(data.get(k) != body[k] for k in ("step", "run_token", "request_id")):
            raise ValueError("Mismatched training validation decision")
        return data

    async def _retry_abandoned(self) -> None:
        # Retry one entry per tick, leaving the validation control loop responsive.
        for key, request in list(self._abandoned.items())[:1]:
            try:
                await self._decision("validation-abandon", request)
            except httpx.HTTPError:
                return
            self._abandoned.pop(key)
            (self.state / "abandon" / f"{key}.json").unlink(missing_ok=True)

    async def _handle_request(self, path: Path) -> None:
        if path.is_symlink() or path.resolve() != path.absolute():
            raise ValueError("Invalid validation request file")
        request = json.loads(path.read_text("utf-8"))
        step, total = request["step"], request["total_steps"]
        if (type(step) is not int or type(total) is not int or not 0 <= step <= total
                or path.name != f"step_{step:06d}.json"):
            raise ValueError("Invalid validation request position")
        target = self.work / "decisions" / path.name
        if target.is_file():
            return
        if path.stem in self._abandoned:
            write_json(target, {"action": "skip", "step": step, "reason": "decision timeout"})
            return
        body = {
            "job_id": self.job.job_id, "run_token": self.job.run_token,
            "request_id": f"{self.job.run_token}:s{step}", "step": step, "total_steps": total,
            "reason": request["reason"],
        }
        # Checkpoints can be written at a different cadence. Only supply evidence
        # for a checkpoint emitted by this execution, or the exact restored step.
        old = training_baseline(self.config, self.job)
        backend = self.orch.registry.get_backend(self.job.spec["backend_id"])
        artifacts = backend.collect_artifacts(self.config.paths.jobs_root / self.job.job_id)
        for row in artifacts.checkpoints:
            if (row["step"] == step and re.fullmatch(r"[a-f0-9]{64}", row.get("sha256") or "")
                    and (request["reason"] == "resume" or old.get("checkpoints", {}).get(str(step)) != row)):
                body["checkpoint_sha256"] = row["sha256"]
                break
        deadline = time.monotonic() + 60
        while True:
            self._current()
            try:
                response = await self._decision("validation-requests", body)
                break
            except httpx.HTTPError as exc:
                if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code < 500 and exc.response.status_code != 429:
                    raise
                if time.monotonic() >= deadline:
                    # The response may have been lost after COMMIT. Persist reconciliation before allowing SKIP.
                    write_json(self.state / "abandon" / path.name, body)
                    self._abandoned[path.stem] = body
                    logger.warning("Validation decision timed out at step %s; no inference was authorized", step)
                    response = {"action": "skip"}
                    break
                await asyncio.sleep(2)
        self._current()
        answer = {"step": step, "action": response["action"]}
        if response["action"] == "generate":
            rid = response["round_id"]
            if not isinstance(rid, str):
                raise ValueError("Server returned no round ID")
            items = [GenerationItem.model_validate(item) for item in response["images"]]
            if len({i.prompt_index for i in items}) != len(items):
                raise ValueError("Repeated validation position")
            spec = self.job.spec
            if spec.get("feature_version") or spec.get("validation", {}).get("prompt_sizes"):
                for item in items:
                    item.check_settings(spec["validation"])
                    if not spec.get("feature_version"):
                        continue
                    item.check_identity(
                        runtime={"model_profile_id": spec["model_profile_id"], "backend_id": spec["backend_id"],
                                 "model_revision_sha256": spec["model_revision_sha256"],
                                 "image_digest": spec["runtime"]["trainer_image"]["expected_digest"],
                                 "checkpoint_sha256": body.get("checkpoint_sha256")},
                        source={"job_id": self.job.job_id, "step": step, "prompt_index": item.prompt_index,
                                "train_cache_id": spec["train_cache_id"]},
                    )
            # A recovered ledger may precede the Worker registration. Re-prepare
            # idempotently until rank zero has received an actual GO decision.
            await self.distribute(rid, items)
            answer["round_id"] = rid
        elif response["action"] != "skip":
            raise RuntimeError(f"Validation rejected by server at step {step}")
        self._current()
        self.job.last_progress_monotonic = time.monotonic()
        write_json(target, answer)

    async def monitor_validation(self) -> None:
        """Watch independent control files, even while the metric callback is retrying."""
        while True:
            self._current()
            for path in sorted((self.work / "requests").glob("step_*.json")):
                if path.name in self._decided:
                    continue
                try:
                    await self._handle_request(path)
                except Exception:
                    write_json(self.work / "decisions" / path.name, {"step": int(path.stem[5:]), "action": "abort"})
                    raise
                self._decided.add(path.name)
            await self.scan()
            if self._abandoned:
                await self._retry_abandoned()
            await asyncio.sleep(0.5)
