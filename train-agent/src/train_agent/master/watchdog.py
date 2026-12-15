from __future__ import annotations

import asyncio
import logging
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .orchestrator import JobOrchestrator

logger = logging.getLogger("train_agent.watchdog")


class ClusterWatchdog:
    """Monitors Worker heartbeat timeouts and training progress stalls."""

    def __init__(self, orchestrator: "JobOrchestrator", check_interval_sec: float = 2.0) -> None:
        self._orch = orchestrator
        self._interval = check_interval_sec
        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._stop_event.clear()
            self._task = asyncio.create_task(self._loop(), name="cluster-watchdog")

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await self.check_once()
            except Exception as exc:  # noqa: BLE001
                logger.exception("Watchdog tick failed: %s", exc)
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self._interval)
            except asyncio.TimeoutError:
                continue

    async def check_once(self) -> None:
        now = time.monotonic()
        active = self._orch.get_active_run_info()
        if active is None:
            return

        job_id, run_token, target_nodes, last_progress_ts, stall_timeout_sec = active
        hb_timeout = self._orch.config.limits.heartbeat_timeout_sec

        # 1. Check Worker heartbeat timeout (30s < worker_lease_ttl_sec 45s)
        for node_id in target_nodes:
            if node_id == self._orch.config.node_id:
                continue
            last_seen = self._orch.get_worker_last_seen(node_id)
            if last_seen is None or (now - last_seen) > hb_timeout:
                logger.error(
                    "Worker %s heartbeat timed out (>%ss) during %s; aborting job",
                    node_id,
                    hb_timeout,
                    run_token,
                )
                await self._orch.abort_job(
                    job_id,
                    error_code="WORKER_HEARTBEAT_TIMEOUT",
                    error_detail=f"Worker {node_id} missed heartbeat for >{hb_timeout}s",
                    stop_reason="heartbeat_timeout",
                )
                return

        # 2. Training steps, cache outputs and stage changes all refresh this clock.
        if stall_timeout_sec > 0 and (now - last_progress_ts) > stall_timeout_sec:
            snapshot = self._orch.get_job(job_id) or {}
            signal = "cache output or stage change" if snapshot.get("kind") == "precache" else "optimizer_step or validation sample"
            logger.error("Job %s stalled with no %s for >%ss; aborting", job_id, signal, stall_timeout_sec)
            await self._orch.abort_job(
                job_id,
                error_code="PROGRESS_STALL_TIMEOUT",
                error_detail=f"No new {signal} for >{stall_timeout_sec}s",
                stop_reason="stall_timeout",
            )
