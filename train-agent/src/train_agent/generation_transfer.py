"""Host-only, per-image delivery from a node's output mount to the shared work root."""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import shutil
import stat
import struct
import tempfile
import time
from collections.abc import AsyncIterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .config import AgentConfig
from .generation_inputs import ROUND_RE, run_dir, run_key, state_dir, write_json
from .models import MAX_EVAL_PROMPTS, MAX_IMAGES_PER_PROMPT

logger = logging.getLogger(__name__)
MAX_IMAGE_BYTES = 128 * 1024 * 1024
MAX_RESULT_BYTES = 16 * 1024
# Header plus up to 253 bytes per serialized assignment, including its separator.
MAX_PLAN_BYTES = 4096 + 256 * MAX_EVAL_PROMPTS * MAX_IMAGES_PER_PROMPT
_ROUND = "^" + ROUND_RE.pattern + "$"
_DIGEST = r"^[0-9a-f]{64}$"
_CHUNK = 256 * 1024
_WRITER_TIMEOUT = 3600
_MARKER_GRACE = 15


class InactiveGeneration(ValueError):
    """A fenced run can never commit new results. Retain its files for reconciliation."""


class _Slot(BaseModel):
    model_config = ConfigDict(strict=True)

    generated_image_id: str = Field(pattern=r"^gi_[a-f0-9]{32}([a-f0-9]{32})?$")
    prompt_index: int = Field(ge=0, lt=2**63)
    retry_count: int = Field(ge=0, lt=2**63)
    params_sha256: str = Field(pattern=_DIGEST)


class _Result(_Slot):
    model_config = ConfigDict(extra="forbid", strict=True)

    round_id: str = Field(pattern=_ROUND)
    status: Literal["succeeded", "failed"]
    file_sha256: str | None = Field(default=None, pattern=_DIGEST)
    file_size_bytes: int | None = Field(default=None, gt=0, le=MAX_IMAGE_BYTES)
    width: int | None = Field(default=None, gt=0, le=8192)
    height: int | None = Field(default=None, gt=0, le=8192)
    elapsed_ms: int | None = Field(default=None, ge=0, le=2**63 - 1)
    error_detail: str | None = Field(default=None, max_length=1000)

    @model_validator(mode="after")
    def validate_output(self) -> _Result:
        output = (self.file_sha256, self.file_size_bytes, self.width, self.height)
        if self.status == "succeeded":
            if None in output or self.error_detail:
                raise ValueError("Incomplete image result")
        elif any(v is not None for v in output) or not self.error_detail:
            raise ValueError("Invalid failure result")
        return self


class _Plan(BaseModel):
    """Only host-private records can authorize scanning, uploading or deleting a round."""

    model_config = ConfigDict(strict=True)

    job_id: str = Field(min_length=1, max_length=200)
    run_token: str = Field(min_length=1, max_length=256)
    round_id: str = Field(pattern=_ROUND)
    assignments: dict[str, list[_Slot]]

    @model_validator(mode="after")
    def unique_ids(self) -> _Plan:
        ids = [slot.generated_image_id for slots in self.assignments.values() for slot in slots]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate generation assignment")
        return self

    def check(self, node: str, result: _Result) -> None:
        slot = _Slot.model_validate(result.model_dump())
        if result.round_id != self.round_id or slot not in self.assignments.get(node, []):
            raise ValueError("Image is not assigned to this node, input and attempt")


def _safe(path: Path) -> Path:
    # Every variable component was validated as a single ID. Reject linked parents too.
    if path.resolve() != path.absolute() or path.is_symlink():
        raise ValueError("Unexpected link in generation path")
    return path


@contextmanager
def _open(path: Path, limit: int):
    before = _safe(path).lstat()
    if not stat.S_ISREG(before.st_mode) or before.st_size > limit:
        raise ValueError("Invalid generation file or excessive size")
    with open(path, "rb", opener=lambda p, flags: os.open(p, flags | getattr(os, "O_NOFOLLOW", 0))) as handle:
        if not os.path.samestat(before, os.fstat(handle.fileno())):
            raise ValueError("Generation file changed during open")
        yield handle


def _read_json(path: Path, limit: int = MAX_RESULT_BYTES) -> dict:
    with _open(path, limit) as handle:
        raw = handle.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("Oversized generation record")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise TypeError("Expected a generation record")
    return data


async def _chunks(path: Path) -> AsyncIterator[bytes]:
    with _open(path, MAX_IMAGE_BYTES) as handle:
        while chunk := await asyncio.to_thread(handle.read, _CHUNK):
            yield chunk


async def _stage(stream: AsyncIterator[bytes], target: Path, result: _Result) -> None:
    """Publish one immutable file. A lost response can replay exactly the same bytes."""
    if result.file_size_bytes is None:
        raise ValueError("Missing image size")
    _safe(target).parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    size = 0
    header = bytearray()
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as handle:
            tmp = Path(handle.name)
            async for chunk in stream:
                size += len(chunk)
                if size > result.file_size_bytes:
                    raise ValueError("Image exceeds the declared size")
                header.extend(chunk[:24 - len(header)])
                digest.update(chunk)
                await asyncio.to_thread(handle.write, chunk)
            if size != result.file_size_bytes or digest.hexdigest() != result.file_sha256:
                raise ValueError("Image size or digest mismatch")
            if (len(header) < 24 or header[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
                    or struct.unpack(">II", header[16:]) != (result.width, result.height)):
                raise ValueError("Invalid PNG header or dimensions")
            handle.flush()
            await asyncio.to_thread(os.fsync, handle.fileno())
        tmp.chmod(0o644)
        try:
            os.link(tmp, target)
        except FileExistsError:
            with _open(target, MAX_IMAGE_BYTES) as existing:
                prior = await asyncio.to_thread(hashlib.file_digest, existing, "sha256")
            if prior.hexdigest() != result.file_sha256:
                raise ValueError("Conflicting staged generation")
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def _receipt(result: _Result) -> dict:
    return {"committed": True, **result.model_dump(
        include={"round_id", "generated_image_id", "retry_count", "status", "file_sha256"}, exclude_none=True,
    )}


def _check_ack(result: _Result, ack: dict) -> None:
    if (not isinstance(ack, dict) or ack.get("committed") is not True or type(ack.get("retry_count")) is not int
            or any(ack.get(key) != value for key, value in _receipt(result).items())):
        raise ValueError("Missing or mismatched generation commit acknowledgement")


def _remove_incoming(path: Path) -> None:
    _safe(path).unlink(missing_ok=True)
    # Only remove empty parents; siblings can belong to other transfers.
    with suppress(OSError):
        path.parent.rmdir()
        path.parent.parent.rmdir()


def _verify_png(path: Path, result: _Result) -> None:
    with _open(path, MAX_IMAGE_BYTES) as handle:
        if (os.fstat(handle.fileno()).st_size != result.file_size_bytes
                or hashlib.file_digest(handle, "sha256").hexdigest() != result.file_sha256):
            raise ValueError("Changed generation file")


class GenerationTransfer:
    """One scanner per registered round. Private plans and receipts survive restarts."""

    def __init__(self, config: AgentConfig, orchestrator: Any = None):
        self.config = config
        self._orch = orchestrator
        self._state = config.paths.state_dir / "generation"
        self._root = config.paths.work_root / "generation"
        self._receiving = asyncio.Lock()
        self._uploading = asyncio.Semaphore(1)
        self._tasks: dict[tuple[str, str], asyncio.Task] = {}
        self._deferred: set[tuple[str, str]] = set()
        self._finished_runs: set[str] = set()

    def finish_writer(self, run_token: str) -> None:
        """Bound the wait for a missing end marker, without discarding pending uploads."""
        if any(token == run_token for token, _ in self._tasks):
            self._finished_runs.add(run_token)

    def _directory(self, plan: _Plan) -> Path:
        return _safe(run_dir(self.config, plan.run_token) / "rounds" / plan.round_id)

    def _record(self, plan: _Plan, image_id: str) -> Path:
        return _safe(state_dir(self.config, plan.run_token) / plan.round_id / f"{image_id}.json")

    def _load_plan(self, token: str, round_id: str) -> _Plan:
        if not ROUND_RE.fullmatch(round_id):
            raise ValueError("Unsafe round ID")
        data = _read_json(state_dir(self.config, token) / (round_id + ".json"), MAX_PLAN_BYTES)
        plan = _Plan.model_validate(data)
        if plan.run_token != token or plan.round_id != round_id:
            raise ValueError("Wrong generation round")
        return plan

    def register_worker(self, data: dict) -> _Plan:
        node = self.config.node_id
        if self.config.role != "worker" or data.get("node_id") != node:
            raise ValueError("Wrong worker node")
        plan = _Plan.model_validate({**data, "assignments": {node: data.get("images")}})
        path = _safe(state_dir(self.config, plan.run_token) / (plan.round_id + ".json"))
        if path.exists():
            if self._load_plan(plan.run_token, plan.round_id) != plan:
                raise ValueError("Round registration conflicts with existing assignment")
        else:
            write_json(path, plan.model_dump())
        return plan

    async def _post_result(self, job: Any, result: _Result) -> dict:
        suffix = "/api/internal/training/events"
        if not job.callback_url.endswith(suffix):
            raise ValueError("Expected an internal training callback URL")
        url = job.callback_url[:-len(suffix)] + "/api/internal/generation/results"
        headers = {"Authorization": f"Bearer {job.callback_token or self.config.auth.server_token}"}
        body = result.model_dump(exclude={"params_sha256"}, exclude_none=True)
        body.update(job_id=job.job_id, run_token=job.run_token)
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(url, json=body, headers=headers)
            response.raise_for_status()
            return response.json()

    def _running(self, plan: _Plan, node_id: str) -> bool:
        job = self._orch._jobs.get(plan.job_id)
        return (job is not None and job.run_token == plan.run_token and node_id in job.target_nodes
                and job.status == "running" and plan.run_token not in self._orch._aborted_tokens)

    def _active_job(self, plan: _Plan, node_id: str) -> Any:
        if not self._running(plan, node_id):
            raise InactiveGeneration("Inactive generation attempt")
        return self._orch._jobs[plan.job_id]

    def _incoming(self, rid: str, gid: str) -> Path:
        return _safe(self._root / "incoming" / rid / gid / "image.png")

    async def delivery_state(self, node: str, token: str, rid: str, gid: str, attempt: int) -> dict:
        """Check a previous PUT after a lost response without retransmitting the PNG."""
        plan = self._load_plan(token, rid)
        if not any(s.generated_image_id == gid and s.retry_count == attempt for s in plan.assignments.get(node, [])):
            raise ValueError("Image is not assigned to this sender")
        async with self._receiving:
            record = self._record(plan, gid)
            if record.exists():
                result = _Result.model_validate(_read_json(record))
                plan.check(node, result)
                if result.generated_image_id != gid:
                    raise ValueError("Conflicting image receipt")
                return _receipt(result)
            self._active_job(plan, node)
            return {"committed": False, "staged": self._incoming(rid, gid).is_file()}

    async def receive(self, node_id: str, run_token: str, result: dict,
                      stream: AsyncIterator[bytes] | None = None) -> dict:
        """The same acceptance path is used by local files and authenticated Worker uploads."""
        item = _Result.model_validate(result)
        plan = self._load_plan(run_token, item.round_id)
        plan.check(node_id, item)
        record = self._record(plan, item.generated_image_id)
        payload = item.model_dump(exclude_none=True)
        target = self._incoming(item.round_id, item.generated_image_id)
        async with self._receiving:
            if record.exists():
                if _read_json(record) != payload:
                    raise ValueError("Conflicting replay of committed generation")
                return _receipt(item)
            job = self._active_job(plan, node_id)
            if item.status == "succeeded":
                if stream is None:
                    # The Worker already transferred the PNG. Only retry the Server commit.
                    await asyncio.to_thread(_verify_png, target, item)
                else:
                    await _stage(stream, target, item)
                # Cancellation or a later attempt may have raced a slow upload.
                self._active_job(plan, node_id)
            elif stream is not None:
                raise ValueError("Failure result must not carry an image")
            ack = await self._post_result(job, item)
            _check_ack(item, ack)
            write_json(record, payload)
            await self._orch.on_generation_committed(plan.job_id, run_token, payload)
            if item.status == "succeeded":
                _remove_incoming(target)
            return _receipt(item)

    async def _upload(self, plan: _Plan, item: _Result, path: Path) -> None:
        headers = {
            "X-Cluster-Secret": self.config.auth.cluster_secret,
            "X-Node-Id": self.config.node_id,
            "X-Run-Token": plan.run_token,
        }
        url = (f"{self.config.network.master_url}/internal/v1/generation/rounds/{plan.round_id}"
               f"/images/{item.generated_image_id}/attempts/{item.retry_count}")
        payload = item.model_dump(exclude_none=True)
        record = self._record(plan, item.generated_image_id)
        attempted = _safe(record.parent / "sending" / record.name)
        async with httpx.AsyncClient(timeout=60.0) as client:
            previous = {}
            if attempted.exists():
                if _read_json(attempted) != payload:
                    raise ValueError("Generation changed after first delivery attempt")
                response = await client.get(url, headers=headers)
                response.raise_for_status()
                previous = response.json()
                if not isinstance(previous, dict):
                    raise ValueError("Invalid delivery state")
            else:
                write_json(attempted, payload)
            if previous.get("committed") is True:
                _check_ack(item, previous)
            elif item.status == "succeeded" and previous.get("staged") is not True:
                await asyncio.to_thread(_verify_png, path, item)
                headers.update({"Content-Type": "image/png", "X-Generation-Result": json.dumps(payload)})
                response = await client.put(url, headers=headers, content=_chunks(path))
                response.raise_for_status()
                _check_ack(item, response.json())
            else:
                response = await client.put(url, headers=headers, json=payload)
                response.raise_for_status()
                _check_ack(item, response.json())
        write_json(record, payload)
        attempted.unlink(missing_ok=True)

    async def _deliver(self, plan: _Plan, slot: _Slot, output: Path) -> bool:
        node = self.config.node_id
        record = self._record(plan, slot.generated_image_id)
        if record.exists():
            prior = _Result.model_validate(_read_json(record))
            if prior.generated_image_id != slot.generated_image_id:
                raise ValueError("Conflicting receipt in private generation state")
            plan.check(node, prior)
            return True
        source = _safe(output / slot.generated_image_id)
        marker = _safe(source / "result.json")
        if not marker.exists():
            return False
        item = _Result.model_validate(_read_json(marker))
        if item.generated_image_id != slot.generated_image_id:
            raise ValueError("Wrong image identity for result directory")
        plan.check(node, item)
        png = source / "image.png"
        async with self._uploading:
            if self._orch is None:
                await self._upload(plan, item, png)
            else:
                staged = self._incoming(item.round_id, item.generated_image_id).is_file()
                stream = _chunks(png) if item.status == "succeeded" and not staged else None
                await self.receive(node, plan.run_token, item.model_dump(), stream)
        return True

    async def _monitor(self, plan: _Plan) -> None:
        pending = {s.generated_image_id: s for s in plan.assignments[self.config.node_id]}
        backoff: dict[str, tuple[int, float]] = {}
        last_progress = time.monotonic()
        closed_at = None
        while True:
            directory = self._directory(plan)
            if not directory.is_dir():
                return
            for image_id, slot in list(pending.items()):
                count, retry_at = backoff.get(image_id, (0, 0))
                if time.monotonic() < retry_at:
                    continue
                try:
                    delivered = await self._deliver(plan, slot, directory / "output")
                    backoff.pop(image_id, None)
                    if delivered:
                        del pending[image_id]
                        last_progress = time.monotonic()
                except InactiveGeneration:
                    raise
                except (TypeError, ValueError, OSError, httpx.HTTPError, RuntimeError) as exc:
                    code = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
                    if code == 410:
                        raise InactiveGeneration("Master retired this generation") from exc
                    if count >= 6 and (isinstance(exc, (TypeError, ValueError, FileNotFoundError))
                                       or code in (400, 403, 409, 413, 415, 422)):
                        raise ValueError("Repeated invalid generation data; output retained") from exc
                    delay = min(60, 2 ** min(count, 6))
                    backoff[image_id] = (count + 1, time.monotonic() + delay)
                    logger.warning("Generation %s awaiting delivery (%s), retry in %ss",
                                   image_id, type(exc).__name__, delay)
            done = _safe(directory / "round.done.json")
            if not pending and done.exists():
                await asyncio.to_thread(self._clean_round, plan)
                return
            # Never time out a real upload just because the Master is temporarily unreachable.
            # Only a missing producer or a missing end marker has an idle deadline.
            if not backoff:
                now = time.monotonic()
                retired = plan.run_token in self._finished_runs or (
                    self._orch is not None and not self._running(plan, self.config.node_id)
                )
                if done.exists() or retired:
                    # The last item can land between scanning that position and observing the marker.
                    if closed_at is None:
                        closed_at = now
                    expired = now - closed_at > _MARKER_GRACE
                else:
                    expired = now - last_progress > _WRITER_TIMEOUT
                if expired:
                    if retired:
                        # Delivery only reads output/ and private receipts. A resumed
                        # writer always stages new inputs under a different run token.
                        await asyncio.to_thread(self._discard_prompt_copies, plan)
                    raise TimeoutError("Incomplete generation round; output retained")
            delay = min((when for _, when in backoff.values()), default=0) - time.monotonic()
            await asyncio.sleep(max(1, delay) if backoff and len(pending) == len(backoff) else 1)

    def _discard_prompt_copies(self, plan: _Plan) -> None:
        directory = self._directory(plan) / "input"
        for slot in plan.assignments[self.config.node_id]:
            _safe(directory / slot.generated_image_id / "prompt.pth").unlink(missing_ok=True)

    def _clean_round(self, plan: _Plan) -> None:
        # Final scan after the writer signalled completion. Never clean an unknown or changed output.
        directory = self._directory(plan)
        if _read_json(directory / "round.done.json").get("round_id") != plan.round_id:
            raise ValueError("Incorrect end marker")
        output = _safe(directory / "output")
        assigned = {s.generated_image_id for s in plan.assignments[self.config.node_id]}
        if {entry.name for entry in output.iterdir()} != assigned:
            raise ValueError("Unexpected or missing generation output")
        for gid in assigned:
            slot = _safe(output / gid)
            result = _Result.model_validate(_read_json(slot / "result.json"))
            if result.model_dump(exclude_none=True) != _read_json(self._record(plan, gid)):
                raise ValueError("Generation output differs from its receipt")
            expected = {"result.json"}
            if result.status == "succeeded":
                expected.add("image.png")
                _verify_png(slot / "image.png", result)
            if {entry.name for entry in slot.iterdir()} != expected:
                raise ValueError("Unexpected unverified generation files")
        shutil.rmtree(self._directory(plan))

    def watch(self, plan: _Plan) -> None:
        key = (plan.run_token, plan.round_id)
        if key in self._tasks or key in self._deferred or self.config.node_id not in plan.assignments:
            return

        async def run() -> None:
            try:
                await self._monitor(plan)
            except (OSError, TypeError, ValueError, RuntimeError) as exc:
                self._deferred.add(key)
                logger.warning("Retaining unresolved generation round %s: %s", plan.round_id, type(exc).__name__)
            finally:
                self._tasks.pop(key, None)
                if not any(token == plan.run_token for token, _ in self._tasks):
                    self._finished_runs.discard(plan.run_token)

        self._tasks[key] = asyncio.create_task(run(), name=f"generation-{plan.round_id}")

    async def scan_local(self, job: Any, round_id: str) -> None:
        key = (job.run_token, round_id)
        if key not in self._tasks and key not in self._deferred:
            plan = self._load_plan(job.run_token, round_id)
            if job.job_id != plan.job_id:
                raise ValueError("Generation plan belongs to a different job")
            if self._directory(plan).is_dir():
                self.watch(plan)

    def _clear_committed_incoming(self, plan: _Plan) -> None:
        # A crash after recording the ACK but before unlinking the shared copy.
        for node, slots in plan.assignments.items():
            for slot in slots:
                gid = slot.generated_image_id
                target = self._incoming(plan.round_id, gid)
                record = self._record(plan, gid)
                if target.is_file() and record.is_file():
                    result = _Result.model_validate(_read_json(record))
                    plan.check(node, result)
                    if result.generated_image_id == gid and result.status == "succeeded":
                        _verify_png(target, result)
                        _remove_incoming(target)

    async def start(self) -> None:
        # A container cannot register its own output. Recover only from the host's private ledger.
        for path in _safe(self._state).glob("*/*.json"):
            try:
                plan = _Plan.model_validate(_read_json(path, MAX_PLAN_BYTES))
                if path.parent.name != run_key(plan.run_token) or path.stem != plan.round_id:
                    continue
                if self._orch is not None and (self._root / "incoming" / plan.round_id).is_dir():
                    async with self._receiving:
                        await asyncio.to_thread(self._clear_committed_incoming, plan)
                if self._directory(plan).is_dir():
                    self.watch(plan)
            except (OSError, TypeError, ValueError, RuntimeError) as exc:
                logger.warning("Ignoring invalid generation registration: %s", type(exc).__name__)

    async def close(self) -> None:
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._tasks.clear()
