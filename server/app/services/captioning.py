from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
import json
import logging
import os
from pathlib import Path
import tempfile
import threading
import time
from types import EllipsisType
from typing import Any, Literal, NamedTuple

import httpx

from ..config import Settings
from ..models.captions import CaptionItem, CaptionRepository, SeedCaptionItem
from ..models.llm import LlmRepository
from ..models.tasks import CaptionParams, Task, TaskRepository
from .directories import is_staging_directory
from .errors import ServiceError
from .llm import (
    CAPTION_TIMEOUT,
    CallResult,
    caption_image,
    compute_prefix_hash,
    prepare_image_for_llm,
)
from .references import load_reference_parts
from .result_files import is_link


logger = logging.getLogger("uvicorn.error")

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp"})
SUMMARY_UPDATE_INTERVAL = 0.5


def _raise_walk_error(error: OSError) -> None:
    raise error


def _read_sidecar_bytes(sidecar: Path) -> bytes | None:
    if not os.path.lexists(sidecar):
        return None
    if is_link(sidecar) or not sidecar.is_file():
        raise ValueError("同名 json 是链接或不可读取")
    try:
        return sidecar.read_bytes()
    except OSError as error:
        raise ValueError(f"同名 json 无法读取：{error}") from error


def _parse_sidecar(raw: bytes) -> dict[str, Any]:
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except ValueError as error:
        raise ValueError(f"同名 json 无法解析：{error}") from error
    if not isinstance(parsed, dict):
        raise ValueError("同名 json 根节点必须是对象")
    return parsed


def _read_sidecar_object(sidecar: Path) -> dict[str, Any] | None:
    """Return parsed JSON dict if sidecar exists, None if missing, raise ValueError if invalid."""
    raw = _read_sidecar_bytes(sidecar)
    return _parse_sidecar(raw) if raw is not None else None


def _replace_sidecar(sidecar: Path, original: bytes | None, content: bytes | None) -> None:
    def check_original() -> None:
        if sidecar.parent.resolve(strict=True) != sidecar.parent or _read_sidecar_bytes(sidecar) != original:
            raise ValueError("标注文件已变更，请重新打开后再编辑")

    if content is None:
        check_original()
        sidecar.unlink()
        return

    handle = tempfile.NamedTemporaryFile(
        mode="wb",
        dir=sidecar.parent,
        prefix=".caption-",
        suffix=".tmp",
        delete=False,
    )
    temp_path = Path(handle.name)
    try:
        with handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        check_original()
        os.replace(temp_path, sidecar)
    finally:
        temp_path.unlink(missing_ok=True)


class SidecarWrite(NamedTuple):
    path: Path
    data: dict[str, Any]
    original: bytes | None
    written: bytes

    def restore(self) -> None:
        _replace_sidecar(self.path, self.written, self.original)


def _write_caption_sidecar(
    sidecar: Path, caption: str, *, expected_caption: str | None | EllipsisType = ...
) -> SidecarWrite:
    # The worker omits expected_caption. An editor sends None for an absent caption.
    original = _read_sidecar_bytes(sidecar)
    data = _parse_sidecar(original) if original is not None else {}
    if expected_caption is not ... and data.get("caption") != expected_caption:
        raise ValueError("标注内容已变更，请重新打开后再编辑")
    data["caption"] = caption
    content = (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    _replace_sidecar(sidecar, original, content)
    return SidecarWrite(sidecar, data, original, content)


def scan_caption_images(source: Path, *, overwrite: bool) -> list[SeedCaptionItem]:
    if is_link(source):
        raise ServiceError(400, "输入目录已变成链接")
    resolved_root = source.resolve(strict=True)
    if not resolved_root.is_dir():
        raise ServiceError(404, "输入目录不存在")

    found: list[tuple[str, Path, Path]] = []
    for directory, subdirs, filenames in resolved_root.walk(on_error=_raise_walk_error):
        subdirs[:] = [
            name for name in subdirs
            if not is_staging_directory(name) and not is_link(directory / name)
        ]
        for name in filenames:
            image = directory / name
            if image.suffix.lower() in IMAGE_EXTENSIONS and not is_link(image) and image.is_file():
                rel = image.relative_to(resolved_root).as_posix()
                sidecar = image.with_suffix(".json")
                found.append((rel, image, sidecar))

    found.sort(key=lambda entry: (entry[0].casefold(), entry[0]))

    # Detect multiple images sharing the same sidecar .json path.
    sidecar_counts: dict[str, int] = {}
    for _, _, sidecar in found:
        key = os.path.normcase(str(sidecar))
        sidecar_counts[key] = sidecar_counts.get(key, 0) + 1

    seeded: list[SeedCaptionItem] = []
    for rel, image, sidecar in found:
        key = os.path.normcase(str(sidecar))
        if sidecar_counts[key] > 1:
            seeded.append(
                SeedCaptionItem(
                    rel_path=rel,
                    path=str(image),
                    sidecar_path=str(sidecar),
                    status="failed",
                    last_error="同名 json 冲突，目录中存在多个同名不同扩展名的图片",
                )
            )
            continue

        try:
            existing = _read_sidecar_object(sidecar)
        except ValueError as error:
            seeded.append(
                SeedCaptionItem(
                    rel_path=rel,
                    path=str(image),
                    sidecar_path=str(sidecar),
                    status="failed",
                    last_error=str(error),
                )
            )
            continue

        if existing is not None and not overwrite:
            existing_caption = existing.get("caption")
            if isinstance(existing_caption, str) and existing_caption.strip():
                seeded.append(
                    SeedCaptionItem(
                        rel_path=rel,
                        path=str(image),
                        sidecar_path=str(sidecar),
                        status="skipped",
                        caption=existing_caption.strip(),
                    )
                )
                continue

        seeded.append(
            SeedCaptionItem(
                rel_path=rel,
                path=str(image),
                sidecar_path=str(sidecar),
                status="pending",
            )
        )
    return seeded


def run_caption_task(
    task: Task,
    *,
    settings: Settings,
    task_repo: TaskRepository,
    caption_repo: CaptionRepository,
    llm_repo: LlmRepository,
    stop_event: threading.Event,
    http_client: httpx.Client | None = None,
) -> tuple[Literal["succeeded", "failed"] | None, dict[str, Any]]:
    """Run or resume an image_caption task.

    Returns (final_status, summary). When interrupted by stop_event before completion,
    returns (None, latest_summary) so the task stays 'running' and resumes on next startup.
    """
    params = task.params
    if not isinstance(params, CaptionParams):
        raise ServiceError(400, "标注任务参数格式无效")

    source = Path(task.input_dir)
    if not caption_repo.has_items(task.id):
        scanned = scan_caption_images(source, overwrite=params.overwrite)
        if not scanned:
            raise ServiceError(400, "输入目录下未找到受支持的图片文件（.jpg/.jpeg/.png/.webp）")
        caption_repo.seed_items(task.id, scanned)
    else:
        caption_repo.reset_running_items(task.id)

    task_repo.update_summary(task.id, caption_repo.summarize_task(task.id))

    pending = caption_repo.list_pending_items(task.id)
    if not pending:
        summary = caption_repo.summarize_task(task.id)
        final_status: Literal["succeeded", "failed"] = "succeeded" if summary["failed"] == 0 else "failed"
        return final_status, summary

    conflicting_sidecars = caption_repo.conflicting_sidecars(task.id)
    actionable: list[CaptionItem] = []
    for item in pending:
        if os.path.normcase(item.sidecar_path) in conflicting_sidecars:
            caption_repo.finish_item(
                item.id,
                "failed",
                error="同名 json 冲突，目录中存在多个同名不同扩展名的图片",
            )
        else:
            actionable.append(item)
    pending = actionable
    if not pending:
        summary = caption_repo.summarize_task(task.id)
        return "failed", summary

    model = llm_repo.resolve(params.model_id)
    reference_parts = load_reference_parts(settings.references_dir, task.id, params)
    system_prompt = params.snapshot.system_prompt
    prompt_role = params.snapshot.prompt_role
    prefix_hash = compute_prefix_hash(system_prompt, reference_parts, prompt_role=prompt_role)
    cache_key = f"caption-{task.id}"

    own_client = http_client is None
    client = http_client or httpx.Client(
        timeout=CAPTION_TIMEOUT,
        follow_redirects=False,
        limits=httpx.Limits(
            max_connections=max(params.concurrency + 2, 10),
            max_keepalive_connections=params.concurrency,
        ),
    )

    last_summary_push = time.monotonic()

    def maybe_push_summary(force: bool = False) -> None:
        nonlocal last_summary_push
        now = time.monotonic()
        if force or now - last_summary_push >= SUMMARY_UPDATE_INTERVAL:
            task_repo.update_summary(task.id, caption_repo.summarize_task(task.id))
            last_summary_push = now

    def process_item(item: CaptionItem) -> None:
        if stop_event.is_set():
            return
        caption_repo.mark_item_running(item.id)
        image_path = Path(item.path)
        sidecar_path = Path(item.sidecar_path)

        try:
            if is_link(image_path) or not image_path.is_file():
                raise ValueError("图片不存在或已变成链接")
            _read_sidecar_object(sidecar_path)
            encoded = prepare_image_for_llm(image_path)
        except (OSError, ValueError) as error:
            caption_repo.finish_item(item.id, "failed", error=str(error))
            return

        last_call_id: int | None = None
        attempts_made = 0

        def on_attempt(res: CallResult) -> None:
            nonlocal last_call_id, attempts_made
            attempts_made += 1
            last_call_id = caption_repo.record_call(
                task_id=task.id,
                item_id=item.id,
                template_id=params.template_id,
                model_id=params.model_id,
                model_key=model.model_key,
                attempt=res.attempt,
                status=res.status,
                http_status=res.http_status,
                error=res.error,
                prefix_hash=res.prefix_hash,
                caption=res.text,
                input_tokens=res.usage.input_tokens,
                cached_tokens=res.usage.cached_tokens,
                cache_write_tokens=res.usage.cache_write_tokens,
                output_tokens=res.usage.output_tokens,
                reasoning_tokens=res.usage.reasoning_tokens,
                total_tokens=res.usage.total_tokens,
                usage_json=res.raw_usage,
                latency_ms=res.latency_ms,
                started_at=res.started_at,
                finished_at=res.finished_at,
            )

        result = caption_image(
            model,
            system_prompt,
            reference_parts,
            encoded,
            prompt_role=prompt_role,
            cache_key=cache_key,
            max_output_tokens=params.max_output_tokens,
            client=client,
            on_attempt=on_attempt,
            stop_event=stop_event,
            prefix_hash=prefix_hash,
        )

        if result.status == "succeeded" and result.text is not None:
            try:
                _write_caption_sidecar(sidecar_path, result.text)
            except (OSError, ValueError) as error:
                caption_repo.finish_item(
                    item.id,
                    "failed",
                    error=f"写入同名 json 失败：{error}",
                    last_call_id=last_call_id,
                    increment_attempts=attempts_made,
                )
                return
            caption_repo.finish_item(
                item.id,
                "succeeded",
                caption=result.text,
                last_call_id=last_call_id,
                increment_attempts=attempts_made,
            )
            return

        if stop_event.is_set():
            caption_repo.mark_item_pending(item.id)
            return

        caption_repo.finish_item(
            item.id,
            "failed",
            error=result.error or "模型调用失败",
            last_call_id=last_call_id,
            increment_attempts=attempts_made,
        )

    try:
        # 1. Cache warmup: always send the first pending image serially.
        if not stop_event.is_set():
            process_item(pending[0])
            maybe_push_summary(force=True)

        remaining = pending[1:]
        if remaining and not stop_event.is_set():
            if params.concurrency <= 1:
                for item in remaining:
                    if stop_event.is_set():
                        break
                    process_item(item)
                    maybe_push_summary()
            else:
                iterator = iter(remaining)
                in_flight: set[Future[None]] = set()
                with ThreadPoolExecutor(
                    max_workers=params.concurrency,
                    thread_name_prefix=f"caption-{task.id[:8]}",
                ) as pool:
                    while not stop_event.is_set() and len(in_flight) < params.concurrency:
                        next_item = next(iterator, None)
                        if next_item is None:
                            break
                        in_flight.add(pool.submit(process_item, next_item))

                    while in_flight:
                        done, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                        for future in done:
                            future.result()
                        maybe_push_summary()
                        while not stop_event.is_set() and len(in_flight) < params.concurrency:
                            next_item = next(iterator, None)
                            if next_item is None:
                                break
                            in_flight.add(pool.submit(process_item, next_item))
    finally:
        if own_client:
            client.close()

    summary = caption_repo.summarize_task(task.id)
    if stop_event.is_set() and (summary["pending"] > 0 or summary["running"] > 0):
        task_repo.update_summary(task.id, summary)
        logger.info("Paused caption task %s on shutdown (%d pending remaining)", task.id, summary["pending"])
        return None, summary

    final_status = "succeeded" if summary["failed"] == 0 else "failed"
    return final_status, summary
