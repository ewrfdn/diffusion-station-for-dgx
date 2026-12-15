import json
import threading
import time
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, Literal

import httpx

from ..config import Settings
from ..models.caption_schema import file_hash, perceptual_hash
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

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp"})
SUMMARY_UPDATE_INTERVAL = 0.5


def _raise_walk_error(error: OSError) -> None:
    raise error


def scan_caption_images(
    source: Path,
    *,
    repository: CaptionRepository,
    source_task_id: str | None = None,
    interrupted: Callable[[], bool] | None = None,
) -> tuple[list[SeedCaptionItem], list[dict[str, str]]]:
    if is_link(source) or source.resolve(strict=True) != source or not source.is_dir():
        raise ServiceError(409, "标注目录已变化，请重新选择")
    files = []
    issues = []
    for directory, subdirs, filenames in source.walk(on_error=_raise_walk_error):
        subdirs[:] = [name for name in subdirs if not is_staging_directory(name) and not is_link(directory / name)]
        for name in filenames:
            if interrupted and interrupted():
                return [], []
            image = directory / name
            if image.suffix.lower() not in IMAGE_EXTENSIONS or is_link(image) or not image.is_file():
                continue
            rel = image.relative_to(source).as_posix()
            try:
                files.append((rel, image, file_hash(image)))
            except OSError:
                issues.append({"image": rel, "message": "无法读取图片"})
    matches = repository.match_images(list(dict.fromkeys(f[2] for f in files)), source_task_id)
    seeded = []
    for rel, image, digest in sorted(files, key=lambda f: (f[0].casefold(), f[0])):
        if interrupted and interrupted():
            return [], []
        candidates = matches.get(digest, [])
        if len(candidates) > 1:
            # Prefer the physical file, then a unique relative path within an explicitly selected task.
            exact = [c for c in candidates if c["path"] == str(image)]
            candidates = exact or ([c for c in candidates if c["rel_path"] == rel] if source_task_id else [])
        frame = candidates[0] if len(candidates) == 1 else None
        if not frame and source_task_id:
            issues.append({"image": rel, "message": "在指定抽帧任务中无法唯一匹配文件哈希"})
            continue
        try:
            phash = frame["phash"] if frame else perceptual_hash(image)
        except (OSError, ValueError):
            issues.append({"image": rel, "message": "图片无法解码"})
            continue
        seeded.append(
            SeedCaptionItem(
                rel,
                str(image),
                digest,
                phash,
                frame["id"] if frame else None,
                tuple(json.loads(frame["tags_json"])) if frame else (),
            )
        )
    return seeded, issues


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

    Return (None, summary) after draining requests on pause or shutdown.
    """
    params = task.params
    if not isinstance(params, CaptionParams):
        raise ServiceError(400, "标注任务参数格式无效")

    paused = threading.Event()

    def stopping() -> bool:
        return stop_event.is_set() or paused.is_set()

    def check_pause() -> bool:
        if not stopping() and task_repo.pause_requested(task.id):
            paused.set()
        return stopping()

    # Avoid querying SQLite for every file while scanning large folders.
    next_check = time.monotonic() + SUMMARY_UPDATE_INTERVAL

    def scan_interrupted() -> bool:
        nonlocal next_check
        if time.monotonic() >= next_check:
            next_check = time.monotonic() + SUMMARY_UPDATE_INTERVAL
            return check_pause()
        return stopping()

    if check_pause():
        return None, caption_repo.summarize_task(task.id)
    source = Path(task.input_dir)
    if not caption_repo.has_scanned(task.id):
        scanned, issues = scan_caption_images(
            source, repository=caption_repo, source_task_id=task.source_task_id, interrupted=scan_interrupted
        )
        if stopping():
            return None, caption_repo.summarize_task(task.id)
        if not scanned and not issues:
            raise ServiceError(400, "输入目录下未找到受支持的图片文件（.jpg/.jpeg/.png/.webp）")
        caption_repo.seed_items(task.id, scanned, issues)
    else:
        caption_repo.reset_running_items(task.id)

    task_repo.update_summary(task.id, caption_repo.summarize_task(task.id))

    pending = caption_repo.list_pending_items(task.id)
    if not pending:
        summary = caption_repo.summarize_task(task.id)
        final_status: Literal["succeeded", "failed"] = (
            "failed"
            if summary["failed"] or (not summary["images_total"] and summary.get("unmatched"))
            else "succeeded"
        )
        return final_status, summary

    if check_pause():
        return None, caption_repo.summarize_task(task.id)
    model = llm_repo.resolve(params.model_id)
    reference_parts = load_reference_parts(settings.references_dir, task.id, params)
    system_prompt = params.snapshot.system_prompt
    prompt_role = params.snapshot.prompt_role
    prefix_hash = compute_prefix_hash(system_prompt, reference_parts, prompt_role=prompt_role)
    cache_key = f"caption-{task.id}"

    concurrency = min(params.concurrency, len(pending))
    own_client = http_client is None
    client = http_client or httpx.Client(
        timeout=CAPTION_TIMEOUT,
        follow_redirects=False,
        limits=httpx.Limits(
            max_connections=max(concurrency + 2, 10),
            max_keepalive_connections=concurrency,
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
        if stopping():
            return
        if not caption_repo.mark_item_running(item.id, task.id):
            check_pause()
            return
        image_path = Path(item.path)
        try:
            if is_link(image_path) or not image_path.is_file() or image_path.resolve() != image_path:
                raise ValueError("图片不存在或已变成链接")
            if file_hash(image_path) != item.file_sha256:
                raise ValueError("图片哈希已改变，已保留原标注")
            if not params.overwrite and (item.caption or "").strip():
                caption_repo.finish_item(item.id, "succeeded", task_id=task.id, reused=True)
                return
            encoded = prepare_image_for_llm(image_path)
        except (OSError, ValueError) as error:
            caption_repo.finish_item(item.id, "failed", task_id=task.id, error=str(error))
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

        if check_pause():
            caption_repo.mark_item_pending(item.id, task.id)
            return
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
            pause_requested=check_pause,
            prefix_hash=prefix_hash,
        )

        if result.status == "succeeded" and result.text is not None:
            caption_repo.finish_item(
                item.id,
                "succeeded",
                task_id=task.id,
                expected_revision=item.revision,
                caption=result.text,
                last_call_id=last_call_id,
                increment_attempts=attempts_made,
            )
            return

        if check_pause():
            caption_repo.finish_item(
                item.id, "pending", task_id=task.id, last_call_id=last_call_id, increment_attempts=attempts_made
            )
            return

        caption_repo.finish_item(
            item.id,
            "failed",
            task_id=task.id,
            error=result.error or "模型调用失败",
            last_call_id=last_call_id,
            increment_attempts=attempts_made,
        )

    try:
        # 1. Cache warmup: always send the first pending image serially.
        if not stopping():
            process_item(pending[0])
            maybe_push_summary(force=True)

        remaining = pending[1:]
        if remaining and not check_pause():
            if concurrency <= 1:
                for item in remaining:
                    if stopping():
                        break
                    process_item(item)
                    maybe_push_summary()
            else:
                iterator = iter(remaining)
                in_flight: set[Future[None]] = set()
                with ThreadPoolExecutor(
                    max_workers=concurrency,
                    thread_name_prefix=f"caption-{task.id[:8]}",
                ) as pool:
                    while True:
                        while not stopping() and len(in_flight) < concurrency:
                            next_item = next(iterator, None)
                            if next_item is None:
                                break
                            in_flight.add(pool.submit(process_item, next_item))
                        if not in_flight:
                            break
                        done, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                        for future in done:
                            future.result()
                        maybe_push_summary()
    finally:
        if own_client:
            client.close()

    summary = caption_repo.summarize_task(task.id)
    if stopping() and (summary["pending"] > 0 or summary["running"] > 0):
        return None, summary

    final_status = "succeeded" if summary["failed"] == 0 else "failed"
    return final_status, summary
