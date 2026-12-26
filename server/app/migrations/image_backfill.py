"""Bind legacy files to the shared catalog in bounded, restartable transactions.

The nullable FK is the durable progress marker. Start after all older table
and path migrations, under the workbench's worker lock. No moves or downloads.
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from pathlib import Path

from PIL import Image

from ..config import Settings
from ..models.base_model import sqlite_connection
from ..schemas.tasks import CaptionReferenceSnapshot
from ..services.caption_reference_images import bind_reference, inspect_reference
from ..services.images import ImageConflict, inspect_image, register_image
from ..services.thumbnails import signature
from ..utils.paths import IMAGE_EXTENSIONS

logger = logging.getLogger("uvicorn.error")
_FILE_ERRORS = (OSError, ValueError, SyntaxError, Image.DecompressionBombError)

_QUERIES = {
    "extracted_images": """
        SELECT s.id,s.file_sha256,s.phash,s.path,s.rel_path,s.task_id,s.width,s.height,s.file_size,
               t.output_dir,t.result_dir
        FROM extracted_images s JOIN tasks t ON s.task_id=t.id
        WHERE s.content_image_id IS NULL AND t.task_type='video_extract' AND t.status='succeeded'
          AND t.deletion_pending=0 AND s.file_sha256 IS NOT NULL""",
    "caption_items": """
        SELECT s.id,s.file_sha256,s.phash,s.path,s.rel_path
        FROM caption_items s WHERE s.content_image_id IS NULL""",
    "generated_images": """
        SELECT s.id,s.file_sha256,NULL AS phash,s.file_size_bytes AS file_size,s.file_width AS width,
               s.file_height AS height,s.file_relpath,s.file_state,s.origin,s.retry_count,
               json_extract(s.params_json,'$.source.job_id') AS job_id,
               json_extract(s.params_json,'$.source.run_id') AS run_id,
               json_extract(s.params_json,'$.source.prompt_index') AS prompt_index
        FROM generated_images s WHERE s.content_image_id IS NULL AND s.status='succeeded'
          AND s.file_state IN ('available','unverified')""",
    "preference_repairs": """
        SELECT s.id,s.file_sha256,NULL AS phash,s.file_size_bytes AS file_size,s.generated_image_id
        FROM preference_repairs s WHERE s.content_image_id IS NULL AND s.file_state='available'""",
}


def _path(settings, table, row):
    if table in ("extracted_images", "caption_items"):
        path = Path(row["path"])
        if not path.is_absolute() or ".." in path.parts or path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ImageConflict("不支持的图片格式")
        if table == "extracted_images":
            root = Path(row["output_dir"]) / row["task_id"]
            if (not root.is_absolute() or root.name != row["task_id"] or str(root) != row["result_dir"]
                    or not any(root.is_relative_to(base) for base in settings.output_roots)
                    or not path.is_relative_to(root) or path != root / row["rel_path"]):
                raise ImageConflict("抽帧文件位置不符")
        return path

    root = settings.train_work_root.resolve()
    gid = row["generated_image_id"] if table == "preference_repairs" else row["id"]
    if not re.fullmatch(r"gi_[a-f0-9]{32}(?:[a-f0-9]{32})?", gid):
        raise ImageConflict("生成记录 ID 无效")
    archive = f"generated/{gid}/image.png"
    if table == "preference_repairs" or row["file_relpath"] == archive:
        return root / archive
    rel = row["file_relpath"] or ""
    job, run = row["job_id"], row["run_id"]
    if any(part in ("", ".", "..") for part in rel.split("/")) or "\\" in rel or ":" in rel:
        raise ImageConflict("无效的生成文件路径")
    if (row["origin"] == "train_sample" and re.fullmatch(r"[a-zA-Z0-9_-]+", job or "")
            and rel.startswith(f"jobs/{job}/samples/") and rel.endswith(".png")):
        return root / rel
    if (row["origin"] == "eval_sample" and re.fullmatch(r"eval_[0-9]{8}_[0-9a-f]{8}", run or "")
            and isinstance(row["prompt_index"], int)):
        retry = f"retry_{row['retry_count']}/" if row["retry_count"] else ""
        if rel == f"lora-evals/{run}/{retry}prompt_{row['prompt_index']:02d}.png":
            return root / rel
    raise ImageConflict("生成记录的原图位置不符")


def _inspect(settings, table, row):
    path = _path(settings, table, row)
    stamp = signature(path.stat())
    info = inspect_image(path, expected=row["file_sha256"], phash=row["phash"])
    if table != "caption_items" and row["file_size"] is not None and info.size != row["file_size"]:
        raise ImageConflict("图片字节数与记录不一致")
    check_size = table == "extracted_images" or (table == "generated_images" and row["file_state"] == "available")
    if check_size and (row["width"], row["height"]) != (info.width, info.height):
        raise ImageConflict("图片尺寸与记录不一致")
    if table in ("generated_images", "preference_repairs") and info.mime != "image/png":
        raise ImageConflict("生成图片格式不符")
    return path, stamp, info


def _issue(counts, table, key, error):
    counts["missing" if isinstance(error, FileNotFoundError) else "errors"] += 1
    if counts["missing"] + counts["errors"] <= 10:
        logger.warning("Cannot bind %s record %s to images (%s)", table, key, type(error).__name__)


def _bind_batch(db, settings, table, rows, counts, *, legacy_callback=False):
    # No hashing, file decoding or other expensive work under the write lock.
    ready = []
    for row in rows:
        try:
            ready.append((row, *_inspect(settings, table, row)))
        except FileNotFoundError as exc:
            # Some old Agents announce the file before it becomes visible.
            if not legacy_callback:
                _issue(counts, table, row["id"], exc)
        except _FILE_ERRORS as exc:
            _issue(counts, table, row["id"], exc)
    if not ready:
        return
    with db:
        db.execute("BEGIN IMMEDIATE")
        for row, path, stamp, info in ready:
            current = db.execute(_QUERIES[table] + " AND s.id=?", (row["id"],)).fetchone()
            if current != row:
                counts["changed"] += 1
                continue
            try:
                if signature(path.stat()) != stamp:
                    counts["changed"] += 1
                    continue
                image_id = register_image(db, info)
            except (OSError, ImageConflict) as exc:
                _issue(counts, table, row["id"], exc)
                continue
            db.execute(f"UPDATE {table} SET content_image_id=? WHERE id=?", (image_id, row["id"]))
            counts[table] += 1


def bind_legacy_outputs(training, ids: list[str]) -> None:
    """Handle pre-round Agent results after commit, without trusting callback paths."""
    if not ids or training.train_work_root is None:
        return
    table = "generated_images"
    with training._connect() as db:
        rows = db.execute(
            _QUERIES[table] + " AND s.id IN (SELECT value FROM json_each(?))", (json.dumps(ids),)
        ).fetchall()
        _bind_batch(db, training, table, rows, Counter(), legacy_callback=True)


def _backfill_references(db, settings, counts, batch_size):
    after = ""
    while True:
        rows = db.execute("""
            SELECT t.id,t.params_json FROM tasks t
            WHERE t.task_type='image_caption' AND t.deletion_pending=0 AND t.id>?
              AND json_array_length(t.params_json,'$.snapshot.references') >
                  (SELECT count(*) FROM caption_reference_images r WHERE r.task_id=t.id)
            ORDER BY t.id LIMIT ?""", (after, batch_size)).fetchall()
        if not rows:
            return
        for task_id, params in rows:
            after = task_id
            saved = {r[0] for r in db.execute(
                "SELECT position FROM caption_reference_images WHERE task_id=?", (task_id,)
            )}
            for pos, ref in enumerate(json.loads(params)["snapshot"]["references"]):
                if pos in saved:
                    continue
                try:
                    snapshot = CaptionReferenceSnapshot.model_validate(ref)
                    info = inspect_reference(settings.references_dir, task_id, snapshot)
                    with db:
                        db.execute("BEGIN IMMEDIATE")
                        if db.execute(
                            """SELECT 1 FROM tasks WHERE id=? AND params_json=? AND deletion_pending=0
                               AND NOT EXISTS (SELECT 1 FROM caption_reference_images WHERE task_id=? AND position=?)""",
                            (task_id, params, task_id, pos),
                        ).fetchone():
                            bind_reference(db, task_id, pos, info)
                            counts["caption_reference_images"] += 1
                except _FILE_ERRORS as exc:
                    _issue(counts, "caption_reference_images", task_id, exc)


def backfill_images(settings: Settings, *, batch_size: int = 500) -> dict[str, int]:
    """Every committed owner FK survives interruption. Leave unresolved rows for a later retry."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    counts = Counter({name: 0 for name in (*_QUERIES, "caption_reference_images", "missing", "errors", "changed")})
    with sqlite_connection(settings.db_path, timeout=30) as db:
        for table, query in _QUERIES.items():
            after = 0 if table in ("extracted_images", "caption_items") else ""
            while True:
                rows = db.execute(query + " AND s.id>? ORDER BY s.id LIMIT ?", (after, batch_size)).fetchall()
                if not rows:
                    break
                _bind_batch(db, settings, table, rows, counts)
                after = rows[-1]["id"]
        _backfill_references(db, settings, counts, batch_size)
    if any(counts.values()):
        logger.info("Image catalog backfill: %s", dict(counts))
    return dict(counts)
