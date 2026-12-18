"""Backfill legacy frame fingerprints and tags before importing caption items."""

import json
import logging
from collections.abc import Sequence
from pathlib import Path

from PIL import Image

from ..models.base_model import sqlite_connection
from ..schemas.tasks import ExtractedImageRecord
from ..services.extracted_images import insert_extracted_images
from ..services.hashing import inspect_frame
from ..services.result_files import (
    FRAME_PATTERN,
    VIDEO_DIRECTORY,
    read_video_index,
)
from ..utils.hashing import file_hash
from ..utils.paths import is_link
from ..utils.time import utc_now

logger = logging.getLogger("uvicorn.error")


def _tags(image: Path, params: dict, report: dict[str, int]) -> list[str]:
    # New tasks always store tags (including an explicit empty list). This is
    # the only extraction code allowed to import legacy per-image metadata.
    if "tags" in params:
        return params["tags"]
    legacy = image.with_suffix(".json")
    try:
        if is_link(legacy):
            raise ValueError("unsafe link")
        if not legacy.exists():
            return []
        if not legacy.is_file():
            raise ValueError("not a file")
        data = json.loads(legacy.read_text(encoding="utf-8-sig"))
        tags = data.get("tags", []) if isinstance(data, dict) else None
        if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
            raise ValueError("invalid tags")
        return list(dict.fromkeys(tags))
    except (OSError, ValueError) as error:
        logger.warning("Cannot import legacy tags for %s: %s", image, error)
        report["warnings"] += 1
        return []


def _check_frame(root: Path, directory: str, index: int, rel: str, image: Path) -> None:
    if (not VIDEO_DIRECTORY.fullmatch(directory) or directory.endswith((".", " ")) or index < 0
            or rel != f"{directory}/{FRAME_PATTERN % index}" or image != root / rel
            or is_link(image.parent) or is_link(image)):
        raise ValueError("unsafe or inconsistent frame path")


def backfill_extracted_images(db_path: Path, output_roots: Sequence[Path]) -> dict[str, int]:
    """Only hash missing metadata, without replacing or renumbering existing rows."""
    report = {"updated": 0, "missing": 0, "errors": 0, "warnings": 0}

    def issue(path: Path, error: Exception) -> None:
        report["missing" if isinstance(error, FileNotFoundError) else "errors"] += 1
        logger.warning("Cannot backfill extracted image %s: %s", path, error)

    with sqlite_connection(db_path) as db:
        tasks = db.execute(
            """SELECT t.*, count(e.id) AS recorded, json_extract(t.summary_json, '$.images_total') AS expected
               FROM tasks t LEFT JOIN extracted_images e ON e.task_id=t.id
               WHERE t.task_type='video_extract' AND t.status='succeeded'
                 AND t.deletion_pending=0 AND t.result_dir IS NOT NULL
               GROUP BY t.id
               HAVING recorded < coalesce(expected, 1)
                  OR count(e.file_sha256)<recorded OR count(e.tags_json)<recorded"""
        ).fetchall()
        for task in tasks:
            tid = task["id"]
            root = Path(task["result_dir"])
            try:
                if (not root.is_absolute() or root != Path(task["output_dir"]) / tid or root.name != tid
                        or not any(root.is_relative_to(base) for base in output_roots)
                        or is_link(root) or root.resolve(strict=True) != root):
                    raise ValueError("unsafe extraction root")
                params = json.loads(task["params_json"])
            except (OSError, RuntimeError, ValueError) as error:
                issue(root, error)
                continue

            updates = []
            for row in db.execute(
                """SELECT id, video_dir, frame_index, path, rel_path, file_sha256, tags_json
                   FROM extracted_images WHERE task_id=? AND (file_sha256 IS NULL OR tags_json IS NULL)""",
                (tid,),
            ):
                image = Path(row["path"])
                try:
                    _check_frame(root, row["video_dir"], row["frame_index"], row["rel_path"], image)
                    if not image.is_file():
                        raise FileNotFoundError(image)
                    digest = row["file_sha256"] or file_hash(image)
                    encoded = row["tags_json"] or json.dumps(_tags(image, params, report), ensure_ascii=False)
                    updates.append((digest, encoded, row["id"]))
                except (OSError, RuntimeError, ValueError) as error:
                    issue(image, error)

            # Very old tasks may have only the task-level index. Rebuild any
            # missing rows independently so a single missing file is retryable.
            inserts = []
            if task["recorded"] < (task["expected"] if task["expected"] is not None else 1):
                known = {r[0] for r in db.execute("SELECT rel_path FROM extracted_images WHERE task_id=?", (tid,))}
                try:
                    videos = read_video_index(root)
                except (OSError, RuntimeError, ValueError) as error:
                    issue(root, error)
                    videos = ()
                for video in videos:
                    for index in video.indices(0, video.frames):
                        rel = f"{video.directory}/{FRAME_PATTERN % index}"
                        if rel in known:
                            continue
                        image = root / rel
                        try:
                            _check_frame(root, video.directory, index, rel, image)
                            if not image.is_file():
                                raise FileNotFoundError(image)
                            frame = inspect_frame(image)
                            inserts.append(ExtractedImageRecord(
                                video=video.video, video_dir=video.directory, frame_index=index,
                                rel_path=rel, path=str(image), phash=frame.phash, file_sha256=frame.file_sha256,
                                tags=_tags(image, params, report), width=frame.width, height=frame.height,
                                file_size=frame.file_size,
                            ))
                        except (OSError, RuntimeError, ValueError, Image.DecompressionBombError) as error:
                            issue(image, error)

            with db:
                before = db.total_changes
                db.executemany("UPDATE extracted_images SET file_sha256=?, tags_json=? WHERE id=?", updates)
                insert_extracted_images(db, tid, inserts, utc_now())
                report["updated"] += db.total_changes - before
    if any(report.values()):
        logger.info("Extracted image backfill: %s", report)
    return report
