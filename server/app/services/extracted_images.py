"""Frame lookup, indexing, and transactional deletion of extracted images."""

import hashlib
import json
import os
import sqlite3
from collections.abc import Sequence
from pathlib import Path

from ..models.base_model import DatabaseService
from ..schemas.gallery import DeletionPlan
from ..schemas.image_cache import ImageInfo, ImageSource
from ..schemas.tasks import ExtractedImageRecord
from ..utils.errors import DeletionConflict
from .directories import PREVIEW_IMAGE_MIME
from .image_gc_queue import release_candidates
from .images import register_image


def insert_extracted_images(
    connection: sqlite3.Connection,
    task_id: str,
    images: Sequence[ExtractedImageRecord],
    timestamp: str,
) -> int:
    # Only newly inserted frames acquire a binding. A stale replay must
    # neither replace the original record nor register a detached image.
    inserted = 0
    for item in images:
        saved = connection.execute(
            """INSERT INTO extracted_images
               (task_id, video, video_dir, frame_index, rel_path, path, phash, file_sha256, tags_json,
                width, height, file_size, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(task_id, rel_path) DO NOTHING RETURNING id""",
            (task_id, item.video, item.video_dir, item.frame_index, item.rel_path, item.path, item.phash,
             item.file_sha256, json.dumps(item.tags), item.width, item.height, item.file_size, timestamp),
        ).fetchone()
        if saved is None:
            continue
        info = ImageInfo(item.file_sha256, item.file_size, item.width, item.height,
                         item.media_type or PREVIEW_IMAGE_MIME[Path(item.path).suffix.lower()], item.phash)
        connection.execute(
            "UPDATE extracted_images SET content_image_id=? WHERE id=?", (register_image(connection, info), saved[0])
        )
        inserted += 1
    return inserted


def _key(path: str | Path) -> str:
    # Compare absolute paths without following a redirected file.
    return os.path.normcase(os.path.normpath(path))


def ensure_no_caption_references(
    db: sqlite3.Connection, root: Path, *, selected: set[str] | None = None,
) -> None:
    """Check both the live library and its recycle bin in the deletion transaction."""
    root_key = _key(root)
    prefix = root_key + os.sep
    if selected is not None:
        selected = {_key(path) for path in selected}
    for row in db.execute(
        """SELECT input_dir FROM tasks WHERE task_type = 'image_caption'
           AND (status = 'running' OR (status = 'pending' AND pause_requested = 0))"""
    ):
        # The worker may be scanning a directory before creating any items.
        folder = Path(_key(row["input_dir"]))
        if selected is None:
            overlaps = Path(root_key).is_relative_to(folder) or folder.is_relative_to(root_key)
        else:
            overlaps = any(Path(path).is_relative_to(folder) for path in selected)
        if overlaps:
            raise DeletionConflict("标注任务正在处理此目录，请等待结束后再删除")

    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='caption_items'").fetchone():
        return
    # image_id can link to a matching hash at a different location. Only the
    # actual source file is protected, including legacy paths with '..'.
    query = "SELECT path FROM caption_items"
    params = ()
    if os.name != "nt":
        # Windows needs Unicode case folding and mixed-separator normalization.
        if selected is None:
            query += " WHERE substr(path, 1, length(?)) = ?"
            params = (prefix, prefix)
        else:
            query += " WHERE path IN (SELECT value FROM json_each(?))"
            params = (json.dumps(sorted(selected)),)
        query += " OR instr(path, '/../') OR instr(path, '/./') OR instr(path, '//')"
    for row in db.execute(query, params):
        path = _key(row["path"])
        if (path in selected if selected is not None else path.startswith(prefix)):
            raise DeletionConflict("图片仍被标注引用（含回收站），无法删除原图")


def plan_deletion(db: sqlite3.Connection, task_id: str, root: Path, images: dict[str, Path]) -> DeletionPlan:
    keys = {_key(image) for image in images.values()}
    if not keys or len(keys) != len(images):
        raise DeletionConflict("请选择有效且不重复的抽帧图片")
    ensure_no_caption_references(db, root, selected=keys)

    digest = hashlib.sha256(json.dumps([task_id, sorted(keys)]).encode())
    image_ids = []
    for row in db.execute(
        """SELECT id, rel_path, path, file_sha256 FROM extracted_images
           WHERE task_id = ? AND rel_path IN (SELECT value FROM json_each(?)) ORDER BY id""",
        (task_id, json.dumps(list(images))),
    ):
        if _key(row["path"]) != _key(images[row["rel_path"]]):
            raise DeletionConflict("图片记录与任务索引不一致，请检查抽帧结果")
        image_ids.append(row["id"])
        digest.update(json.dumps(tuple(row)).encode())
    return DeletionPlan(task_id, tuple(image_ids), digest.hexdigest())


def apply_deletion(plan: DeletionPlan, db: sqlite3.Connection, summary: dict) -> None:
    """Run on the same write transaction that produced this plan."""
    db.execute(
        "DELETE FROM extracted_images WHERE task_id = ? AND id IN (SELECT value FROM json_each(?))",
        (plan.task_id, json.dumps(plan.image_ids)),
    )
    db.execute(
        "UPDATE tasks SET summary_json = ? WHERE id = ?",
        (json.dumps(summary, ensure_ascii=False), plan.task_id),
    )
    release_candidates(db)


class ExtractedImageService(DatabaseService):
    def frame_image_id(self, task_id: str, image_path: str) -> int:
        with self._connect() as db:
            row = db.execute(
                "SELECT id FROM extracted_images WHERE task_id=? AND rel_path=?", (task_id, image_path)
            ).fetchone()
        if row is None:
            raise FileNotFoundError(image_path)
        return row["id"]

    def frame_source(self, item_id: int) -> ImageSource | None:
        with self._connect() as db:
            row = db.execute(
                """SELECT e.path, e.rel_path, coalesce(i.file_sha256,e.file_sha256) AS file_sha256,
                          coalesce(i.file_size_bytes,e.file_size) AS file_size, t.id, t.output_dir, t.result_dir
                   FROM extracted_images e JOIN tasks t ON t.id=e.task_id
                   LEFT JOIN images i ON i.id=e.content_image_id
                   WHERE e.id=? AND t.task_type='video_extract' AND t.status='succeeded'
                     AND t.deletion_pending=0 AND t.result_dir IS NOT NULL""",
                (item_id,),
            ).fetchone()
        if row is None:
            return None
        root = Path(row["result_dir"])
        path = Path(row["path"])
        if (
            root.parent != Path(row["output_dir"])
            or root.name != row["id"]
            or path != root / row["rel_path"]
        ):
            return None
        return ImageSource(path, row["file_sha256"], row["id"], size=row["file_size"], frame_root=root)

    def match_images(self, digests: Sequence[str], source_id: str | None) -> dict[str, list[dict]]:
        matches: dict[str, list[dict]] = {}
        with self._connect() as db:
            for start in range(0, len(digests), 400):
                batch = digests[start : start + 400]
                args = [*batch]
                restrict = ""
                if source_id:
                    restrict = " AND e.task_id=?"
                    args.append(source_id)
                for row in db.execute(
                    f"""SELECT e.* FROM extracted_images e JOIN tasks t ON e.task_id=t.id
                        WHERE t.deletion_pending=0 AND t.status='succeeded'
                        AND e.file_sha256 IN ({",".join("?" for _ in batch)}){restrict}""",
                    args,
                ):
                    matches.setdefault(row["file_sha256"], []).append(dict(row))
        return matches
